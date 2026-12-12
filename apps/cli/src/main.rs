//! Unified CLI (`acemusic`), background daemon controller, and local Metal Studio launcher for
//! `ACE-Music-V1-Flash` on native Apple Metal 3/4 (Zero-MLX) (`clade:DES-438`).

// CLI intentionally prints user-facing output/JSON to stdout, status to stderr, and performs local
// file and process operations.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

mod client;
mod daemon;
mod playback;

use std::{
    io::Read as _,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

use ace_music_metal_runtime::{MetalContext, SafetensorsReader};
use ace_music_pipeline::{
    GenerationBackend, MetalMusicEngine, SessionEvent, SyntheticMusicBackend,
};
use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, BUILTIN_PRESETS, Bpm, Caption, DurationSecs, ExecutionMode,
    GenerationRequest, LoopDepth, Lyrics, ModelManifest, PresetItem, RuntimeConfig, SaveSongInput,
    SavedSongMeta, Seed, SongLibrary, VERSION, WeightPrecision, find_preset,
};
use ace_music_rs_server::{
    HardwareInfo, HealthResponse, ServerOptions, generate_shutdown_token, run_server_with_options,
    telemetry,
};
use anyhow::{Context as _, Result, bail};
use clap::{Args, Parser, Subcommand};
use serde::Serialize;
use tokio::process::Command;

use crate::{
    client::{AceMusicClient, ClientComposeRequest},
    daemon::{
        DEFAULT_BIND_ADDR, DaemonAction, DaemonState, connectable_url, discover_local_server,
        log_path, now_unix_secs, parse_idle_timeout, remove_state_if_pid, run_daemon,
        write_state_sync,
    },
    playback::{open_in_browser, play_wav},
};

/// Default Hugging Face repository ID for ACE-Music-V1-Flash weights.
const DEFAULT_HF_REPO: &str = "ACE-Music/ACE-Music-V1-Flash";

#[derive(Debug, Parser)]
#[command(
    name = "acemusic",
    version = VERSION,
    about = "Local Apple Metal 3/4 (Zero-MLX) music Studio, daemon, and agent CLI for ACE-Music-V1-Flash.",
    after_help = format!(
        "Quick start:\n  \
         acemusic daemon start --open          # Start warm Metal daemon & open Studio WebUI\n  \
         acemusic compose \"Warm lo-fi beats\" -d 60 -o track.wav\n  \
         acemusic compose --preset motif-tech -d 90 -o score.wav --json\n\n\
         Powered by {ATTRIBUTION_TEXT} ({ATTRIBUTION_URL})."
    )
)]
struct Cli {
    /// Override local ACE-Music-V1-Flash model directory.
    #[arg(long, global = true, env = "ACEMUSIC_MODELS_DIR")]
    models_dir: Option<PathBuf>,

    /// Override persistent song library directory (defaults to `~/.acemusic/library`).
    #[arg(long, global = true, env = "ACEMUSIC_LIBRARY_DIR")]
    library_dir: Option<PathBuf>,

    /// Target an explicit `acemusic` HTTP server URL (skips local auto-discovery).
    #[arg(long, global = true, env = "ACEMUSIC_SERVER")]
    server: Option<String>,

    /// Force direct local in-process Metal inference (bypass running daemon auto-discovery).
    #[arg(long, global = true, default_value_t = false)]
    local: bool,

    /// Emit machine-readable JSON on stdout (logs always go to stderr; ideal for Motif/agents).
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Compose a mastered `-16 LUFS` 24-bit 48 kHz stereo WAV track (auto-uses warm daemon).
    #[command(visible_aliases = ["gen", "generate", "music"])]
    Compose(ComposeArgs),

    /// Launch the local ACE Music Studio `WebUI` & loopback HTTP/SSE API in the foreground.
    #[command(visible_aliases = ["studio", "server"])]
    Serve(ServeArgs),

    /// Manage the background `acemusic` daemon (keeps Metal weights warm across CLI/agent calls).
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },

    /// List curated built-in musical & Motif video-scoring presets.
    Presets {
        /// Optional category filter (`motif`, `pop`, `acoustic`, `ambient`).
        #[arg(long, short = 'c')]
        category: Option<String>,
    },

    /// Inspect, export, or delete tracks saved in `~/.acemusic/library`.
    Library {
        #[command(subcommand)]
        action: LibraryAction,
    },

    /// Download `ACE-Music/ACE-Music-V1-Flash` checkpoints from Hugging Face.
    Download(DownloadArgs),

    /// Probe native Apple Metal 3/4 GPU capabilities, local checkpoints, library, and daemon
    /// status.
    #[command(visible_alias = "hardware")]
    Info {
        /// Requested LM weight precision when inspecting local checkpoints (`bf16`, `int8`,
        /// `int4`).
        #[arg(long, default_value = "int4")]
        precision: String,

        /// Looped transformer recurrent pass depth (`1`, `2`, or `3`).
        #[arg(long, default_value_t = 2)]
        loop_depth: u8,
    },
}

#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
struct ComposeArgs {
    /// Natural-language musical caption (pass `-` to read caption from stdin; optional with
    /// `--preset`).
    #[arg(value_name = "CAPTION")]
    caption: Option<String>,

    /// Read musical caption from a UTF-8 text file.
    #[arg(long)]
    caption_file: Option<PathBuf>,

    /// Use a curated built-in preset ID (`acemusic presets`), e.g. `motif-tech`,
    /// `motif-cinematic`.
    #[arg(long, short = 'p')]
    preset: Option<String>,

    /// Song lyrics (defaults to `[Instrumental]` unless provided or set by preset).
    #[arg(long)]
    lyrics: Option<String>,

    /// Read song lyrics from a UTF-8 text file.
    #[arg(long)]
    lyrics_file: Option<PathBuf>,

    /// Force instrumental output (`[Instrumental]`), overriding any preset lyrics.
    #[arg(long, default_value_t = false)]
    instrumental: bool,

    /// Target duration in seconds (`1..=600`).
    #[arg(long, short = 'd')]
    duration: Option<u16>,

    /// Tempo in BPM (`20..=300`).
    #[arg(long)]
    bpm: Option<u16>,

    /// Enable intermediate ABC symbolic score generation.
    #[arg(long = "abc", alias = "use-abc", default_value_t = false)]
    use_abc: bool,

    /// Deterministic RNG seed.
    #[arg(long)]
    seed: Option<u64>,

    /// Scheduling mode (`streamed`, `whole-song`, or `staged`).
    #[arg(long)]
    mode: Option<String>,

    /// Output WAV file path.
    #[arg(short = 'o', long, default_value = "output.wav")]
    output: PathBuf,

    /// Also save this track to `~/.acemusic/library` under the given title.
    #[arg(long)]
    save: Option<String>,

    /// Play the generated WAV immediately on macOS via `afplay`.
    #[arg(long, default_value_t = false)]
    play: bool,

    /// Use the deterministic weight-free synthetic backend for smoke testing.
    #[arg(long, default_value_t = false)]
    synthetic: bool,
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Optional YAML runtime configuration path.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Loopback bind address (`127.0.0.1:23765`).
    #[arg(long, short = 'b', default_value = DEFAULT_BIND_ADDR, env = "ACEMUSIC_BIND")]
    bind: SocketAddr,

    /// Optional port override (replaces the port in `--bind`).
    #[arg(long)]
    port: Option<u16>,

    /// Scheduling mode (`streamed`, `whole-song`, or `staged`).
    #[arg(long)]
    mode: Option<String>,

    /// Unload Metal weights after being idle for this duration (`30m`, `1h`, or `off`).
    #[arg(long, default_value = "off", env = "ACEMUSIC_IDLE_TIMEOUT")]
    idle_timeout: String,

    /// Run with the deterministic weight-free synthetic backend for smoke testing.
    #[arg(long, default_value_t = false)]
    synthetic: bool,

    /// Open the local ACE Music Studio `WebUI` in the default browser once listening.
    #[arg(long, default_value_t = false)]
    open: bool,

    /// Internal flag set when spawned as a detached background daemon child.
    #[arg(long, hide = true, default_value_t = false)]
    daemon_child: bool,
}

#[derive(Debug, Subcommand)]
enum LibraryAction {
    /// List all saved songs (newest first).
    List,
    /// Show metadata for one saved song by ID.
    Show {
        /// Saved song ID.
        id: String,
    },
    /// Export a saved song's mastered 24-bit WAV to a file path.
    Export {
        /// Saved song ID.
        id: String,
        /// Destination WAV path.
        #[arg(short = 'o', long)]
        output: PathBuf,
    },
    /// Delete a saved song from the library.
    Delete {
        /// Saved song ID.
        id: String,
    },
}

#[derive(Debug, Args)]
struct DownloadArgs {
    /// Hugging Face model repository ID.
    #[arg(long, default_value = DEFAULT_HF_REPO)]
    repo: String,

    /// Destination directory for model checkpoints (defaults to `--models-dir` or
    /// `./models/ACE-Music-V1-Flash`).
    #[arg(long, short = 'o')]
    output_dir: Option<PathBuf>,

    /// Print the download command without executing it.
    #[arg(long, default_value_t = false)]
    dry_run: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ComposeCliOutput {
    output_path: String,
    source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    server_url: Option<String>,
    backend: String,
    caption: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    preset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bpm: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keyscale: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timesignature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    abc: Option<String>,
    duration_secs: f32,
    wav_bytes: usize,
    ttfa_ms: u64,
    elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    saved: Option<SavedSongMeta>,
    attribution: &'static str,
    attribution_url: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelSummary {
    root: PathBuf,
    resolved_precision: WeightPrecision,
    loop_depth: LoopDepth,
    lm_tensors: usize,
    lm_bytes: u64,
    dit_tensors: usize,
    dit_bytes: u64,
    decoder_tensors: usize,
    decoder_bytes: u64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct InfoOutput {
    version: &'static str,
    hardware: HardwareInfo,
    models_dir: PathBuf,
    model_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<ModelSummary>,
    library_dir: PathBuf,
    library_count: usize,
    daemon_running: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    daemon_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    daemon_health: Option<HealthResponse>,
    attribution: &'static str,
    attribution_url: &'static str,
}

fn parse_mode(s: &str) -> Result<ExecutionMode> {
    match s {
        "streamed" => Ok(ExecutionMode::Streamed),
        "whole-song" => Ok(ExecutionMode::WholeSong),
        "staged" => Ok(ExecutionMode::Staged),
        other => bail!("unsupported mode '{other}' (expected streamed|whole-song|staged)"),
    }
}

fn parse_precision(s: &str) -> Result<WeightPrecision> {
    match s {
        "bf16" => Ok(WeightPrecision::Bf16),
        "int8" => Ok(WeightPrecision::Int8),
        "int4" => Ok(WeightPrecision::Int4),
        other => bail!("unsupported precision '{other}' (expected bf16|int8|int4)"),
    }
}

fn resolve_library_dir(override_dir: Option<&Path>) -> PathBuf {
    override_dir.map_or_else(SongLibrary::default_dir, Path::to_path_buf)
}

fn resolve_models_dir(override_dir: Option<&Path>) -> PathBuf {
    override_dir.map_or_else(|| RuntimeConfig::default().models_dir, Path::to_path_buf)
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Server/daemon commands emit info-level logs to stderr; short CLI commands default to warn so
    // human output stays crisp and `--json` stdout stays spotless.
    let default_log = match &cli.command {
        Commands::Serve(_) => "info",
        _ => "warn",
    };
    telemetry::init_with_default(default_log)?;

    match cli.command {
        Commands::Compose(args) => {
            cmd_compose(
                cli.models_dir.as_deref(),
                cli.library_dir.as_deref(),
                cli.server.as_deref(),
                cli.local,
                cli.json,
                args,
            )
            .await
        }
        Commands::Serve(args) => {
            cmd_serve(cli.models_dir.as_deref(), cli.library_dir.as_deref(), args).await
        }
        Commands::Daemon { action } => {
            run_daemon(cli.models_dir, cli.library_dir, cli.json, action).await
        }
        Commands::Presets { category } => {
            cmd_presets(cli.server.as_deref(), category.as_deref(), cli.json).await
        }
        Commands::Library { action } => {
            cmd_library(
                cli.library_dir.as_deref(),
                cli.server.as_deref(),
                cli.json,
                action,
            )
            .await
        }
        Commands::Download(args) => cmd_download(cli.models_dir.as_deref(), args).await,
        Commands::Info {
            precision,
            loop_depth,
        } => {
            cmd_info(
                cli.models_dir.as_deref(),
                cli.library_dir.as_deref(),
                &precision,
                loop_depth,
                cli.json,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_lines)]
async fn cmd_compose(
    models_dir: Option<&Path>,
    library_dir: Option<&Path>,
    server: Option<&str>,
    force_local: bool,
    json: bool,
    args: ComposeArgs,
) -> Result<()> {
    let preset = match args.preset.as_deref() {
        Some(id) => Some(find_preset(id).ok_or_else(|| {
            anyhow::anyhow!("unknown preset '{id}' — run `acemusic presets` to list available IDs")
        })?),
        None => None,
    };

    // Resolve caption from CLI arg, `-` stdin, `--caption-file`, or `--preset`.
    let raw_caption = if let Some(path) = &args.caption_file {
        std::fs::read_to_string(path)
            .with_context(|| format!("failed reading caption file '{}'", path.display()))?
    } else if let Some(cap) = &args.caption {
        if cap == "-" {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .context("failed reading caption from stdin")?;
            buf
        } else {
            cap.clone()
        }
    } else if let Some(p) = preset {
        p.caption.to_owned()
    } else {
        bail!("provide a musical caption, `--caption-file`, or `--preset <id>`");
    };

    // Resolve lyrics from `--instrumental`, `--lyrics-file`, `--lyrics`, or default instrumental.
    let raw_lyrics = if args.instrumental {
        "[Instrumental]".to_owned()
    } else if let Some(path) = &args.lyrics_file {
        std::fs::read_to_string(path)
            .with_context(|| format!("failed reading lyrics file '{}'", path.display()))?
    } else if let Some(lyr) = &args.lyrics {
        lyr.clone()
    } else {
        "[Instrumental]".to_owned()
    };

    let duration = args
        .duration
        .or_else(|| preset.map(|p| p.default_duration_secs));
    let bpm = args.bpm.or_else(|| preset.map(|p| p.default_bpm));
    let exec_mode = args.mode.as_deref().map(parse_mode).transpose()?;

    // Decide execution route: explicit `--server` -> auto-discovered warm daemon -> local
    // in-process.
    let remote_target: Option<(String, String, String)> = if let Some(url) = server {
        let client = AceMusicClient::new(url)?;
        let health = client.health(std::time::Duration::from_secs(3)).await?;
        Some((url.to_owned(), "server".to_owned(), health.backend))
    } else if !force_local {
        if let Some((url, health)) = discover_local_server().await {
            let compatible = !args.synthetic || health.backend == "synthetic-deterministic";
            if compatible {
                Some((url, "daemon".to_owned(), health.backend))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let output = if let Some((url, source, backend_name)) = remote_target {
        if !json {
            eprintln!("Using warm acemusic {source} at {url} ({backend_name})...");
        }
        let client = AceMusicClient::new(&url)?;
        let req = ClientComposeRequest {
            caption: Some(raw_caption.trim().to_owned()),
            preset: preset.map(|p| p.id.to_owned()),
            lyrics: Some(raw_lyrics),
            duration,
            bpm,
            use_abc: args.use_abc,
            seed: args.seed,
            mode: exec_mode,
            save_title: args.save.clone(),
            format: Some("json".to_owned()),
        };
        let resp = client.compose_json(&req).await?;
        let wav = client.download_relative_bytes(&resp.audio_url).await?;
        write_output_wav(&args.output, &wav)?;

        ComposeCliOutput {
            output_path: args.output.display().to_string(),
            source,
            server_url: Some(url),
            backend: backend_name,
            caption: resp.caption,
            preset: preset.map(|p| p.id.to_owned()),
            bpm: resp.bpm,
            keyscale: resp.keyscale,
            timesignature: resp.timesignature,
            language: resp.language,
            abc: resp.abc,
            duration_secs: resp.duration_secs,
            wav_bytes: wav.len(),
            ttfa_ms: resp.ttfa_ms,
            elapsed_ms: resp.elapsed_ms,
            saved: resp.saved,
            attribution: ATTRIBUTION_TEXT,
            attribution_url: ATTRIBUTION_URL,
        }
    } else {
        let mode_resolved = exec_mode.unwrap_or_default();
        let req = GenerationRequest::builder()
            .caption(Caption::new(raw_caption.trim().to_owned())?)
            .lyrics(Lyrics::new(raw_lyrics.clone())?)
            .duration(duration.map(DurationSecs::new).transpose()?)
            .bpm(bpm.map(Bpm::new).transpose()?)
            .use_abc(args.use_abc)
            .seed(args.seed.map(Seed))
            .mode(mode_resolved)
            .build();

        let backend: Arc<dyn GenerationBackend> = if args.synthetic {
            Arc::new(SyntheticMusicBackend::default())
        } else {
            let dir = resolve_models_dir(models_dir);
            let ctx = Arc::new(
                MetalContext::new().context("failed to initialize native Apple Metal runtime")?,
            );
            let manifest =
                ModelManifest::load(&dir, WeightPrecision::default(), LoopDepth::default())
                    .with_context(|| {
                        format!(
                            "no ACE-Music-V1-Flash weights found in '{}' — run `acemusic \
                             download`, pass `--models-dir`, or use `--synthetic` for dry-run",
                            dir.display()
                        )
                    })?;
            Arc::new(MetalMusicEngine::load(
                ctx,
                manifest,
                mode_resolved == ExecutionMode::Staged,
            )?)
        };

        let backend_name = backend.backend_name().to_owned();
        if !json {
            eprintln!("Composing locally via {backend_name}...");
        }
        let cancel = AtomicBool::new(false);
        let mut on_event = |ev: SessionEvent| {
            tracing::debug!(event = ?ev, "local generation event");
        };
        let gen_out = backend.generate("cli-local-0001", &req, &cancel, &mut on_event)?;
        write_output_wav(&args.output, &gen_out.wav_bytes)?;

        #[allow(clippy::cast_precision_loss)]
        let dur_secs = (gen_out.mastered_pcm.left.len() as f32) / 48_000.0;
        let final_caption = if gen_out.plan.caption.trim().is_empty() {
            raw_caption.trim().to_owned()
        } else {
            gen_out.plan.caption.clone()
        };

        let saved = if let Some(title) = &args.save {
            let lib = SongLibrary::open(&resolve_library_dir(library_dir))?;
            Some(lib.save(
                SaveSongInput {
                    id: None,
                    title: title.clone(),
                    caption: final_caption.clone(),
                    lyrics: raw_lyrics,
                    bpm: gen_out.plan.bpm,
                    keyscale: gen_out.plan.keyscale.clone(),
                    timesignature: gen_out.plan.timesignature.clone(),
                    language: gen_out.plan.language.clone(),
                    abc: gen_out.abc.clone(),
                    preset: preset.map(|p| p.id.to_owned()),
                    mode: mode_resolved,
                    seed: args.seed,
                    duration_secs: dur_secs,
                },
                &gen_out.wav_bytes,
            )?)
        } else {
            None
        };

        ComposeCliOutput {
            output_path: args.output.display().to_string(),
            source: "local".to_owned(),
            server_url: None,
            backend: backend_name,
            caption: final_caption,
            preset: preset.map(|p| p.id.to_owned()),
            bpm: gen_out.plan.bpm,
            keyscale: gen_out.plan.keyscale,
            timesignature: gen_out.plan.timesignature,
            language: gen_out.plan.language,
            abc: gen_out.abc,
            duration_secs: dur_secs,
            wav_bytes: gen_out.wav_bytes.len(),
            ttfa_ms: gen_out.ttfa_ms,
            elapsed_ms: gen_out.elapsed_ms,
            saved,
            attribution: ATTRIBUTION_TEXT,
            attribution_url: ATTRIBUTION_URL,
        }
    };

    if args.play {
        play_wav(&args.output).await?;
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&output)?);
    } else {
        println!(
            "Composed {:.2}s 24-bit/48kHz stereo WAV ({} bytes, TTFA {} ms, total {} ms) -> {}",
            output.duration_secs,
            output.wav_bytes,
            output.ttfa_ms,
            output.elapsed_ms,
            output.output_path
        );
        if let Some(ref meta) = output.saved {
            println!("Saved to library: {} ({})", meta.title, meta.id);
        }
        println!("Powered by {ATTRIBUTION_TEXT} ({ATTRIBUTION_URL}).");
    }
    Ok(())
}

fn write_output_wav(path: &Path, wav_bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating output directory '{}'", parent.display()))?;
    }
    std::fs::write(path, wav_bytes)
        .with_context(|| format!("failed writing WAV to '{}'", path.display()))?;
    Ok(())
}

async fn cmd_serve(
    models_dir: Option<&Path>,
    library_dir: Option<&Path>,
    args: ServeArgs,
) -> Result<()> {
    let mut cfg = match args.config {
        Some(path) => RuntimeConfig::from_yaml_file(&path)?,
        None => RuntimeConfig::default(),
    };
    if let Some(dir) = models_dir {
        cfg.models_dir = dir.to_path_buf();
    }
    if let Some(mode_str) = args.mode {
        cfg.mode = parse_mode(&mode_str)?;
    }

    let mut bind_addr = args.bind;
    if let Some(port) = args.port {
        bind_addr.set_port(port);
    }
    let idle_timeout = parse_idle_timeout(&args.idle_timeout)?;
    let lib_dir = resolve_library_dir(library_dir);
    let runtime_mode = if args.daemon_child {
        "daemon".to_owned()
    } else {
        "foreground".to_owned()
    };
    let shutdown_token = generate_shutdown_token()?;
    let my_pid = std::process::id();

    let state_models_dir = cfg.models_dir.display().to_string();
    let state_library_dir = lib_dir.display().to_string();
    let state_backend = if args.synthetic {
        "synthetic-deterministic".to_owned()
    } else {
        "metal-native".to_owned()
    };
    let state_runtime_mode = runtime_mode.clone();
    let state_idle_secs = idle_timeout.map(|d| d.as_secs());
    let state_log_file = args.daemon_child.then(|| log_path().display().to_string());
    let state_token = shutdown_token.clone();
    let should_open = args.open && !args.daemon_child;

    let on_bound: Box<dyn FnOnce(SocketAddr) -> Result<()> + Send> = Box::new(move |bound| {
        let url = connectable_url(bound);
        let state = DaemonState {
            pid: my_pid,
            bind: bound.to_string(),
            url: url.clone(),
            models_dir: state_models_dir,
            library_dir: state_library_dir,
            backend: state_backend,
            runtime_mode: state_runtime_mode,
            started_at_unix: now_unix_secs(),
            idle_timeout_secs: state_idle_secs,
            log_file: state_log_file,
            shutdown_token: state_token,
        };
        write_state_sync(&state)?;

        if should_open {
            let studio_url = format!("{url}/");
            tokio::spawn(async move {
                let _ = open_in_browser(&studio_url).await;
            });
        }
        Ok(())
    });

    let res = run_server_with_options(
        ServerOptions {
            config: cfg,
            library_dir: lib_dir,
            synthetic: args.synthetic,
            runtime_mode,
            idle_timeout,
            shutdown_token,
            bind_addr: Some(bind_addr),
        },
        Some(on_bound),
    )
    .await;

    remove_state_if_pid(my_pid).await;
    res
}

async fn cmd_presets(server: Option<&str>, category: Option<&str>, json: bool) -> Result<()> {
    let mut items: Vec<PresetItem> = if let Some(url) = server {
        AceMusicClient::new(url)?.list_presets().await?
    } else {
        BUILTIN_PRESETS.iter().map(PresetItem::from).collect()
    };

    if let Some(cat) = category {
        let needle = cat.to_ascii_lowercase();
        items.retain(|p| p.category.eq_ignore_ascii_case(&needle));
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&items)?);
        return Ok(());
    }

    if items.is_empty() {
        println!("No matching presets.");
        return Ok(());
    }
    println!(
        "{:<18} {:<10} {:<8} {:<8} NAME",
        "ID", "CATEGORY", "DUR", "BPM"
    );
    println!("{}", "-".repeat(78));
    for p in &items {
        println!(
            "{:<18} {:<10} {:<8} {:<8} {} ({})",
            p.id,
            p.category,
            format!("{}s", p.default_duration_secs),
            p.default_bpm,
            p.label,
            p.label_zh
        );
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn cmd_library(
    library_dir: Option<&Path>,
    server: Option<&str>,
    json: bool,
    action: LibraryAction,
) -> Result<()> {
    if let Some(url) = server {
        let client = AceMusicClient::new(url)?;
        return match action {
            LibraryAction::List => {
                let items = client.list_library().await?;
                print_library_list(&items, json)
            }
            LibraryAction::Show { id } => {
                let meta = client.get_library_song(&id).await?;
                print_library_meta(&meta, json)
            }
            LibraryAction::Export { id, output } => {
                let wav = client
                    .download_relative_bytes(&format!("/api/library/{id}/audio.wav"))
                    .await?;
                write_output_wav(&output, &wav)?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "id": id,
                            "outputPath": output.display().to_string(),
                            "wavBytes": wav.len()
                        }))?
                    );
                } else {
                    println!(
                        "Exported '{id}' ({} bytes) -> {}",
                        wav.len(),
                        output.display()
                    );
                }
                Ok(())
            }
            LibraryAction::Delete { id } => {
                client.delete_library_song(&id).await?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "id": id,
                            "deleted": true
                        }))?
                    );
                } else {
                    println!("Deleted '{id}' from remote library.");
                }
                Ok(())
            }
        };
    }

    let lib = SongLibrary::open(&resolve_library_dir(library_dir))?;
    match action {
        LibraryAction::List => {
            let items = lib.list()?;
            print_library_list(&items, json)
        }
        LibraryAction::Show { id } => {
            let meta = lib.get_meta(&id)?;
            print_library_meta(&meta, json)
        }
        LibraryAction::Export { id, output } => {
            let wav = lib.read_wav(&id)?;
            write_output_wav(&output, &wav)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "id": id,
                        "outputPath": output.display().to_string(),
                        "wavBytes": wav.len()
                    }))?
                );
            } else {
                println!(
                    "Exported '{id}' ({} bytes) -> {}",
                    wav.len(),
                    output.display()
                );
            }
            Ok(())
        }
        LibraryAction::Delete { id } => {
            let deleted = lib.delete(&id)?;
            if !deleted {
                bail!("saved song '{id}' not found in '{}'", lib.root().display());
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "id": id,
                        "deleted": true
                    }))?
                );
            } else {
                println!("Deleted '{id}' from local library.");
            }
            Ok(())
        }
    }
}

fn print_library_list(items: &[SavedSongMeta], json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(items)?);
        return Ok(());
    }
    if items.is_empty() {
        println!(
            "Song library is empty. Save a track with `acemusic compose --save \"Title\"` or \
             Studio."
        );
        return Ok(());
    }
    println!("{:<34} {:<8} {:<8} TITLE", "ID", "DUR", "BPM");
    println!("{}", "-".repeat(76));
    for s in items {
        let bpm = s.bpm.map_or_else(|| "-".to_owned(), |v| v.to_string());
        println!(
            "{:<34} {:<8} {:<8} {}",
            s.id,
            format!("{:.1}s", s.duration_secs),
            bpm,
            s.title
        );
    }
    Ok(())
}

fn print_library_meta(meta: &SavedSongMeta, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(meta)?);
        return Ok(());
    }
    println!("ID       : {}", meta.id);
    println!("Title    : {}", meta.title);
    println!(
        "Duration : {:.2}s ({} bytes)",
        meta.duration_secs, meta.wav_bytes
    );
    if let Some(bpm) = meta.bpm {
        println!("BPM      : {bpm}");
    }
    if let Some(ref ks) = meta.keyscale {
        println!("Key      : {ks}");
    }
    if let Some(ref preset) = meta.preset {
        println!("Preset   : {preset}");
    }
    println!("Caption  : {}", meta.caption);
    Ok(())
}

async fn cmd_download(models_dir: Option<&Path>, args: DownloadArgs) -> Result<()> {
    let target_dir = args
        .output_dir
        .unwrap_or_else(|| resolve_models_dir(models_dir));

    let hf_tool = if Command::new("hf")
        .arg("--version")
        .output()
        .await
        .is_ok_and(|o| o.status.success())
    {
        Some("hf")
    } else if Command::new("huggingface-cli")
        .arg("--version")
        .output()
        .await
        .is_ok_and(|o| o.status.success())
    {
        Some("huggingface-cli")
    } else {
        None
    };

    if args.dry_run || hf_tool.is_none() {
        let bin = hf_tool.unwrap_or("hf");
        println!(
            "{bin} download {} --local-dir {}",
            args.repo,
            target_dir.display()
        );
        if hf_tool.is_none() && !args.dry_run {
            bail!(
                "neither `hf` nor `huggingface-cli` was found on PATH; install `huggingface_hub` \
                 or run the command printed above manually"
            );
        }
        return Ok(());
    }

    let bin = hf_tool.unwrap_or("hf");
    eprintln!(
        "Downloading {} into '{}' via `{bin}`...",
        args.repo,
        target_dir.display()
    );
    let status = Command::new(bin)
        .arg("download")
        .arg(&args.repo)
        .arg("--local-dir")
        .arg(&target_dir)
        .status()
        .await
        .with_context(|| format!("failed invoking `{bin} download`"))?;
    if !status.success() {
        bail!("`{bin} download` exited with status {status}");
    }
    println!(
        "Downloaded {} into '{}'. Start the Studio daemon with:\n  acemusic daemon start \
         --models-dir {} --open",
        args.repo,
        target_dir.display(),
        target_dir.display()
    );
    Ok(())
}

async fn cmd_info(
    models_dir: Option<&Path>,
    library_dir: Option<&Path>,
    precision: &str,
    loop_depth: u8,
    json: bool,
) -> Result<()> {
    let ctx = MetalContext::new().context("failed to initialize native Apple Metal runtime")?;
    let hardware = HardwareInfo {
        gpu: ctx.device_name(),
        working_set_mib: ctx.recommended_max_working_set_mib(),
        metallib_kb: ctx.aot_metallib_bytes() / 1024,
        nax: ctx.supports_nax(),
        residency_sets: ctx.supports_residency_sets(),
        backend: "metal-native".to_owned(),
    };

    let mdir = resolve_models_dir(models_dir);
    let prec = parse_precision(precision)?;
    let depth = LoopDepth::try_from(loop_depth)?;
    let model = if let Ok(manifest) = ModelManifest::load(&mdir, prec, depth) {
        if let (Ok(lm), Ok(dit), Ok(dec)) = (
            SafetensorsReader::open(&manifest.lm_weights),
            SafetensorsReader::open(&manifest.dit_weights),
            SafetensorsReader::open(&manifest.decoder_weights),
        ) {
            let lm_s = lm.summary();
            let dit_s = dit.summary();
            let dec_s = dec.summary();
            Some(ModelSummary {
                root: manifest.root,
                resolved_precision: manifest.resolved_precision,
                loop_depth: manifest.loop_depth,
                lm_tensors: lm_s.total_tensors,
                lm_bytes: lm_s.total_bytes,
                dit_tensors: dit_s.total_tensors,
                dit_bytes: dit_s.total_bytes,
                decoder_tensors: dec_s.total_tensors,
                decoder_bytes: dec_s.total_bytes,
            })
        } else {
            None
        }
    } else {
        None
    };

    let ldir = resolve_library_dir(library_dir);
    let library_count = SongLibrary::open(&ldir)
        .and_then(|l| l.list())
        .map_or(0, |v| v.len());
    let daemon_info = discover_local_server().await;

    let out = InfoOutput {
        version: VERSION,
        hardware,
        models_dir: mdir,
        model_ready: model.is_some(),
        model,
        library_dir: ldir,
        library_count,
        daemon_running: daemon_info.is_some(),
        daemon_url: daemon_info.as_ref().map(|(u, _)| u.clone()),
        daemon_health: daemon_info.map(|(_, h)| h),
        attribution: ATTRIBUTION_TEXT,
        attribution_url: ATTRIBUTION_URL,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("acemusic v{}", out.version);
    println!("  GPU            : {}", out.hardware.gpu);
    println!("  Working set    : {} MiB", out.hardware.working_set_mib);
    println!("  AOT metallib   : {} KiB", out.hardware.metallib_kb);
    println!(
        "  Metal 4 NAX    : {}  |  Residency sets: {}",
        out.hardware.nax, out.hardware.residency_sets
    );
    println!(
        "  Models dir     : {} ({})",
        out.models_dir.display(),
        if out.model_ready {
            "ready"
        } else {
            "not downloaded"
        }
    );
    println!(
        "  Song library   : {} ({} saved tracks)",
        out.library_dir.display(),
        out.library_count
    );
    if let Some(ref url) = out.daemon_url {
        println!("  Local daemon   : running at {url} (Studio: {url}/)");
    } else {
        println!("  Local daemon   : stopped (start with `acemusic daemon start`)");
    }
    println!("  Attribution    : {ATTRIBUTION_TEXT} ({ATTRIBUTION_URL})");
    Ok(())
}
