//! Unified CLI (`acemusic-cli`) for `ace-music-rs` on native Apple Metal 3/4 (`clade:DES-438`).
// CLI intentionally prints user-facing JSON/status to stdout and writes output WAV files.
#![allow(
    clippy::print_stdout,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};

use ace_music_metal_runtime::{MetalContext, SafetensorsReader};
use ace_music_pipeline::{
    GenerationBackend, MetalMusicEngine, SessionEvent, SyntheticMusicBackend,
};
use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, Bpm, Caption, DurationSecs, ExecutionMode,
    GenerationRequest, LoopDepth, Lyrics, ModelManifest, RuntimeConfig, Seed, VERSION,
    WeightPrecision,
};
use ace_music_rs_server::{HardwareInfo, run_server, telemetry};
use anyhow::Context as _;
use clap::{Parser, Subcommand};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "acemusic-cli",
    version = VERSION,
    about = "Native Apple Metal 3/4 (Zero-MLX) CLI for ACE-Music-V1-Flash music generation.",
    after_help = format!("Powered by {ATTRIBUTION_TEXT} ({ATTRIBUTION_URL}).")
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Probe native Apple Metal 3/4 GPU capabilities and embedded AOT `.metallib`.
    Hardware,

    /// Inspect a local ACE-Music-V1-Flash model directory and safetensors checkpoints.
    Info {
        /// Path to the local ACE-Music-V1-Flash model directory.
        #[arg(long, env = "ACEMUSIC_MODELS_DIR")]
        models_dir: PathBuf,

        /// Requested LM linear weight precision (`bf16`, `int8`, `int4`).
        #[arg(long, default_value = "int4")]
        precision: String,

        /// Looped transformer recurrent pass depth (`1`, `2`, or `3`).
        #[arg(long, default_value_t = 2)]
        loop_depth: u8,
    },

    /// Generate a mastered `-16 LUFS` 24-bit 48 kHz stereo WAV locally on native Metal.
    Generate {
        /// Natural-language musical caption.
        #[arg(long)]
        caption: String,

        /// Optional song lyrics (defaults to instrumental).
        #[arg(long, default_value = "[Instrumental]")]
        lyrics: String,

        /// Optional target duration in seconds (`1..=600`).
        #[arg(long)]
        duration: Option<u16>,

        /// Optional tempo in BPM (`20..=300`).
        #[arg(long)]
        bpm: Option<u16>,

        /// Enable intermediate ABC symbolic score generation.
        #[arg(long, default_value_t = false)]
        use_abc: bool,

        /// Deterministic RNG seed.
        #[arg(long)]
        seed: Option<u64>,

        /// Scheduling mode (`streamed`, `whole-song`, or `staged`).
        #[arg(long, default_value = "streamed")]
        mode: String,

        /// Local ACE-Music-V1-Flash model directory.
        #[arg(long, env = "ACEMUSIC_MODELS_DIR")]
        models_dir: Option<PathBuf>,

        /// Use the deterministic weight-free synthetic backend for smoke testing.
        #[arg(long, default_value_t = false)]
        synthetic: bool,

        /// Output WAV file path.
        #[arg(short, long, default_value = "output.wav")]
        output: PathBuf,
    },

    /// Start the local loopback (`127.0.0.1`) HTTP/SSE music serving daemon.
    Serve {
        /// Optional YAML runtime configuration path.
        #[arg(long)]
        config: Option<PathBuf>,

        /// Directory containing ACE-Music-V1-Flash weights (overrides config).
        #[arg(long, env = "ACEMUSIC_MODELS_DIR")]
        models_dir: Option<PathBuf>,

        /// Loopback TCP port (`127.0.0.1:<port>`).
        #[arg(long)]
        port: Option<u16>,

        /// Scheduling mode (`streamed`, `whole-song`, or `staged`).
        #[arg(long)]
        mode: Option<String>,

        /// Run with the deterministic weight-free synthetic backend for smoke testing.
        #[arg(long, default_value_t = false)]
        synthetic: bool,
    },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelInfoOutput {
    root: PathBuf,
    resolved_precision: WeightPrecision,
    loop_depth: LoopDepth,
    lm_tensors: usize,
    lm_bytes: u64,
    dit_tensors: usize,
    dit_bytes: u64,
    decoder_tensors: usize,
    decoder_bytes: u64,
    attribution: &'static str,
    attribution_url: &'static str,
}

fn parse_mode(s: &str) -> anyhow::Result<ExecutionMode> {
    match s {
        "streamed" => Ok(ExecutionMode::Streamed),
        "whole-song" => Ok(ExecutionMode::WholeSong),
        "staged" => Ok(ExecutionMode::Staged),
        other => anyhow::bail!("unsupported mode '{other}' (expected streamed|whole-song|staged)"),
    }
}

fn parse_precision(s: &str) -> anyhow::Result<WeightPrecision> {
    match s {
        "bf16" => Ok(WeightPrecision::Bf16),
        "int8" => Ok(WeightPrecision::Int8),
        "int4" => Ok(WeightPrecision::Int4),
        other => anyhow::bail!("unsupported precision '{other}' (expected bf16|int8|int4)"),
    }
}

#[allow(clippy::too_many_lines)]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    let cli = Cli::parse();

    match cli.command {
        Commands::Hardware => {
            let ctx =
                MetalContext::new().context("failed to initialize native Apple Metal runtime")?;
            let info = HardwareInfo {
                gpu: ctx.device_name(),
                working_set_mib: ctx.recommended_max_working_set_mib(),
                metallib_kb: ctx.aot_metallib_bytes() / 1024,
                nax: ctx.supports_nax(),
                residency_sets: ctx.supports_residency_sets(),
                backend: "metal-native".to_owned(),
            };
            println!("{}", serde_json::to_string_pretty(&info)?);
            Ok(())
        }
        Commands::Info {
            models_dir,
            precision,
            loop_depth,
        } => {
            let prec = parse_precision(&precision)?;
            let depth = LoopDepth::try_from(loop_depth)?;
            let manifest = ModelManifest::load(&models_dir, prec, depth)?;
            let lm_sum = SafetensorsReader::open(&manifest.lm_weights)?.summary();
            let dit_sum = SafetensorsReader::open(&manifest.dit_weights)?.summary();
            let dec_sum = SafetensorsReader::open(&manifest.decoder_weights)?.summary();
            let out = ModelInfoOutput {
                root: manifest.root,
                resolved_precision: manifest.resolved_precision,
                loop_depth: manifest.loop_depth,
                lm_tensors: lm_sum.total_tensors,
                lm_bytes: lm_sum.total_bytes,
                dit_tensors: dit_sum.total_tensors,
                dit_bytes: dit_sum.total_bytes,
                decoder_tensors: dec_sum.total_tensors,
                decoder_bytes: dec_sum.total_bytes,
                attribution: ATTRIBUTION_TEXT,
                attribution_url: ATTRIBUTION_URL,
            };
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Commands::Generate {
            caption,
            lyrics,
            duration,
            bpm,
            use_abc,
            seed,
            mode,
            models_dir,
            synthetic,
            output,
        } => {
            let exec_mode = parse_mode(&mode)?;
            let req = GenerationRequest::builder()
                .caption(Caption::new(caption)?)
                .lyrics(Lyrics::new(lyrics)?)
                .duration(duration.map(DurationSecs::new).transpose()?)
                .bpm(bpm.map(Bpm::new).transpose()?)
                .use_abc(use_abc)
                .seed(seed.map(Seed))
                .mode(exec_mode)
                .build();

            let backend: Arc<dyn GenerationBackend> = if synthetic {
                Arc::new(SyntheticMusicBackend::default())
            } else {
                let dir = models_dir.context(
                    "missing --models-dir (or ACEMUSIC_MODELS_DIR); pass --synthetic for dry-run",
                )?;
                let ctx = Arc::new(MetalContext::new()?);
                let manifest =
                    ModelManifest::load(&dir, WeightPrecision::default(), LoopDepth::default())?;
                Arc::new(MetalMusicEngine::load(
                    ctx,
                    manifest,
                    exec_mode == ExecutionMode::Staged,
                )?)
            };

            let cancel = AtomicBool::new(false);
            let mut on_event = |ev: SessionEvent| {
                tracing::info!(event = ?ev, "generation event");
            };
            let out = backend.generate("cli-000001", &req, &cancel, &mut on_event)?;
            std::fs::write(&output, &out.wav_bytes)
                .with_context(|| format!("failed writing WAV to '{}'", output.display()))?;
            #[allow(clippy::cast_precision_loss)]
            let dur_secs = (out.mastered_pcm.left.len() as f64) / 48_000.0;
            println!(
                "Wrote {} bytes ({dur_secs:.2}s, TTFA {} ms, total {} ms) to {} [Powered by {} \
                 ({})]",
                out.wav_bytes.len(),
                out.ttfa_ms,
                out.elapsed_ms,
                output.display(),
                ATTRIBUTION_TEXT,
                ATTRIBUTION_URL
            );
            Ok(())
        }
        Commands::Serve {
            config,
            models_dir,
            port,
            mode,
            synthetic,
        } => {
            let mut cfg = match config {
                Some(path) => RuntimeConfig::from_yaml_file(&path)?,
                None => RuntimeConfig::default(),
            };
            if let Some(dir) = models_dir {
                cfg.models_dir = dir;
            }
            if let Some(p) = port {
                cfg.port = p;
            }
            if let Some(m) = mode {
                cfg.mode = parse_mode(&m)?;
            }
            run_server(cfg, synthetic).await
        }
    }
}
