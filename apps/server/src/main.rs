//! Entry point for `ace-music-rs-server`, the local loopback HTTP/SSE music serving daemon on
//! native Apple Metal 3/4 (`clade:DES-438`).

use std::path::PathBuf;

use ace_music_rs_core::{ATTRIBUTION_TEXT, ATTRIBUTION_URL, ExecutionMode, RuntimeConfig, VERSION};
use ace_music_rs_server::{run_server, telemetry};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "ace-music-rs-server",
    version = VERSION,
    about = "Local loopback HTTP/SSE serving daemon for ACE-Music-V1-Flash on native Apple Metal 3/4 (Zero-MLX).",
    after_help = format!("Powered by {ATTRIBUTION_TEXT} ({ATTRIBUTION_URL}).")
)]
struct ServerArgs {
    /// Optional YAML runtime configuration path.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Directory containing ACE-Music-V1-Flash weights (overrides config).
    #[arg(long, env = "ACEMUSIC_MODELS_DIR")]
    models_dir: Option<PathBuf>,

    /// Loopback TCP port (`127.0.0.1:<port>`, overrides config).
    #[arg(long)]
    port: Option<u16>,

    /// Scheduling mode (`streamed`, `whole-song`, or `staged`).
    #[arg(long)]
    mode: Option<String>,

    /// Run with the deterministic weight-free synthetic backend for smoke testing.
    #[arg(long, default_value_t = false)]
    synthetic: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    let args = ServerArgs::parse();

    let mut cfg = match args.config {
        Some(path) => RuntimeConfig::from_yaml_file(&path)?,
        None => RuntimeConfig::default(),
    };
    if let Some(dir) = args.models_dir {
        cfg.models_dir = dir;
    }
    if let Some(port) = args.port {
        cfg.port = port;
    }
    if let Some(mode_str) = args.mode {
        cfg.mode = match mode_str.as_str() {
            "streamed" => ExecutionMode::Streamed,
            "whole-song" => ExecutionMode::WholeSong,
            "staged" => ExecutionMode::Staged,
            other => {
                anyhow::bail!("unsupported mode '{other}' (expected streamed|whole-song|staged)")
            }
        };
    }

    run_server(cfg, args.synthetic).await
}
