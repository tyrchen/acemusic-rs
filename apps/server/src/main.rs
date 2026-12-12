//! Entry point for the ace-music-rs local Metal serving daemon (`clade:DES-438`).

mod telemetry;

use ace_music_metal_runtime::MetalContext;
use ace_music_rs_core::{ATTRIBUTION_TEXT, ATTRIBUTION_URL, VERSION};
use anyhow::Context as _;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    let ctx = MetalContext::new().context("failed to initialize native Apple Metal runtime")?;
    tracing::info!(
        version = VERSION,
        gpu = %ctx.device_name(),
        working_set_mib = ctx.recommended_max_working_set_mib(),
        metallib_kb = ctx.aot_metallib_bytes() / 1024,
        nax = ctx.supports_nax(),
        residency_sets = ctx.supports_residency_sets(),
        attribution = ATTRIBUTION_TEXT,
        attribution_url = ATTRIBUTION_URL,
        "ace-music-rs native Metal runtime ready"
    );
    Ok(())
}
