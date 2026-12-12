//! Library surface for `ace-music-rs-server`, exporting the loopback HTTP/SSE router and server
//! bootstrapper so `apps/cli` can embed `serve` cleanly (`clade:DES-438`).

pub mod routes;
pub mod telemetry;

use std::{net::SocketAddr, sync::Arc};

use ace_music_metal_runtime::MetalContext;
use ace_music_pipeline::{GenerationBackend, MetalMusicEngine, MusicActor, SyntheticMusicBackend};
use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, ExecutionMode, ModelManifest, RuntimeConfig, VERSION,
};
use anyhow::Context as _;
pub use routes::{AppState, HardwareInfo, IdentityInfo, MAX_HTTP_BODY_BYTES, build_router};
use tokio::net::TcpListener;

/// Starts the loopback-only (`127.0.0.1:<port>`) HTTP/SSE music serving daemon and runs until
/// `Ctrl+C` triggers graceful shutdown.
///
/// # Errors
/// Returns an error if Metal initialization, model loading, or TCP bind fails.
pub async fn run_server(cfg: RuntimeConfig, synthetic: bool) -> anyhow::Result<()> {
    let ctx =
        Arc::new(MetalContext::new().context("failed to initialize native Apple Metal runtime")?);

    let backend: Arc<dyn GenerationBackend> = if synthetic {
        Arc::new(SyntheticMusicBackend::default())
    } else {
        let manifest = ModelManifest::load(&cfg.models_dir, cfg.lm_precision, cfg.loop_depth)
            .with_context(|| {
                format!(
                    "failed to discover ACE-Music-V1-Flash weights in '{}' (pass --synthetic for \
                     dry-run)",
                    cfg.models_dir.display()
                )
            })?;
        let staged = cfg.mode == ExecutionMode::Staged;
        let load_ctx = Arc::clone(&ctx);
        let engine =
            tokio::task::spawn_blocking(move || MetalMusicEngine::load(load_ctx, manifest, staged))
                .await
                .context("model loader task panicked")??;
        Arc::new(engine)
    };

    let hardware = HardwareInfo {
        gpu: ctx.device_name(),
        working_set_mib: ctx.recommended_max_working_set_mib(),
        metallib_kb: ctx.aot_metallib_bytes() / 1024,
        nax: ctx.supports_nax(),
        residency_sets: ctx.supports_residency_sets(),
        backend: backend.backend_name().to_owned(),
    };

    let actor = MusicActor::spawn(backend, cfg.max_concurrency);
    let state = Arc::new(AppState {
        actor: actor.handle(),
        hardware: hardware.clone(),
        default_mode: cfg.mode,
    });
    let router = build_router(state);

    let addr = SocketAddr::from(cfg.bind_addr());
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind loopback HTTP server at {addr}"))?;

    tracing::info!(
        version = VERSION,
        addr = %addr,
        gpu = %hardware.gpu,
        working_set_mib = hardware.working_set_mib,
        metallib_kb = hardware.metallib_kb,
        nax = hardware.nax,
        residency_sets = hardware.residency_sets,
        backend = %hardware.backend,
        attribution = ATTRIBUTION_TEXT,
        attribution_url = ATTRIBUTION_URL,
        "ace-music-rs local Metal HTTP/SSE server listening"
    );

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server terminated with error")?;

    tracing::info!("shutting down MusicActor and draining active Metal jobs");
    actor.stop().await;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("received Ctrl+C shutdown signal");
}
