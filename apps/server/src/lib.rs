//! Library surface for `ace-music-rs-server`, exporting the loopback HTTP/SSE/Studio/Library
//! router, idle model-unload watchdog, and server bootstrapper (`clade:DES-438`).

pub mod hub;
pub mod routes;
pub mod telemetry;

use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use ace_music_metal_runtime::MetalContext;
use ace_music_pipeline::{GenerationBackend, MetalMusicEngine, MusicActor, SyntheticMusicBackend};
use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, ExecutionMode, ModelManifest, RuntimeConfig, SongLibrary,
    VERSION,
};
use anyhow::Context as _;
pub use hub::{
    DEFAULT_HF_ENDPOINT, REQUIRED_MODEL_FILES, ensure_model_ready, ensure_model_ready_with_options,
    is_model_dir_ready,
};
pub use routes::{
    ActivityTracker, AppState, ComposeRequest, ComposeResponse, HardwareInfo, HealthResponse,
    IdentityInfo, MAX_CONCURRENT_SSE_STREAMS, MAX_HTTP_BODY_BYTES, SERVICE_IDENTIFIER,
    SHUTDOWN_TOKEN_HEADER, build_router,
};
use tokio::{net::TcpListener, sync::Notify};

/// Generates a 256-bit CSPRNG hex token authorizing `POST /internal/shutdown`.
///
/// # Errors
/// Returns an error if OS CSPRNG (`getrandom`) fails.
pub fn generate_shutdown_token() -> anyhow::Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|e| anyhow::anyhow!("CSPRNG failed generating shutdown token: {e}"))?;
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

/// Options controlling `run_server_with_options` (used by both foreground `acemusic serve` and
/// detached `acemusic daemon start`).
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// Core runtime configuration (`models_dir`, `port`, `mode`, `max_concurrency`, etc.).
    pub config: RuntimeConfig,
    /// Persistent local song library directory (`~/.acemusic/library`).
    pub library_dir: PathBuf,
    /// Use deterministic weight-free synthetic backend.
    pub synthetic: bool,
    /// Runtime label (`"foreground"` or `"daemon"`).
    pub runtime_mode: String,
    /// Optional idle timeout before unloading Metal weights to reclaim unified memory.
    pub idle_timeout: Option<Duration>,
    /// Per-instance 256-bit shutdown token (auto-generated if empty).
    pub shutdown_token: String,
    /// Optional bind address override (defaults to `127.0.0.1:<port>`).
    pub bind_addr: Option<SocketAddr>,
}

/// Starts the loopback HTTP/SSE/Studio server with default foreground options.
///
/// # Errors
/// Returns an error if Metal initialization, model loading, or TCP bind fails.
pub async fn run_server(cfg: RuntimeConfig, synthetic: bool) -> anyhow::Result<()> {
    let token = generate_shutdown_token()?;
    run_server_with_options(
        ServerOptions {
            config: cfg,
            library_dir: SongLibrary::default_dir(),
            synthetic,
            runtime_mode: "foreground".to_owned(),
            idle_timeout: None,
            shutdown_token: token,
            bind_addr: None,
        },
        None,
    )
    .await
}

/// Starts the HTTP/SSE/Studio/Library server with full daemon lifecycle hooks (`on_bound` fires
/// right after the TCP listener binds so daemon state files can be written atomically).
///
/// # Errors
/// Returns an error if Metal initialization, model loading, library opening, or TCP bind fails.
#[allow(clippy::too_many_lines)]
pub async fn run_server_with_options(
    opts: ServerOptions,
    on_bound: Option<Box<dyn FnOnce(SocketAddr) -> anyhow::Result<()> + Send>>,
) -> anyhow::Result<()> {
    let cfg = opts.config;
    let ctx =
        Arc::new(MetalContext::new().context("failed to initialize native Apple Metal runtime")?);
    let library = Arc::new(SongLibrary::open(&opts.library_dir).with_context(|| {
        format!(
            "failed opening song library '{}'",
            opts.library_dir.display()
        )
    })?);

    let backend: Arc<dyn GenerationBackend> = if opts.synthetic {
        Arc::new(SyntheticMusicBackend::default())
    } else {
        hub::ensure_model_ready(&cfg.models_dir).await?;
        let manifest = ModelManifest::load(&cfg.models_dir, cfg.lm_precision, cfg.loop_depth)
            .with_context(|| {
                format!(
                    "failed to load ACE-Music-V1-Flash weights from '{}'",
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
    let activity = Arc::new(ActivityTracker::new(opts.idle_timeout));
    let shutdown_notify = Arc::new(Notify::new());
    let shutdown_token = if opts.shutdown_token.is_empty() {
        generate_shutdown_token()?
    } else {
        opts.shutdown_token
    };

    // Spawn idle Metal weight-unload watchdog when configured (keeps daemon alive & reclaims RAM).
    let watchdog = opts.idle_timeout.map(|timeout| {
        let wd_activity = Arc::clone(&activity);
        let wd_actor = actor.handle();
        let wd_shutdown = Arc::clone(&shutdown_notify);
        tokio::spawn(async move {
            let check_interval = Duration::from_secs(15);
            loop {
                tokio::select! {
                    () = tokio::time::sleep(check_interval) => {
                        if wd_actor.is_model_loaded()
                            && wd_activity.idle_duration() >= timeout
                            && wd_actor.unload_models()
                        {
                            tracing::info!(
                                idle_secs = wd_activity.idle_duration().as_secs(),
                                "unloaded idle Metal weights to reclaim unified memory"
                            );
                        }
                    }
                    () = wd_shutdown.notified() => break,
                }
            }
        })
    });

    let state = Arc::new(AppState {
        actor: actor.handle(),
        hardware: hardware.clone(),
        default_mode: cfg.mode,
        library,
        models_dir: cfg.models_dir.clone(),
        runtime_mode: opts.runtime_mode.clone(),
        activity,
        shutdown_token,
        shutdown_notify: Arc::clone(&shutdown_notify),
    });
    let router = build_router(state);

    let addr = opts
        .bind_addr
        .unwrap_or_else(|| SocketAddr::from(cfg.bind_addr()));
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind loopback HTTP server at {addr}"))?;
    let bound_addr = listener.local_addr()?;

    if let Some(cb) = on_bound {
        cb(bound_addr)?;
    }

    tracing::info!(
        version = VERSION,
        addr = %bound_addr,
        studio_url = %format!("http://{bound_addr}/"),
        docs_url = %format!("http://{bound_addr}/docs"),
        gpu = %hardware.gpu,
        working_set_mib = hardware.working_set_mib,
        metallib_kb = hardware.metallib_kb,
        nax = hardware.nax,
        residency_sets = hardware.residency_sets,
        backend = %hardware.backend,
        runtime_mode = %opts.runtime_mode,
        attribution = ATTRIBUTION_TEXT,
        attribution_url = ATTRIBUTION_URL,
        "ace-music-rs local Metal Studio & HTTP/SSE server listening"
    );

    let (graceful_tx, graceful_rx) = tokio::sync::oneshot::channel::<()>();
    let mut server_task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = graceful_rx.await;
            })
            .await
    });

    tokio::select! {
        res = &mut server_task => {
            res.context("HTTP server task panicked")?
                .context("HTTP server terminated with error")?;
        }
        () = shutdown_signal(Arc::clone(&shutdown_notify)) => {
            // Wake SSE streams & idle watchdog and start draining open connections.
            shutdown_notify.notify_waiters();
            let _ = graceful_tx.send(());

            // Browser tabs often hold idle HTTP/1.1 Keep-Alive sockets open indefinitely; cap the
            // graceful HTTP drain at 2 seconds so Ctrl-C always returns promptly.
            if tokio::time::timeout(Duration::from_secs(2), &mut server_task)
                .await
                .is_err()
            {
                tracing::info!("forcing close of idle keep-alive HTTP connections after 2s drain");
                server_task.abort();
            }
        }
    }

    shutdown_notify.notify_waiters();
    if let Some(handle) = watchdog {
        handle.abort();
    }

    tracing::info!("shutting down MusicActor and draining active Metal jobs");
    if tokio::time::timeout(Duration::from_secs(5), actor.stop())
        .await
        .is_err()
    {
        tracing::warn!("timed out waiting 5s for active Metal job to drain; exiting");
    }
    Ok(())
}

async fn shutdown_signal(notify: Arc<Notify>) {
    #[cfg(unix)]
    {
        if let Ok(mut term) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    tracing::info!("received Ctrl+C shutdown signal");
                }
                _ = term.recv() => {
                    tracing::info!("received SIGTERM shutdown signal");
                }
                () = notify.notified() => {
                    tracing::info!("received internal shutdown signal");
                }
            }
            return;
        }
    }
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("received Ctrl+C shutdown signal");
        }
        () = notify.notified() => {
            tracing::info!("received internal shutdown signal");
        }
    }
}
