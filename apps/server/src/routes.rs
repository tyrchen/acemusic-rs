//! HTTP, Server-Sent Events (SSE), Studio `WebUI`, Song Library, Health, and Synchronous Agent
//! Compose routes for `ace-music-rs-server` (`clade:DES-438`).

use std::{
    convert::Infallible,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use ace_music_pipeline::{
    MusicActorHandle, PipelineError, SessionEvent, SessionSnapshot, SessionStatus,
};
use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, BUILTIN_PRESETS, Bpm, Caption, DurationSecs, ExecutionMode,
    GenerationRequest, Lyrics, PresetItem, SAMPLE_RATE, SaveSongInput, SavedSongMeta, Seed,
    SongLibrary, VERSION, find_preset, validate_song_id,
};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{
        Html, IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq as _;
use tokio::sync::{Notify, Semaphore, broadcast};
use validator::Validate as _;

/// Service identifier returned by `GET /health` to verify the server is `acemusic`.
pub const SERVICE_IDENTIFIER: &str = "acemusic";
/// HTTP header carrying the per-instance shutdown token for `POST /internal/shutdown`.
pub const SHUTDOWN_TOKEN_HEADER: &str = "x-acemusic-token";
/// Hard HTTP request body cap (256 KiB, `AGENTS.md § Resource Limits & DoS`).
pub const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;
/// Maximum concurrent SSE stream connections permitted before returning `429 Too Many Requests`.
pub const MAX_CONCURRENT_SSE_STREAMS: usize = 64;
/// Per-control-request timeout in seconds (`POST /api/songs`, `POST /cancel`).
const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);
/// Synchronous `/v1/compose` wait timeout (15 minutes — covers 10-minute song generation).
const COMPOSE_SYNC_TIMEOUT: Duration = Duration::from_mins(15);

/// Embedded offline-first single-file local Studio `WebUI` (`GET /`).
const STUDIO_HTML: &str = include_str!("../assets/index.html");
/// Embedded offline-first API, CLI & Motif/Agent integration docs (`GET /docs`).
const DOCS_HTML: &str = include_str!("../assets/docs.html");

struct SharedWav(Arc<Vec<u8>>);

impl AsRef<[u8]> for SharedWav {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

/// Lock-free monotonic request activity tracker powering `/health` telemetry and idle model unload.
#[derive(Debug)]
pub struct ActivityTracker {
    started_at: Instant,
    last_activity_ms: AtomicU64,
    in_flight: AtomicUsize,
    total_requests: AtomicU64,
    idle_timeout: Option<Duration>,
}

impl ActivityTracker {
    /// Creates a new activity tracker with optional idle model-unload timeout.
    #[must_use]
    pub fn new(idle_timeout: Option<Duration>) -> Self {
        Self {
            started_at: Instant::now(),
            last_activity_ms: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            idle_timeout,
        }
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Records a short non-streaming API request and resets the idle clock.
    pub fn touch(&self) {
        self.last_activity_ms
            .store(self.elapsed_ms(), Ordering::Release);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Begins tracking an active long-running request; drops guard automatically when finished.
    #[must_use]
    pub fn begin_request(self: &Arc<Self>) -> ActivityGuard {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.last_activity_ms
            .store(self.elapsed_ms(), Ordering::Release);
        ActivityGuard {
            tracker: Arc::clone(self),
        }
    }

    /// Seconds since server startup.
    #[must_use]
    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    /// Current active in-flight generation count.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Total non-health API requests handled since startup.
    #[must_use]
    pub fn total_requests(&self) -> u64 {
        self.total_requests.load(Ordering::Relaxed)
    }

    /// Idle duration since the last activity (`0` while any request is in flight).
    #[must_use]
    pub fn idle_duration(&self) -> Duration {
        if self.in_flight() > 0 {
            return Duration::ZERO;
        }
        let last = self.last_activity_ms.load(Ordering::Acquire);
        let now = self.elapsed_ms();
        Duration::from_millis(now.saturating_sub(last))
    }

    /// Configured idle timeout in seconds, if enabled.
    #[must_use]
    pub fn idle_timeout_secs(&self) -> Option<u64> {
        self.idle_timeout.map(|d| d.as_secs())
    }
}

/// RAII guard decrementing `in_flight` and stamping `last_activity_ms` on drop.
#[derive(Debug)]
pub struct ActivityGuard {
    tracker: Arc<ActivityTracker>,
}

impl Drop for ActivityGuard {
    fn drop(&mut self) {
        self.tracker
            .last_activity_ms
            .store(self.tracker.elapsed_ms(), Ordering::Release);
        self.tracker.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Hardware summary exposed by `GET /api/hardware`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    /// Apple GPU device name (e.g. `"Apple M5 Pro"`).
    pub gpu: String,
    /// Recommended maximum GPU working set in MiB.
    pub working_set_mib: u64,
    /// Embedded AOT `.metallib` payload size in KiB.
    pub metallib_kb: usize,
    /// Whether Metal 4 NAX tensor-ops matmul is active.
    pub nax: bool,
    /// Whether Metal residency sets are supported.
    pub residency_sets: bool,
    /// Active inference backend identifier.
    pub backend: String,
}

/// Service identity and community-license attribution exposed by `GET /api/identity`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IdentityInfo {
    /// Service name (`"ace-music-rs"`).
    pub service: String,
    /// Crate version.
    pub version: String,
    /// Required community-license attribution name (`"ACE Music"`).
    pub attribution: String,
    /// Required community-license attribution URL (`"https://acemusic.ai"`).
    pub attribution_url: String,
    /// Active inference backend identifier.
    pub backend: String,
    /// Default scheduling mode.
    pub mode: ExecutionMode,
}

/// Live daemon & server health payload returned by `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    /// Service discriminator (`"acemusic"`).
    pub service: String,
    /// Readiness status (`"ok"`).
    pub status: String,
    /// Server version.
    pub version: String,
    /// Apple GPU device name.
    pub gpu: String,
    /// Active inference backend identifier (`"metal-native"` or `"synthetic-deterministic"`).
    pub backend: String,
    /// Whether Metal weights are currently resident in unified memory (`false` after idle unload).
    pub model_loaded: bool,
    /// Configured models directory path.
    pub models_dir: String,
    /// Persistent local song library path.
    pub library_dir: String,
    /// Output audio sample rate (`48_000`).
    pub sample_rate: u32,
    /// Server OS process ID.
    pub pid: u32,
    /// Runtime mode (`"daemon"` or `"foreground"`).
    pub runtime_mode: String,
    /// Default scheduling mode.
    pub default_mode: ExecutionMode,
    /// Seconds since startup.
    pub uptime_secs: u64,
    /// Seconds since last non-health request.
    pub idle_secs: u64,
    /// Configured idle model-unload timeout in seconds, if enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_secs: Option<u64>,
    /// Active in-flight generation requests.
    pub in_flight: usize,
    /// Total non-health requests handled since startup.
    pub total_requests: u64,
    /// Required attribution name.
    pub attribution: String,
    /// Required attribution URL.
    pub attribution_url: String,
}

/// Shared Axum router state.
#[derive(Clone)]
pub struct AppState {
    /// Handle to the running [`ace_music_pipeline::MusicActor`].
    pub actor: MusicActorHandle,
    /// Probed Apple Metal hardware capabilities.
    pub hardware: HardwareInfo,
    /// Default scheduling mode.
    pub default_mode: ExecutionMode,
    /// Persistent local song library (`~/.acemusic/library`).
    pub library: Arc<SongLibrary>,
    /// Models directory shown in `/health`.
    pub models_dir: PathBuf,
    /// Runtime mode (`"daemon"` or `"foreground"`).
    pub runtime_mode: String,
    /// Activity tracker for `/health` and idle model unload.
    pub activity: Arc<ActivityTracker>,
    /// Per-instance 256-bit shutdown token authorizing `POST /internal/shutdown`.
    pub shutdown_token: String,
    /// Signal notifying the HTTP server to initiate graceful shutdown.
    pub shutdown_notify: Arc<Notify>,
}

impl std::fmt::Debug for AppState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppState")
            .field("actor", &self.actor)
            .field("hardware", &self.hardware)
            .field("default_mode", &self.default_mode)
            .field("runtime_mode", &self.runtime_mode)
            .field("shutdown_token", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct RouterState {
    app: Arc<AppState>,
    sse_limiter: Arc<Semaphore>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct SubmitResponse {
    session_id: String,
    status: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct CancelResponse {
    session_id: String,
    cancelled: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SaveSessionRequest {
    title: String,
    #[serde(default)]
    preset: Option<String>,
}

/// Agent / Motif-friendly synchronous composition request accepted by `POST /v1/compose`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComposeRequest {
    /// Natural-language musical description (optional if `preset` is set).
    #[serde(default)]
    pub caption: Option<String>,
    /// Optional built-in preset ID (`GET /api/presets`).
    #[serde(default)]
    pub preset: Option<String>,
    /// Optional song lyrics (empty / `[Instrumental]` produces instrumental audio).
    #[serde(default)]
    pub lyrics: Option<String>,
    /// Optional target duration in seconds (`1..=600`).
    #[serde(default)]
    pub duration: Option<u16>,
    /// Optional tempo in BPM (`20..=300`).
    #[serde(default)]
    pub bpm: Option<u16>,
    /// Enable intermediate ABC symbolic score stage.
    #[serde(default)]
    pub use_abc: bool,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional execution scheduling mode (`streamed`, `whole-song`, `staged`).
    #[serde(default)]
    pub mode: Option<ExecutionMode>,
    /// Optional title to automatically save this take into the persistent library.
    #[serde(default)]
    pub save_title: Option<String>,
    /// Output format: `"json"` (default) or `"wav"` (returns raw 24-bit stereo WAV bytes).
    #[serde(default)]
    pub format: Option<String>,
}

/// Response returned by `POST /v1/compose` when `format` is `"json"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ComposeResponse {
    /// Ephemeral generation session ID.
    pub session_id: String,
    /// Relative URL to fetch the mastered 24-bit WAV (`"/api/songs/{id}/audio.wav"`).
    pub audio_url: String,
    /// Planned or pinned caption.
    pub caption: String,
    /// Planned or pinned tempo in BPM.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bpm: Option<u16>,
    /// Planned key/scale.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyscale: Option<String>,
    /// Planned time signature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timesignature: Option<String>,
    /// Planned language code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional ABC score.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub abc: Option<String>,
    /// Final audio duration in seconds.
    pub duration_secs: f32,
    /// Mastered WAV size in bytes.
    pub wav_bytes: usize,
    /// Time to first committed audio chunk in milliseconds.
    pub ttfa_ms: u64,
    /// Total elapsed milliseconds.
    pub elapsed_ms: u64,
    /// Saved library record if `saveTitle` was provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved: Option<SavedSongMeta>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ApiErrorBody {
    error: String,
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

impl From<PipelineError> for ApiError {
    fn from(err: PipelineError) -> Self {
        match err {
            PipelineError::SessionNotFound(msg) => Self::new(StatusCode::NOT_FOUND, msg),
            PipelineError::CapacityExceeded(msg) => Self::new(StatusCode::TOO_MANY_REQUESTS, msg),
            PipelineError::ActorClosed => {
                Self::new(StatusCode::SERVICE_UNAVAILABLE, "server is shutting down")
            }
            PipelineError::Cancelled => Self::new(StatusCode::CONFLICT, "generation cancelled"),
            other => Self::new(StatusCode::INTERNAL_SERVER_ERROR, other.to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ApiErrorBody {
                error: self.message,
            }),
        )
            .into_response()
    }
}

/// Strict allowlist validator for session IDs (`^[a-zA-Z0-9_-]{1,64}$`).
fn validate_session_id(id: &str) -> Result<(), ApiError> {
    validate_song_id(id).map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid id format (allowed: [a-zA-Z0-9_-]{1,64})",
        )
    })
}

/// Builds the complete local HTTP/SSE/Studio/Library Axum [`Router`].
pub fn build_router(state: Arc<AppState>) -> Router {
    let router_state = RouterState {
        app: state,
        sse_limiter: Arc::new(Semaphore::new(MAX_CONCURRENT_SSE_STREAMS)),
    };
    Router::new()
        .route("/", get(get_studio_html))
        .route("/docs", get(get_docs_html))
        .route("/health", get(get_health))
        .route("/internal/shutdown", post(post_internal_shutdown))
        .route("/api/identity", get(get_identity))
        .route("/api/hardware", get(get_hardware))
        .route("/api/presets", get(get_presets))
        .route("/api/songs", post(post_song))
        .route("/api/songs/{id}", get(get_song))
        .route("/api/songs/{id}/events", get(get_song_events))
        .route("/api/songs/{id}/cancel", post(post_song_cancel))
        .route("/api/songs/{id}/audio.wav", get(get_song_wav))
        .route("/api/songs/{id}/save", post(post_song_save))
        .route("/api/library", get(get_library_list))
        .route("/api/library/{id}", get(get_library_item))
        .route("/api/library/{id}", delete(delete_library_item))
        .route("/api/library/{id}/audio.wav", get(get_library_wav))
        .route("/v1/compose", post(post_v1_compose))
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .with_state(router_state)
}

async fn get_studio_html() -> Html<&'static str> {
    Html(STUDIO_HTML)
}

async fn get_docs_html() -> Html<&'static str> {
    Html(DOCS_HTML)
}

async fn get_health(State(state): State<RouterState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        service: SERVICE_IDENTIFIER.to_owned(),
        status: "ok".to_owned(),
        version: VERSION.to_owned(),
        gpu: state.app.hardware.gpu.clone(),
        backend: state.app.actor.backend_name().to_owned(),
        model_loaded: state.app.actor.is_model_loaded(),
        models_dir: state.app.models_dir.display().to_string(),
        library_dir: state.app.library.root().display().to_string(),
        sample_rate: SAMPLE_RATE,
        pid: std::process::id(),
        runtime_mode: state.app.runtime_mode.clone(),
        default_mode: state.app.default_mode,
        uptime_secs: state.app.activity.uptime_secs(),
        idle_secs: state.app.activity.idle_duration().as_secs(),
        idle_timeout_secs: state.app.activity.idle_timeout_secs(),
        in_flight: state.app.activity.in_flight(),
        total_requests: state.app.activity.total_requests(),
        attribution: ATTRIBUTION_TEXT.to_owned(),
        attribution_url: ATTRIBUTION_URL.to_owned(),
    })
}

async fn post_internal_shutdown(
    State(state): State<RouterState>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let provided = headers
        .get(SHUTDOWN_TOKEN_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let expected = state.app.shutdown_token.as_bytes();
    let matches = !provided.is_empty()
        && provided.len() == expected.len()
        && bool::from(provided.as_bytes().ct_eq(expected));
    if !matches {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "invalid shutdown token",
        ));
    }
    tracing::info!("authenticated /internal/shutdown received");
    state.app.shutdown_notify.notify_waiters();
    Ok(StatusCode::ACCEPTED)
}

async fn get_identity(State(state): State<RouterState>) -> Json<IdentityInfo> {
    state.app.activity.touch();
    Json(IdentityInfo {
        service: "ace-music-rs".to_owned(),
        version: VERSION.to_owned(),
        attribution: ATTRIBUTION_TEXT.to_owned(),
        attribution_url: ATTRIBUTION_URL.to_owned(),
        backend: state.app.actor.backend_name().to_owned(),
        mode: state.app.default_mode,
    })
}

async fn get_hardware(State(state): State<RouterState>) -> Json<HardwareInfo> {
    state.app.activity.touch();
    Json(state.app.hardware.clone())
}

async fn get_presets(State(state): State<RouterState>) -> Json<Vec<PresetItem>> {
    state.app.activity.touch();
    Json(BUILTIN_PRESETS.iter().map(PresetItem::from).collect())
}

async fn post_song(
    State(state): State<RouterState>,
    Json(request): Json<GenerationRequest>,
) -> Result<(StatusCode, Json<SubmitResponse>), ApiError> {
    state.app.activity.touch();
    request
        .validate()
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, format!("validation failed: {e}")))?;

    let session_id = tokio::time::timeout(CONTROL_TIMEOUT, state.app.actor.submit(request))
        .await
        .map_err(|_| ApiError::new(StatusCode::GATEWAY_TIMEOUT, "submit timed out"))??;

    Ok((
        StatusCode::ACCEPTED,
        Json(SubmitResponse {
            session_id,
            status: "queued",
        }),
    ))
}

async fn get_song(
    State(state): State<RouterState>,
    Path(id): Path<String>,
) -> Result<Json<SessionSnapshot>, ApiError> {
    validate_session_id(&id)?;
    let snap =
        state.app.actor.snapshot(&id).ok_or_else(|| {
            ApiError::new(StatusCode::NOT_FOUND, format!("session not found: {id}"))
        })?;
    Ok(Json(snap))
}

async fn post_song_cancel(
    State(state): State<RouterState>,
    Path(id): Path<String>,
) -> Result<Json<CancelResponse>, ApiError> {
    state.app.activity.touch();
    validate_session_id(&id)?;
    tokio::time::timeout(CONTROL_TIMEOUT, state.app.actor.cancel(&id))
        .await
        .map_err(|_| ApiError::new(StatusCode::GATEWAY_TIMEOUT, "cancel timed out"))??;
    Ok(Json(CancelResponse {
        session_id: id,
        cancelled: true,
    }))
}

async fn get_song_wav(
    State(state): State<RouterState>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    state.app.activity.touch();
    validate_session_id(&id)?;
    let wav = state.app.actor.wav_bytes(&id)?;
    let disposition = format!("attachment; filename=\"{id}.wav\"");
    let disp_val = HeaderValue::from_str(&disposition)
        .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "invalid header"))?;

    let mut resp = Response::new(Body::from(Bytes::from_owner(SharedWav(wav))));
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    resp.headers_mut()
        .insert(header::CONTENT_DISPOSITION, disp_val);
    Ok(resp)
}

async fn post_song_save(
    State(state): State<RouterState>,
    Path(id): Path<String>,
    Json(body): Json<SaveSessionRequest>,
) -> Result<(StatusCode, Json<SavedSongMeta>), ApiError> {
    state.app.activity.touch();
    validate_session_id(&id)?;
    let snap =
        state.app.actor.snapshot(&id).ok_or_else(|| {
            ApiError::new(StatusCode::NOT_FOUND, format!("session not found: {id}"))
        })?;
    if snap.status != SessionStatus::Completed {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "session must be completed before saving to library",
        ));
    }
    let wav = state.app.actor.wav_bytes(&id)?;
    let lib = Arc::clone(&state.app.library);
    let input = SaveSongInput {
        id: None,
        title: body.title,
        caption: snap.caption,
        lyrics: snap.lyrics,
        bpm: snap.bpm,
        keyscale: snap.keyscale,
        timesignature: snap.timesignature,
        language: snap.language,
        abc: snap.abc,
        preset: body.preset,
        mode: snap.mode,
        seed: snap.seed,
        duration_secs: snap.duration_secs.unwrap_or(0.0),
    };
    let saved = tokio::task::spawn_blocking(move || lib.save(input, &wav))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok((StatusCode::CREATED, Json(saved)))
}

async fn get_library_list(
    State(state): State<RouterState>,
) -> Result<Json<Vec<SavedSongMeta>>, ApiError> {
    state.app.activity.touch();
    let lib = Arc::clone(&state.app.library);
    let items = tokio::task::spawn_blocking(move || lib.list())
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(items))
}

async fn get_library_item(
    State(state): State<RouterState>,
    Path(id): Path<String>,
) -> Result<Json<SavedSongMeta>, ApiError> {
    state.app.activity.touch();
    validate_session_id(&id)?;
    let lib = Arc::clone(&state.app.library);
    let meta = tokio::task::spawn_blocking(move || lib.get_meta(&id))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::NOT_FOUND, e.to_string()))?;
    Ok(Json(meta))
}

async fn delete_library_item(
    State(state): State<RouterState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    state.app.activity.touch();
    validate_session_id(&id)?;
    let lib = Arc::clone(&state.app.library);
    let existed = tokio::task::spawn_blocking(move || lib.delete(&id))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if existed {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "library item not found",
        ))
    }
}

async fn get_library_wav(
    State(state): State<RouterState>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    state.app.activity.touch();
    validate_session_id(&id)?;
    let lib = Arc::clone(&state.app.library);
    let id_copy = id.clone();
    let wav = tokio::task::spawn_blocking(move || lib.read_wav(&id_copy))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::NOT_FOUND, e.to_string()))?;
    let disposition = format!("attachment; filename=\"{id}.wav\"");
    let disp_val = HeaderValue::from_str(&disposition)
        .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "invalid header"))?;
    let mut resp = Response::new(Body::from(wav));
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    resp.headers_mut()
        .insert(header::CONTENT_DISPOSITION, disp_val);
    Ok(resp)
}

#[allow(clippy::too_many_lines)]
async fn post_v1_compose(
    State(state): State<RouterState>,
    headers: HeaderMap,
    Json(req): Json<ComposeRequest>,
) -> Result<Response, ApiError> {
    let _guard = state.app.activity.begin_request();

    let preset_obj = match req.preset.as_deref() {
        Some(id) => Some(find_preset(id).ok_or_else(|| {
            ApiError::new(StatusCode::BAD_REQUEST, format!("unknown preset '{id}'"))
        })?),
        None => None,
    };

    let caption_str = match (req.caption.as_deref(), preset_obj) {
        (Some(c), Some(p)) if !c.trim().is_empty() => format!("{}; {}", p.caption, c.trim()),
        (Some(c), None) if !c.trim().is_empty() => c.trim().to_owned(),
        (_, Some(p)) => p.caption.to_owned(),
        _ => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "provide either 'caption' or 'preset'",
            ));
        }
    };

    let lyrics_str = req.lyrics.unwrap_or_else(|| "[Instrumental]".to_owned());
    let duration = req
        .duration
        .or_else(|| preset_obj.map(|p| p.default_duration_secs))
        .map(DurationSecs::new)
        .transpose()
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
    let bpm = req
        .bpm
        .or_else(|| preset_obj.map(|p| p.default_bpm))
        .map(Bpm::new)
        .transpose()
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;

    let gen_req = GenerationRequest::builder()
        .caption(
            Caption::new(caption_str)
                .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?,
        )
        .lyrics(
            Lyrics::new(lyrics_str)
                .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?,
        )
        .duration(duration)
        .bpm(bpm)
        .use_abc(req.use_abc)
        .seed(req.seed.map(Seed))
        .mode(req.mode.unwrap_or(state.app.default_mode))
        .build();
    gen_req
        .validate()
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, format!("validation failed: {e}")))?;

    let session_id = state.app.actor.submit(gen_req).await?;
    let (replayed, mut rx) = state.app.actor.subscribe(&session_id)?;

    let mut finished = replayed.iter().any(is_terminal);
    if !finished {
        let wait_fut = async {
            loop {
                match rx.recv().await {
                    Ok(ev) if is_terminal(&ev) => break,
                    Ok(_) => {}
                    Err(broadcast::error::RecvError::Closed) => break,
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        if state.app.actor.snapshot(&session_id).is_some_and(|s| {
                            matches!(
                                s.status,
                                SessionStatus::Completed
                                    | SessionStatus::Cancelled
                                    | SessionStatus::Failed
                            )
                        }) {
                            break;
                        }
                    }
                }
            }
        };
        if tokio::time::timeout(COMPOSE_SYNC_TIMEOUT, wait_fut)
            .await
            .is_err()
        {
            let _ = state.app.actor.cancel(&session_id).await;
            return Err(ApiError::new(
                StatusCode::GATEWAY_TIMEOUT,
                "composition timed out",
            ));
        }
        finished = true;
    }
    let _ = finished;

    let snap = state
        .app
        .actor
        .snapshot(&session_id)
        .ok_or_else(|| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "session missing"))?;
    match snap.status {
        SessionStatus::Completed => {}
        SessionStatus::Cancelled => {
            return Err(ApiError::new(StatusCode::CONFLICT, "generation cancelled"));
        }
        SessionStatus::Failed => {
            return Err(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                snap.error.unwrap_or_else(|| "generation failed".to_owned()),
            ));
        }
        SessionStatus::Queued | SessionStatus::Running => {
            return Err(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "generation did not reach terminal state",
            ));
        }
    }

    let wav = state.app.actor.wav_bytes(&session_id)?;

    let saved = if let Some(title) = req.save_title {
        let lib = Arc::clone(&state.app.library);
        let wav_copy = Arc::clone(&wav);
        let input = SaveSongInput {
            id: None,
            title,
            caption: snap.caption.clone(),
            lyrics: snap.lyrics.clone(),
            bpm: snap.bpm,
            keyscale: snap.keyscale.clone(),
            timesignature: snap.timesignature.clone(),
            language: snap.language.clone(),
            abc: snap.abc.clone(),
            preset: req.preset.clone(),
            mode: snap.mode,
            seed: snap.seed,
            duration_secs: snap.duration_secs.unwrap_or(0.0),
        };
        let meta = tokio::task::spawn_blocking(move || lib.save(input, &wav_copy))
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
        Some(meta)
    } else {
        None
    };

    let wants_wav = req
        .format
        .as_deref()
        .is_some_and(|f| f.eq_ignore_ascii_case("wav"))
        || headers
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|a| a.contains("audio/wav"));

    if wants_wav {
        let mut resp = Response::new(Body::from(Bytes::from_owner(SharedWav(wav))));
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
        if let Ok(v) = HeaderValue::from_str(&session_id) {
            resp.headers_mut().insert("x-acemusic-session-id", v);
        }
        if let Ok(v) = HeaderValue::from_str(&format!("{:.3}", snap.duration_secs.unwrap_or(0.0))) {
            resp.headers_mut().insert("x-acemusic-duration-secs", v);
        }
        return Ok(resp);
    }

    let payload = ComposeResponse {
        audio_url: format!("/api/songs/{session_id}/audio.wav"),
        session_id,
        caption: snap.caption,
        bpm: snap.bpm,
        keyscale: snap.keyscale,
        timesignature: snap.timesignature,
        language: snap.language,
        abc: snap.abc,
        duration_secs: snap.duration_secs.unwrap_or(0.0),
        wav_bytes: snap.wav_bytes.unwrap_or(wav.len()),
        ttfa_ms: snap.ttfa_ms.unwrap_or(0),
        elapsed_ms: snap.elapsed_ms.unwrap_or(0),
        saved,
    };
    Ok(Json(payload).into_response())
}

fn is_terminal(ev: &SessionEvent) -> bool {
    matches!(
        ev,
        SessionEvent::Completed { .. } | SessionEvent::Cancelled | SessionEvent::Failed { .. }
    )
}

fn terminal_event_from_snapshot(snap: &SessionSnapshot) -> Option<SessionEvent> {
    match snap.status {
        SessionStatus::Completed => {
            let duration_secs = snap.duration_secs.unwrap_or(0.0);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let total_samples = (duration_secs * (SAMPLE_RATE as f32)).round().max(0.0) as usize;
            Some(SessionEvent::Completed {
                total_samples,
                duration_secs,
                wav_bytes: snap.wav_bytes.unwrap_or(0),
                ttfa_ms: snap.ttfa_ms.unwrap_or(0),
                elapsed_ms: snap.elapsed_ms.unwrap_or(0),
            })
        }
        SessionStatus::Cancelled => Some(SessionEvent::Cancelled),
        SessionStatus::Failed => Some(SessionEvent::Failed {
            message: snap
                .error
                .clone()
                .unwrap_or_else(|| "generation failed".to_owned()),
        }),
        SessionStatus::Queued | SessionStatus::Running => None,
    }
}

fn serialize_sse_event(ev: &SessionEvent) -> Event {
    let payload = serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_owned());
    Event::default().data(payload)
}

async fn get_song_events(
    State(state): State<RouterState>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    validate_session_id(&id)?;
    let permit = Arc::clone(&state.sse_limiter)
        .try_acquire_owned()
        .map_err(|_| {
            ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "too many concurrent SSE streams",
            )
        })?;
    let (replayed, mut rx) = state.app.actor.subscribe(&id)?;
    let actor = state.app.actor.clone();
    let shutdown_notify = Arc::clone(&state.app.shutdown_notify);
    let activity_guard = state.app.activity.begin_request();
    let (tx, stream_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let _sse_permit = permit;
        let _activity = activity_guard;
        for ev in replayed {
            let terminal = is_terminal(&ev);
            if tx.send(Ok(serialize_sse_event(&ev))).await.is_err() || terminal {
                return;
            }
        }
        if let Some(snap) = actor.snapshot(&id)
            && let Some(term) = terminal_event_from_snapshot(&snap)
        {
            let _ = tx.send(Ok(serialize_sse_event(&term))).await;
            return;
        }
        loop {
            tokio::select! {
                () = shutdown_notify.notified() => break,
                res = rx.recv() => match res {
                    Ok(ev) => {
                        let terminal = is_terminal(&ev);
                        if tx.send(Ok(serialize_sse_event(&ev))).await.is_err() || terminal {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        if let Some(snap) = actor.snapshot(&id)
                            && let Some(term) = terminal_event_from_snapshot(&snap)
                        {
                            let _ = tx.send(Ok(serialize_sse_event(&term))).await;
                            break;
                        }
                    }
                }
            }
        }
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(stream_rx);
    Ok(Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15))))
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;

    use ace_music_pipeline::{MusicActor, SyntheticMusicBackend};
    use tempfile::TempDir;
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::{TcpListener, TcpStream},
    };

    use super::*;

    async fn spawn_test_server(
        backend: SyntheticMusicBackend,
    ) -> anyhow::Result<(SocketAddr, MusicActor, TempDir)> {
        let tmp = tempfile::tempdir()?;
        let library = Arc::new(SongLibrary::open(tmp.path())?);
        let actor = MusicActor::spawn(Arc::new(backend), 1);
        let state = Arc::new(AppState {
            actor: actor.handle(),
            hardware: HardwareInfo {
                gpu: "Apple Test Metal".to_owned(),
                working_set_mib: 32_768,
                metallib_kb: 167,
                nax: true,
                residency_sets: true,
                backend: "synthetic-deterministic".to_owned(),
            },
            default_mode: ExecutionMode::Streamed,
            library,
            models_dir: PathBuf::from("/tmp/models"),
            runtime_mode: "foreground".to_owned(),
            activity: Arc::new(ActivityTracker::new(None)),
            shutdown_token: "test-secret-token-123456".to_owned(),
            shutdown_notify: Arc::new(Notify::new()),
        });
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok((addr, actor, tmp))
    }

    async fn raw_http(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> anyhow::Result<(u16, Vec<u8>)> {
        let mut stream = TcpStream::connect(addr).await?;
        let payload = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: \
             application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes()).await?;
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await?;

        let header_end = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| anyhow::anyhow!("malformed HTTP response"))?;
        let head = std::str::from_utf8(resp.get(..header_end).unwrap_or_default())?;
        let status: u16 = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .ok_or_else(|| anyhow::anyhow!("missing status line"))?
            .parse()?;
        let body_bytes = resp.get(header_end + 4..).unwrap_or_default().to_vec();
        Ok((status, body_bytes))
    }

    #[tokio::test]
    async fn test_should_serve_studio_presets_health_sse_library_and_v1_compose()
    -> anyhow::Result<()> {
        let (addr, actor, _tmp) = spawn_test_server(SyntheticMusicBackend {
            window_delay_ms: 0,
            max_frames: 16,
        })
        .await?;

        // Studio HTML & Docs HTML
        let (st, studio_body) = raw_http(addr, "GET", "/", None).await?;
        assert_eq!(st, 200);
        assert!(String::from_utf8(studio_body)?.contains("ACE Music"));

        let (st, docs_body) = raw_http(addr, "GET", "/docs", None).await?;
        assert_eq!(st, 200);
        assert!(String::from_utf8(docs_body)?.contains("Motif"));

        // Health & Presets
        let (st, health_body) = raw_http(addr, "GET", "/health", None).await?;
        assert_eq!(st, 200);
        let health: HealthResponse = serde_json::from_slice(&health_body)?;
        assert_eq!(health.service, SERVICE_IDENTIFIER);
        assert!(health.model_loaded);

        let (st, presets_body) = raw_http(addr, "GET", "/api/presets", None).await?;
        assert_eq!(st, 200);
        let presets: Vec<PresetItem> = serde_json::from_slice(&presets_body)?;
        assert!(presets.iter().any(|p| p.id == "motif-tech"));

        // Unauthorized shutdown rejected
        let (st, _) = raw_http(addr, "POST", "/internal/shutdown", None).await?;
        assert_eq!(st, 401);

        // Synchronous agent compose + auto-save to persistent library
        let (st, comp_body) = raw_http(
            addr,
            "POST",
            "/v1/compose",
            Some(r#"{"preset":"motif-tech","duration":30,"seed":7,"saveTitle":"Motif Cue 01"}"#),
        )
        .await?;
        assert_eq!(st, 200);
        let comp: ComposeResponse = serde_json::from_slice(&comp_body)?;
        assert!(comp.wav_bytes > 44);
        let saved = comp
            .saved
            .ok_or_else(|| anyhow::anyhow!("expected saved library record"))?;

        // Fetch saved WAV from library & verify RIFF/WAVE
        let (st, lib_wav) = raw_http(
            addr,
            "GET",
            &format!("/api/library/{}/audio.wav", saved.id),
            None,
        )
        .await?;
        assert_eq!(st, 200);
        assert_eq!(lib_wav.get(..4), Some(b"RIFF".as_slice()));

        // Delete from library
        let (st, _) = raw_http(addr, "DELETE", &format!("/api/library/{}", saved.id), None).await?;
        assert_eq!(st, 204);

        actor.stop().await;
        Ok(())
    }

    #[tokio::test]
    async fn test_should_reject_path_traversal_session_id() -> anyhow::Result<()> {
        let (addr, actor, _tmp) = spawn_test_server(SyntheticMusicBackend::default()).await?;
        let (st, _) = raw_http(addr, "GET", "/api/songs/..%2Fetc", None).await?;
        assert_eq!(st, 400);
        actor.stop().await;
        Ok(())
    }
}
