//! HTTP and Server-Sent Events (SSE) API routes for `ace-music-rs-server` (`clade:DES-438`).

use std::{convert::Infallible, sync::Arc, time::Duration};

use ace_music_pipeline::{
    MusicActorHandle, PipelineError, SessionEvent, SessionSnapshot, SessionStatus,
};
use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, ExecutionMode, GenerationRequest, SAMPLE_RATE, VERSION,
};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use tokio::sync::{Semaphore, broadcast};
use validator::Validate as _;

/// Hard HTTP request body cap (256 KiB, `AGENTS.md § Resource Limits & DoS`).
pub const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;
/// Maximum concurrent SSE stream connections permitted before returning `429 Too Many Requests`.
pub const MAX_CONCURRENT_SSE_STREAMS: usize = 64;
/// Per-control-request timeout in seconds (`POST /api/songs`, `POST /cancel`).
const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);

struct SharedWav(Arc<Vec<u8>>);

impl AsRef<[u8]> for SharedWav {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

#[derive(Clone)]
struct RouterState {
    app: Arc<AppState>,
    sse_limiter: Arc<Semaphore>,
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

/// Shared Axum router state.
#[derive(Debug, Clone)]
pub struct AppState {
    /// Handle to the running [`ace_music_pipeline::MusicActor`].
    pub actor: MusicActorHandle,
    /// Probed Apple Metal hardware capabilities.
    pub hardware: HardwareInfo,
    /// Default scheduling mode.
    pub default_mode: ExecutionMode,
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
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid session_id format (allowed: [a-zA-Z0-9_-]{1,64})",
        ));
    }
    Ok(())
}

/// Builds the complete local HTTP/SSE Axum [`Router`] with strict 256 KiB body cap and bounded SSE
/// concurrency.
pub fn build_router(state: Arc<AppState>) -> Router {
    let router_state = RouterState {
        app: state,
        sse_limiter: Arc::new(Semaphore::new(MAX_CONCURRENT_SSE_STREAMS)),
    };
    Router::new()
        .route("/api/identity", get(get_identity))
        .route("/api/hardware", get(get_hardware))
        .route("/api/songs", post(post_song))
        .route("/api/songs/{id}", get(get_song))
        .route("/api/songs/{id}/events", get(get_song_events))
        .route("/api/songs/{id}/cancel", post(post_song_cancel))
        .route("/api/songs/{id}/audio.wav", get(get_song_wav))
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .with_state(router_state)
}

async fn get_identity(State(state): State<RouterState>) -> Json<IdentityInfo> {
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
    Json(state.app.hardware.clone())
}

async fn post_song(
    State(state): State<RouterState>,
    Json(request): Json<GenerationRequest>,
) -> Result<(StatusCode, Json<SubmitResponse>), ApiError> {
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
    validate_session_id(&id)?;
    let wav = state.app.actor.wav_bytes(&id)?;
    let disposition = format!("attachment; filename=\"{id}.wav\"");
    let disp_val = HeaderValue::from_str(&disposition)
        .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "invalid header"))?;

    // Zero-copy shared bytes body (avoids cloning 50–173 MiB WAV payloads per GET).
    let mut resp = Response::new(Body::from(Bytes::from_owner(SharedWav(wav))));
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    resp.headers_mut()
        .insert(header::CONTENT_DISPOSITION, disp_val);
    Ok(resp)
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
    let (tx, stream_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let _sse_permit = permit;
        for ev in replayed {
            let terminal = is_terminal(&ev);
            if tx.send(Ok(serialize_sse_event(&ev))).await.is_err() || terminal {
                return;
            }
        }
        // Handle late subscriber if terminal status was already recorded.
        if let Some(snap) = actor.snapshot(&id)
            && let Some(term) = terminal_event_from_snapshot(&snap)
        {
            let _ = tx.send(Ok(serialize_sse_event(&term))).await;
            return;
        }
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let terminal = is_terminal(&ev);
                    if tx.send(Ok(serialize_sse_event(&ev))).await.is_err() || terminal {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Closed) => break,
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    // Recover cleanly if a terminal event fell out of the broadcast ring.
                    if let Some(snap) = actor.snapshot(&id)
                        && let Some(term) = terminal_event_from_snapshot(&snap)
                    {
                        let _ = tx.send(Ok(serialize_sse_event(&term))).await;
                        break;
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
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::{TcpListener, TcpStream},
    };

    use super::*;

    async fn spawn_test_server(
        backend: SyntheticMusicBackend,
    ) -> anyhow::Result<(SocketAddr, MusicActor)> {
        let actor = MusicActor::spawn(Arc::new(backend), 1);
        let state = Arc::new(AppState {
            actor: actor.handle(),
            hardware: HardwareInfo {
                gpu: "Apple Test Metal".to_owned(),
                working_set_mib: 32_768,
                metallib_kb: 78,
                nax: true,
                residency_sets: true,
                backend: "synthetic-deterministic".to_owned(),
            },
            default_mode: ExecutionMode::Streamed,
        });
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok((addr, actor))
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
    async fn test_should_serve_identity_hardware_sse_and_mastered_wav() -> anyhow::Result<()> {
        let (addr, actor) = spawn_test_server(SyntheticMusicBackend {
            window_delay_ms: 0,
            max_frames: 16,
        })
        .await?;

        let (st, id_body) = raw_http(addr, "GET", "/api/identity", None).await?;
        assert_eq!(st, 200);
        let id_str = String::from_utf8(id_body)?;
        assert!(id_str.contains(ATTRIBUTION_TEXT));
        assert!(id_str.contains(ATTRIBUTION_URL));

        let (st, hw_body) = raw_http(addr, "GET", "/api/hardware", None).await?;
        assert_eq!(st, 200);
        assert!(String::from_utf8(hw_body)?.contains("Apple Test Metal"));

        // Reject invalid unknown field on POST /api/songs
        let (bad_st, _) = raw_http(
            addr,
            "POST",
            "/api/songs",
            Some(r#"{"caption":"test","unknownField":123}"#),
        )
        .await?;
        assert_eq!(bad_st, 422);

        // Submit valid song generation request
        let (sub_st, sub_body) = raw_http(
            addr,
            "POST",
            "/api/songs",
            Some(r#"{"caption":"Warm synth ambient","duration":30,"useAbc":true,"seed":7}"#),
        )
        .await?;
        assert_eq!(sub_st, 202);
        let parsed: serde_json::Value = serde_json::from_slice(&sub_body)?;
        let session_id = parsed
            .get("sessionId")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?
            .to_owned();

        // Stream SSE events until terminal Completed closes the connection
        let (sse_st, sse_body) = raw_http(
            addr,
            "GET",
            &format!("/api/songs/{session_id}/events"),
            None,
        )
        .await?;
        assert_eq!(sse_st, 200);
        let sse_text = String::from_utf8(sse_body)?;
        assert!(
            sse_text.contains("\"type\":\"planReady\""),
            "sse={sse_text}"
        );
        assert!(
            sse_text.contains("\"type\":\"completed\""),
            "sse={sse_text}"
        );

        // WAV MUST be immediately fetchable with 200 OK (zero race) right after SSE Completed!
        let (wav_st, wav_bytes) = raw_http(
            addr,
            "GET",
            &format!("/api/songs/{session_id}/audio.wav"),
            None,
        )
        .await?;
        assert_eq!(wav_st, 200);
        assert_eq!(wav_bytes.get(..4), Some(b"RIFF".as_slice()));
        assert_eq!(wav_bytes.get(8..12), Some(b"WAVE".as_slice()));

        actor.stop().await;
        Ok(())
    }

    #[tokio::test]
    async fn test_should_reject_path_traversal_session_id() -> anyhow::Result<()> {
        let (addr, actor) = spawn_test_server(SyntheticMusicBackend::default()).await?;
        let (st, _) = raw_http(addr, "GET", "/api/songs/..%2Fetc", None).await?;
        assert_eq!(st, 400);
        actor.stop().await;
        Ok(())
    }
}
