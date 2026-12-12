//! HTTP and Server-Sent Events (SSE) API routes for `ace-music-rs-server` (`clade:DES-438`).

use std::{convert::Infallible, sync::Arc, time::Duration};

use ace_music_pipeline::{MusicActorHandle, PipelineError, SessionEvent, SessionSnapshot};
use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, ExecutionMode, GenerationRequest, VERSION,
};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use validator::Validate as _;

/// Hard HTTP request body cap (256 KiB, `AGENTS.md § Resource Limits & DoS`).
pub const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;
/// Per-control-request timeout in seconds (`POST /api/songs`, `POST /cancel`).
const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);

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

/// Builds the complete local HTTP/SSE Axum [`Router`] with strict 256 KiB body cap.
pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/identity", get(get_identity))
        .route("/api/hardware", get(get_hardware))
        .route("/api/songs", post(post_song))
        .route("/api/songs/{id}", get(get_song))
        .route("/api/songs/{id}/events", get(get_song_events))
        .route("/api/songs/{id}/cancel", post(post_song_cancel))
        .route("/api/songs/{id}/audio.wav", get(get_song_wav))
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .with_state(state)
}

async fn get_identity(State(state): State<Arc<AppState>>) -> Json<IdentityInfo> {
    Json(IdentityInfo {
        service: "ace-music-rs".to_owned(),
        version: VERSION.to_owned(),
        attribution: ATTRIBUTION_TEXT.to_owned(),
        attribution_url: ATTRIBUTION_URL.to_owned(),
        backend: state.actor.backend_name().to_owned(),
        mode: state.default_mode,
    })
}

async fn get_hardware(State(state): State<Arc<AppState>>) -> Json<HardwareInfo> {
    Json(state.hardware.clone())
}

async fn post_song(
    State(state): State<Arc<AppState>>,
    Json(request): Json<GenerationRequest>,
) -> Result<(StatusCode, Json<SubmitResponse>), ApiError> {
    request
        .validate()
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, format!("validation failed: {e}")))?;

    let session_id = tokio::time::timeout(CONTROL_TIMEOUT, state.actor.submit(request))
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
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<SessionSnapshot>, ApiError> {
    validate_session_id(&id)?;
    let snap = state
        .actor
        .snapshot(&id)
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, format!("session not found: {id}")))?;
    Ok(Json(snap))
}

async fn post_song_cancel(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<CancelResponse>, ApiError> {
    validate_session_id(&id)?;
    tokio::time::timeout(CONTROL_TIMEOUT, state.actor.cancel(&id))
        .await
        .map_err(|_| ApiError::new(StatusCode::GATEWAY_TIMEOUT, "cancel timed out"))??;
    Ok(Json(CancelResponse {
        session_id: id,
        cancelled: true,
    }))
}

async fn get_song_wav(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    validate_session_id(&id)?;
    let wav = state.actor.wav_bytes(&id)?;
    let disposition = format!("attachment; filename=\"{id}.wav\"");
    let disp_val = HeaderValue::from_str(&disposition)
        .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "invalid header"))?;

    let mut resp = Response::new(Body::from((*wav).clone()));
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

fn serialize_sse_event(ev: &SessionEvent) -> Event {
    let payload = serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_owned());
    Event::default().data(payload)
}

async fn get_song_events(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    validate_session_id(&id)?;
    let (replayed, mut rx) = state.actor.subscribe(&id)?;
    let (tx, stream_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        for ev in replayed {
            let terminal = is_terminal(&ev);
            if tx.send(Ok(serialize_sse_event(&ev))).await.is_err() || terminal {
                return;
            }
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
                Err(broadcast::error::RecvError::Lagged(_)) => {}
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

        // Wait briefly for snapshot WAV readiness after SSE Completed
        let mut wav_bytes = Vec::new();
        for _ in 0..40 {
            let (wav_st, body) = raw_http(
                addr,
                "GET",
                &format!("/api/songs/{session_id}/audio.wav"),
                None,
            )
            .await?;
            if wav_st == 200 {
                wav_bytes = body;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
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
