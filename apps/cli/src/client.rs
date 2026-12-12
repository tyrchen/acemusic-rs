//! HTTP client for communicating with a local or remote `acemusic` server / daemon.

use std::time::Duration;

use ace_music_rs_core::{ExecutionMode, PresetItem, SavedSongMeta};
use ace_music_rs_server::{
    ComposeResponse, HealthResponse, SERVICE_IDENTIFIER, SHUTDOWN_TOKEN_HEADER,
};
use anyhow::{Context as _, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use url::Url;

/// Fast probe timeout used when auto-discovering a running local `acemusic` daemon.
pub const DISCOVERY_TIMEOUT: Duration = Duration::from_millis(250);
/// Default composition wait timeout (15 minutes — covers 600-second full songs).
const COMPOSE_HTTP_TIMEOUT: Duration = Duration::from_mins(15);
/// Standard control/metadata HTTP timeout.
const CONTROL_HTTP_TIMEOUT: Duration = Duration::from_secs(15);

/// Request body sent to `POST /v1/compose`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientComposeRequest {
    /// Natural-language musical caption.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    /// Built-in preset ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Optional lyrics (`"[Instrumental]"` for instrumental).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lyrics: Option<String>,
    /// Target duration in seconds (`1..=600`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<u16>,
    /// Tempo in BPM (`20..=300`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bpm: Option<u16>,
    /// Enable intermediate ABC score stage.
    pub use_abc: bool,
    /// Optional deterministic RNG seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Execution scheduling mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<ExecutionMode>,
    /// Optional title to save automatically in the server's song library.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub save_title: Option<String>,
    /// Output format (`"json"` or `"wav"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ApiErrorPayload {
    error: String,
}

/// Typed HTTP client for an `acemusic` server or daemon instance.
#[derive(Debug, Clone)]
pub struct AceMusicClient {
    base_url: Url,
    http: Client,
}

impl AceMusicClient {
    /// Constructs a client targeting `base_url` (only `http` and `https` schemes allowed).
    ///
    /// # Errors
    /// Returns an error if `base_url` is malformed or uses a disallowed scheme.
    pub fn new(base_url: &str) -> Result<Self> {
        let mut parsed =
            Url::parse(base_url).with_context(|| format!("invalid server URL '{base_url}'"))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            bail!(
                "unsupported server URL scheme '{}' (expected http or https)",
                parsed.scheme()
            );
        }
        // Ensure trailing slash so `Url::join` resolves paths relative to root cleanly.
        if !parsed.path().ends_with('/') {
            let with_slash = format!("{}/", parsed.path());
            parsed.set_path(&with_slash);
        }
        let http = Client::builder()
            .user_agent(concat!("acemusic-cli/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("failed to initialize HTTP client")?;
        Ok(Self {
            base_url: parsed,
            http,
        })
    }

    fn endpoint(&self, rel: &str) -> Result<Url> {
        let trimmed = rel.trim_start_matches('/');
        self.base_url
            .join(trimmed)
            .with_context(|| format!("failed building endpoint URL for '{rel}'"))
    }

    /// Probes `GET /health` with a short timeout and verifies `service == "acemusic"`.
    pub async fn health(&self, timeout: Duration) -> Result<HealthResponse> {
        let url = self.endpoint("health")?;
        let resp = self
            .http
            .get(url)
            .timeout(timeout)
            .send()
            .await
            .context("health probe failed")?;
        if !resp.status().is_success() {
            bail!("health check returned HTTP {}", resp.status());
        }
        let payload: HealthResponse = resp
            .json()
            .await
            .context("failed parsing /health JSON payload")?;
        if payload.service != SERVICE_IDENTIFIER {
            bail!(
                "unexpected service '{}' at {} (expected '{}')",
                payload.service,
                self.base_url,
                SERVICE_IDENTIFIER
            );
        }
        Ok(payload)
    }

    /// Requests authenticated graceful shutdown via `POST /internal/shutdown`.
    pub async fn shutdown(&self, token: &str) -> Result<()> {
        let url = self.endpoint("internal/shutdown")?;
        let resp = self
            .http
            .post(url)
            .header(SHUTDOWN_TOKEN_HEADER, token)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .context("shutdown request failed")?;
        if !resp.status().is_success() {
            bail!("shutdown endpoint returned HTTP {}", resp.status());
        }
        Ok(())
    }

    /// Runs a synchronous composition via `POST /v1/compose` returning JSON metadata.
    pub async fn compose_json(&self, req: &ClientComposeRequest) -> Result<ComposeResponse> {
        let url = self.endpoint("v1/compose")?;
        let resp = self
            .http
            .post(url)
            .json(req)
            .timeout(COMPOSE_HTTP_TIMEOUT)
            .send()
            .await
            .context("POST /v1/compose request failed")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = extract_error_message(resp).await;
            bail!("server returned HTTP {status}: {detail}");
        }
        resp.json::<ComposeResponse>()
            .await
            .context("failed parsing ComposeResponse JSON")
    }

    /// Downloads raw mastered 24-bit WAV bytes from a server-relative path (e.g.
    /// `"/api/songs/{id}/audio.wav"`).
    pub async fn download_relative_bytes(&self, rel_path: &str) -> Result<Vec<u8>> {
        let url = self.endpoint(rel_path)?;
        let resp = self
            .http
            .get(url)
            .timeout(Duration::from_secs(120))
            .send()
            .await
            .with_context(|| format!("failed downloading '{rel_path}'"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = extract_error_message(resp).await;
            bail!("download '{rel_path}' returned HTTP {status}: {detail}");
        }
        let bytes = resp.bytes().await.context("failed reading audio body")?;
        Ok(bytes.to_vec())
    }

    /// Lists built-in presets from `GET /api/presets`.
    pub async fn list_presets(&self) -> Result<Vec<PresetItem>> {
        let url = self.endpoint("api/presets")?;
        let resp = self
            .http
            .get(url)
            .timeout(CONTROL_HTTP_TIMEOUT)
            .send()
            .await
            .context("GET /api/presets failed")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = extract_error_message(resp).await;
            bail!("GET /api/presets returned HTTP {status}: {detail}");
        }
        resp.json()
            .await
            .context("failed parsing presets list JSON")
    }

    /// Lists saved songs in the remote server's library via `GET /api/library`.
    pub async fn list_library(&self) -> Result<Vec<SavedSongMeta>> {
        let url = self.endpoint("api/library")?;
        let resp = self
            .http
            .get(url)
            .timeout(CONTROL_HTTP_TIMEOUT)
            .send()
            .await
            .context("GET /api/library failed")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = extract_error_message(resp).await;
            bail!("GET /api/library returned HTTP {status}: {detail}");
        }
        resp.json()
            .await
            .context("failed parsing library list JSON")
    }

    /// Fetches metadata for a saved library song via `GET /api/library/{id}`.
    pub async fn get_library_song(&self, id: &str) -> Result<SavedSongMeta> {
        let url = self.endpoint(&format!("api/library/{id}"))?;
        let resp = self
            .http
            .get(url)
            .timeout(CONTROL_HTTP_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("GET /api/library/{id} failed"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = extract_error_message(resp).await;
            bail!("GET /api/library/{id} returned HTTP {status}: {detail}");
        }
        resp.json()
            .await
            .context("failed parsing saved song metadata JSON")
    }

    /// Deletes a saved library song via `DELETE /api/library/{id}`.
    pub async fn delete_library_song(&self, id: &str) -> Result<()> {
        let url = self.endpoint(&format!("api/library/{id}"))?;
        let resp = self
            .http
            .delete(url)
            .timeout(CONTROL_HTTP_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("DELETE /api/library/{id} failed"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = extract_error_message(resp).await;
            bail!("DELETE /api/library/{id} returned HTTP {status}: {detail}");
        }
        Ok(())
    }
}

async fn extract_error_message(resp: reqwest::Response) -> String {
    let text = resp.text().await.unwrap_or_default();
    if let Ok(parsed) = serde_json::from_str::<ApiErrorPayload>(&text) {
        return parsed.error;
    }
    if text.trim().is_empty() {
        "no error details".to_owned()
    } else {
        text
    }
}
