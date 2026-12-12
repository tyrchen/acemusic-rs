//! Pure-Rust automatic Hugging Face Hub model downloader with HTTP Range resume, retries,
//! `HF_ENDPOINT` / `HF_TOKEN` support, and clean `stderr` progress reporting.
//!
//! Zero Python (`hf` / `huggingface-cli`) is required. On first run, `acemusic serve`,
//! `acemusic daemon start`, and `acemusic compose` automatically fetch only the 15 required
//! `ACE-Music-V1-Flash` files (~10.5 GB instead of the full 23 GB multi-quant repo) into
//! `~/.acemusic/models/ACE-Music-V1-Flash` (or `--models-dir`).

// Progress UI intentionally writes human status lines to stderr (never stdout) and checks
// local filesystem readiness before opening files with `tokio::fs`.
#![allow(clippy::print_stderr, clippy::disallowed_methods)]

use std::{
    io::{IsTerminal as _, Write as _},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use ace_music_rs_core::{DEFAULT_MODEL_REPO, LoopDepth, ModelManifest, WeightPrecision};
use anyhow::{Context as _, Result, bail};
use reqwest::{
    Client, StatusCode,
    header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, RANGE},
};
use tokio::{
    fs::{self, OpenOptions},
    io::AsyncWriteExt as _,
};
use url::Url;

/// Default Hugging Face Hub base URL (overridable via `HF_ENDPOINT`, e.g. a regional mirror).
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

/// Exact minimal file set required from `ACE-Music/ACE-Music-V1-Flash` (~10.5 GB total).
///
/// Omits duplicate vLLM quantized LM folders (`lm-int4/`, `lm-int8/`, `lm-fp8/`, `lm-mxfp8/`)
/// and marketing assets (`assets/`), since native Metal quantizes `lm/model.safetensors` on load.
pub const REQUIRED_MODEL_FILES: &[&str] = &[
    "config.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
    "dit/config.json",
    "dit/tokenizer/tokenizer.json",
    "dit/tokenizer/tokenizer_config.json",
    "dit/tokenizer/vocab.json",
    "dit/tokenizer/merges.txt",
    "dit/weights.safetensors",
    "lm/config.json",
    "lm/tokenizer.json",
    "lm/tokenizer_config.json",
    "lm/loop/config.json",
    "lm/loop/weights.safetensors",
    "lm/model.safetensors",
];

/// Maximum retry attempts per file on transient network drops or chunk timeouts.
const MAX_RETRIES: u32 = 4;
/// TCP/TLS connect timeout per request.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
/// Per-chunk read timeout while streaming large safetensors files.
const CHUNK_TIMEOUT: Duration = Duration::from_secs(60);

/// Checks whether `models_dir` already contains a valid `ACE-Music-V1-Flash` manifest and all
/// required tokenizer/weight files without touching the network.
#[must_use]
pub fn is_model_dir_ready(models_dir: &Path) -> bool {
    if !models_dir.is_dir() {
        return false;
    }
    if ModelManifest::load(models_dir, WeightPrecision::default(), LoopDepth::default()).is_err() {
        return false;
    }
    REQUIRED_MODEL_FILES
        .iter()
        .all(|rel| models_dir.join(rel).is_file())
}

/// Ensures `ACE-Music-V1-Flash` weights exist in `models_dir`, automatically downloading any
/// missing files from Hugging Face Hub on first run with resumable HTTP Range transfers.
///
/// Respects `HF_ENDPOINT` (defaults to `https://huggingface.co`) and `HF_TOKEN` /
/// `HUGGING_FACE_HUB_TOKEN` (optional Bearer auth).
///
/// # Errors
/// Returns an error if the endpoint URL is invalid, network download fails after retries, or
/// the downloaded directory fails [`ModelManifest::load`] validation.
pub async fn ensure_model_ready(models_dir: &Path) -> Result<()> {
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
    let token = std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    ensure_model_ready_with_options(models_dir, &endpoint, DEFAULT_MODEL_REPO, token.as_deref())
        .await
}

/// Ensures required model files exist in `models_dir`, fetching missing files from an explicit
/// `endpoint` and `repo` (also used by offline unit tests against a local mock HTTP server).
///
/// # Errors
/// Returns an error on invalid endpoint scheme, HTTP/I/O failure, or manifest validation failure.
pub async fn ensure_model_ready_with_options(
    models_dir: &Path,
    endpoint: &str,
    repo: &str,
    token: Option<&str>,
) -> Result<()> {
    if is_model_dir_ready(models_dir) {
        return Ok(());
    }

    let base_url = validate_endpoint_url(endpoint)?;
    let missing: Vec<&str> = REQUIRED_MODEL_FILES
        .iter()
        .copied()
        .filter(|rel| !models_dir.join(rel).is_file())
        .collect();

    if missing.is_empty() {
        // Directory has all files; surface any structural manifest error directly.
        ModelManifest::load(models_dir, WeightPrecision::default(), LoopDepth::default())
            .with_context(|| {
                format!(
                    "model directory '{}' has files but failed manifest validation",
                    models_dir.display()
                )
            })?;
        return Ok(());
    }

    fs::create_dir_all(models_dir).await.with_context(|| {
        format!(
            "failed creating model cache directory '{}'",
            models_dir.display()
        )
    })?;

    let client = Client::builder()
        .user_agent(concat!("acemusic/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(CONNECT_TIMEOUT)
        .build()
        .context("failed initializing HTTPS download client")?;

    let total_missing = missing.len();
    eprintln!(
        "Model weights not cached in '{}' — downloading {total_missing} file(s) from {}/{repo} \
         (cached automatically for future runs)...",
        models_dir.display(),
        base_url.as_str().trim_end_matches('/'),
    );

    for (idx, rel_path) in missing.iter().enumerate() {
        let dest = models_dir.join(rel_path);
        let url = build_resolve_url(&base_url, repo, rel_path)?;
        download_file_with_resume(
            &client,
            &url,
            &dest,
            rel_path,
            idx + 1,
            total_missing,
            token,
        )
        .await
        .with_context(|| format!("failed downloading '{rel_path}' from {url}"))?;
    }

    ModelManifest::load(models_dir, WeightPrecision::default(), LoopDepth::default())
        .with_context(|| {
            format!(
                "downloaded model files in '{}' failed manifest verification",
                models_dir.display()
            )
        })?;

    eprintln!(
        "Model cache ready at '{}' (subsequent runs start offline without downloading).",
        models_dir.display()
    );
    Ok(())
}

fn validate_endpoint_url(raw: &str) -> Result<Url> {
    let mut url =
        Url::parse(raw).with_context(|| format!("invalid Hugging Face endpoint URL '{raw}'"))?;
    let is_loopback_http = url.scheme() == "http"
        && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    if url.scheme() != "https" && !is_loopback_http {
        bail!(
            "unsupported HF_ENDPOINT scheme '{}' (only https:// is permitted for remote hosts)",
            url.scheme()
        );
    }
    if !url.path().ends_with('/') {
        let with_slash = format!("{}/", url.path());
        url.set_path(&with_slash);
    }
    Ok(url)
}

fn build_resolve_url(base: &Url, repo: &str, rel_path: &str) -> Result<Url> {
    let rel = format!(
        "{}/resolve/main/{}",
        repo.trim_matches('/'),
        rel_path.trim_start_matches('/')
    );
    base.join(&rel)
        .with_context(|| format!("failed constructing download URL for '{rel_path}'"))
}

fn part_path_for(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

async fn download_file_with_resume(
    client: &Client,
    url: &Url,
    dest: &Path,
    label: &str,
    index: usize,
    total_files: usize,
    token: Option<&str>,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed creating parent directory '{}'", parent.display()))?;
    }
    let part_path = part_path_for(dest);

    let mut attempt = 0u32;
    loop {
        attempt += 1;
        match try_download_once(
            client,
            url,
            &part_path,
            dest,
            label,
            index,
            total_files,
            token,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(err) if attempt < MAX_RETRIES => {
                let backoff_secs = 1u64 << (attempt.saturating_sub(1));
                eprintln!(
                    "\n  [{index}/{total_files}] {label}: transient error ({err:#}); retrying in \
                     {backoff_secs}s (attempt {}/{MAX_RETRIES})...",
                    attempt + 1
                );
                tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
            }
            Err(err) => return Err(err),
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn try_download_once(
    client: &Client,
    url: &Url,
    part_path: &Path,
    dest: &Path,
    label: &str,
    index: usize,
    total_files: usize,
    token: Option<&str>,
) -> Result<()> {
    let mut existing_bytes = fs::metadata(part_path).await.map_or(0, |m| m.len());

    let mut req = client.get(url.clone());
    if let Some(tok) = token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    if existing_bytes > 0 {
        req = req.header(RANGE, format!("bytes={existing_bytes}-"));
    }

    let mut resp = tokio::time::timeout(CHUNK_TIMEOUT, req.send())
        .await
        .context("timed out waiting for HTTP response")?
        .context("HTTP request failed")?;

    // If the partial file is already at/beyond server length (416), reset and restart cleanly.
    if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE && existing_bytes > 0 {
        let _ = fs::remove_file(part_path).await;
        existing_bytes = 0;
        let mut retry_req = client.get(url.clone());
        if let Some(tok) = token {
            retry_req = retry_req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        resp = tokio::time::timeout(CHUNK_TIMEOUT, retry_req.send())
            .await
            .context("timed out waiting for HTTP retry response")?
            .context("HTTP retry request failed")?;
    }

    let status = resp.status();
    if status != StatusCode::OK && status != StatusCode::PARTIAL_CONTENT {
        if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
            bail!(
                "HTTP {status} downloading '{label}' — if accessing a gated/private repo, export \
                 HF_TOKEN=<your-token>"
            );
        }
        bail!("HTTP {status} downloading '{label}'");
    }

    let (mut downloaded, expected_total, append_mode) = if status == StatusCode::PARTIAL_CONTENT {
        let total = parse_content_range_total(resp.headers()).or_else(|| {
            resp.headers()
                .get(CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .and_then(|rem| existing_bytes.checked_add(rem))
        });
        (existing_bytes, total, true)
    } else {
        let total = resp
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok());
        (0u64, total, false)
    };

    let mut file = if append_mode {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(part_path)
            .await
            .with_context(|| format!("failed opening '{}' for resume", part_path.display()))?
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(part_path)
            .await
            .with_context(|| format!("failed creating '{}'", part_path.display()))?
    };

    let is_tty = std::io::stderr().is_terminal();
    let started = Instant::now();
    let session_start_bytes = downloaded;
    let mut last_render = Instant::now();
    let mut last_logged_pct: u64 = 0;

    render_progress(
        index,
        total_files,
        label,
        downloaded,
        expected_total,
        0.0,
        is_tty,
        true,
    );

    while let Some(chunk) = tokio::time::timeout(CHUNK_TIMEOUT, resp.chunk())
        .await
        .context("timed out reading download stream chunk")?
        .context("error reading download stream chunk")?
    {
        file.write_all(&chunk)
            .await
            .with_context(|| format!("failed writing chunk to '{}'", part_path.display()))?;
        downloaded = downloaded.saturating_add(chunk.len() as u64);

        let now = Instant::now();
        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        #[allow(clippy::cast_precision_loss)]
        let speed_bps = (downloaded.saturating_sub(session_start_bytes) as f64) / elapsed;

        if is_tty {
            if now.duration_since(last_render) >= Duration::from_millis(120) {
                render_progress(
                    index,
                    total_files,
                    label,
                    downloaded,
                    expected_total,
                    speed_bps,
                    true,
                    false,
                );
                last_render = now;
            }
        } else if let Some(total) = expected_total
            && total >= 10 * 1024 * 1024
        {
            let pct = downloaded.saturating_mul(100) / total.max(1);
            if pct >= last_logged_pct.saturating_add(10) && pct < 100 {
                last_logged_pct = pct;
                render_progress(
                    index,
                    total_files,
                    label,
                    downloaded,
                    expected_total,
                    speed_bps,
                    false,
                    false,
                );
            }
        }
    }

    file.flush().await?;
    file.sync_all().await?;
    drop(file);

    if let Some(expected) = expected_total
        && downloaded != expected
    {
        bail!(
            "incomplete transfer for '{label}': received {downloaded} of {expected} bytes \
             (partial file preserved for resume)"
        );
    }

    fs::rename(part_path, dest)
        .await
        .with_context(|| format!("failed committing downloaded file '{}'", dest.display()))?;

    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    #[allow(clippy::cast_precision_loss)]
    let speed_bps = (downloaded.saturating_sub(session_start_bytes) as f64) / elapsed;
    render_progress(
        index,
        total_files,
        label,
        downloaded,
        expected_total.or(Some(downloaded)),
        speed_bps,
        is_tty,
        false,
    );
    if is_tty {
        eprintln!();
    }
    Ok(())
}

fn parse_content_range_total(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let val = headers.get(CONTENT_RANGE)?.to_str().ok()?;
    let (_, total_str) = val.split_once('/')?;
    if total_str == "*" {
        return None;
    }
    total_str.trim().parse::<u64>().ok()
}

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn render_progress(
    index: usize,
    total_files: usize,
    label: &str,
    downloaded: u64,
    total: Option<u64>,
    speed_bps: f64,
    is_tty: bool,
    initial: bool,
) {
    // Avoid noisy initial line on non-TTY for tiny config files; final completion line suffices.
    if !is_tty && initial {
        return;
    }
    let dl_str = format_bytes(downloaded);
    let line = if let Some(tot) = total
        && tot > 0
    {
        let pct = ((downloaded as f64) / (tot as f64) * 100.0).min(100.0);
        let tot_str = format_bytes(tot);
        if speed_bps > 1_024.0 {
            let speed_mb = speed_bps / (1024.0 * 1024.0);
            let rem = tot.saturating_sub(downloaded) as f64;
            let eta_secs = (rem / speed_bps).round();
            if downloaded >= tot {
                format!("  [{index}/{total_files}] {label:<32} {dl_str} / {tot_str} (100.0%) done")
            } else {
                format!(
                    "  [{index}/{total_files}] {label:<32} {dl_str} / {tot_str} ({pct:5.1}%) \
                     {speed_mb:5.1} MB/s ETA {eta_secs:.0}s"
                )
            }
        } else {
            format!("  [{index}/{total_files}] {label:<32} {dl_str} / {tot_str} ({pct:5.1}%)")
        }
    } else {
        format!("  [{index}/{total_files}] {label:<32} {dl_str}")
    };

    let mut err = std::io::stderr().lock();
    if is_tty {
        let _ = write!(err, "\r{line}\x1b[K");
        let _ = err.flush();
    } else {
        let _ = writeln!(err, "{line}");
    }
}

#[allow(clippy::cast_precision_loss)]
fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use axum::{
        Router,
        body::Body,
        extract::{Path as AxumPath, State},
        http::{HeaderMap, HeaderValue, StatusCode},
        response::Response,
        routing::get,
    };
    use tempfile::tempdir;
    use tokio::net::TcpListener;

    use super::*;

    struct MockHubState {
        files: HashMap<String, Vec<u8>>,
        hits: AtomicUsize,
    }

    fn mock_repo_files() -> HashMap<String, Vec<u8>> {
        let mut m = HashMap::new();
        m.insert(
            "config.json".to_owned(),
            br#"{"model":"ace-music-v1-flash"}"#.to_vec(),
        );
        m.insert(
            "decoder/config.json".to_owned(),
            br#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#.to_vec(),
        );
        m.insert(
            "decoder/weights.safetensors".to_owned(),
            b"0123456789abcdefghijklmnopqrstuvwxyz".to_vec(),
        );
        m.insert(
            "dit/config.json".to_owned(),
            br#"{"patch_size":1,"sampler":{"num_steps":50,"cfg_scale":1.0,"shift":1.0}}"#.to_vec(),
        );
        m.insert("dit/tokenizer/tokenizer.json".to_owned(), b"{}".to_vec());
        m.insert(
            "dit/tokenizer/tokenizer_config.json".to_owned(),
            b"{}".to_vec(),
        );
        m.insert("dit/tokenizer/vocab.json".to_owned(), b"{}".to_vec());
        m.insert("dit/tokenizer/merges.txt".to_owned(), b"#v\n".to_vec());
        m.insert("dit/weights.safetensors".to_owned(), b"dit-stub".to_vec());
        m.insert("lm/config.json".to_owned(), b"{}".to_vec());
        m.insert("lm/tokenizer.json".to_owned(), b"{}".to_vec());
        m.insert("lm/tokenizer_config.json".to_owned(), b"{}".to_vec());
        m.insert(
            "lm/loop/config.json".to_owned(),
            br#"{"injection":"orthoinj","ortho_eps":1e-6}"#.to_vec(),
        );
        m.insert(
            "lm/loop/weights.safetensors".to_owned(),
            b"loop-stub".to_vec(),
        );
        m.insert("lm/model.safetensors".to_owned(), b"lm-stub".to_vec());
        m
    }

    async fn serve_mock_file(
        State(state): State<Arc<MockHubState>>,
        AxumPath(rel): AxumPath<String>,
        headers: HeaderMap,
    ) -> Response {
        state.hits.fetch_add(1, Ordering::Relaxed);
        let Some(data) = state.files.get(&rel) else {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(Body::empty())
                .unwrap_or_else(|_| Response::new(Body::empty()));
        };

        if let Some(range_val) = headers.get(RANGE).and_then(|v| v.to_str().ok())
            && let Some(start_str) = range_val
                .strip_prefix("bytes=")
                .and_then(|s| s.strip_suffix('-'))
            && let Ok(start) = start_str.parse::<usize>()
        {
            if start < data.len()
                && let Some(slice) = data.get(start..)
            {
                let mut resp = Response::builder()
                    .status(StatusCode::PARTIAL_CONTENT)
                    .body(Body::from(slice.to_vec()))
                    .unwrap_or_else(|_| Response::new(Body::empty()));
                if let Ok(cr) = HeaderValue::from_str(&format!(
                    "bytes {}-{}/{}",
                    start,
                    data.len() - 1,
                    data.len()
                )) {
                    resp.headers_mut().insert(CONTENT_RANGE, cr);
                }
                if let Ok(cl) = HeaderValue::from_str(&slice.len().to_string()) {
                    resp.headers_mut().insert(CONTENT_LENGTH, cl);
                }
                return resp;
            }
            return Response::builder()
                .status(StatusCode::RANGE_NOT_SATISFIABLE)
                .body(Body::empty())
                .unwrap_or_else(|_| Response::new(Body::empty()));
        }

        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .body(Body::from(data.clone()))
            .unwrap_or_else(|_| Response::new(Body::empty()));
        if let Ok(cl) = HeaderValue::from_str(&data.len().to_string()) {
            resp.headers_mut().insert(CONTENT_LENGTH, cl);
        }
        resp
    }

    #[tokio::test]
    async fn test_should_auto_download_resume_partial_and_cache_hit() -> Result<()> {
        let state = Arc::new(MockHubState {
            files: mock_repo_files(),
            hits: AtomicUsize::new(0),
        });
        let app = Router::new()
            .route(
                "/ACE-Music/ACE-Music-V1-Flash/resolve/main/{*rel}",
                get(serve_mock_file),
            )
            .with_state(Arc::clone(&state));

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = tempdir()?;
        // Pre-seed a truncated `.part` file to verify Range resume (`206 Partial Content`).
        let dec_dir = tmp.path().join("decoder");
        fs::create_dir_all(&dec_dir).await?;
        fs::write(dec_dir.join("weights.safetensors.part"), b"0123456789").await?;

        let endpoint = format!("http://{addr}");
        ensure_model_ready_with_options(tmp.path(), &endpoint, DEFAULT_MODEL_REPO, None).await?;

        assert!(is_model_dir_ready(tmp.path()));
        let resumed = fs::read(tmp.path().join("decoder/weights.safetensors")).await?;
        assert_eq!(resumed, b"0123456789abcdefghijklmnopqrstuvwxyz");
        let hits_after_first = state.hits.load(Ordering::Relaxed);
        assert_eq!(hits_after_first, REQUIRED_MODEL_FILES.len());

        // Second call must be a 100% offline cache hit with zero HTTP requests.
        ensure_model_ready_with_options(tmp.path(), &endpoint, DEFAULT_MODEL_REPO, None).await?;
        assert_eq!(state.hits.load(Ordering::Relaxed), hits_after_first);

        server_task.abort();
        Ok(())
    }

    #[test]
    fn test_should_reject_non_https_remote_endpoint() {
        assert!(validate_endpoint_url("https://huggingface.co").is_ok());
        assert!(validate_endpoint_url("https://hf-mirror.com").is_ok());
        assert!(validate_endpoint_url("http://127.0.0.1:9999").is_ok());
        assert!(validate_endpoint_url("http://example.com").is_err());
    }
}
