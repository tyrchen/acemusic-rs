//! Background daemon lifecycle management, runtime state persistence, and local auto-discovery.
//!
//! Spawns `acemusic serve --daemon-child` as a freshly exec'd detached process (never Unix
//! `fork()`, which is unsafe with Apple Metal / Objective-C runtimes), persists runtime metadata
//! in `~/.acemusic/daemon.json` (`0600`), and exposes `start`, `stop`, `restart`, `status`, and
//! `logs`.

// Daemon management intentionally interacts with local OS process/stdio/state files.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::print_stdout,
    clippy::print_stderr
)]

use std::{
    fmt,
    io::{self, SeekFrom, Write as _},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ace_music_rs_core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, DEFAULT_PORT, ExecutionMode, acemusic_home,
    default_models_dir,
};
use ace_music_rs_server::{HealthResponse, SERVICE_IDENTIFIER, ensure_model_ready};
use anyhow::{Context as _, Result, bail};
use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize};
use tokio::{
    fs::{self, OpenOptions},
    io::{AsyncReadExt as _, AsyncSeekExt as _, AsyncWriteExt as _},
    process::Command,
};

use crate::{
    client::{AceMusicClient, DISCOVERY_TIMEOUT},
    playback::open_in_browser,
};

/// Default loopback bind address (`127.0.0.1:23765`).
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:23765";

/// Default idle weight-unload timeout for `acemusic daemon start`.
pub const DEFAULT_DAEMON_IDLE_TIMEOUT: &str = "30m";

/// Maximum allowed idle timeout (30 days in seconds).
const MAX_IDLE_TIMEOUT_SECS: u64 = 30 * 24 * 60 * 60;

/// Subcommands under `acemusic daemon`.
#[derive(Debug, Subcommand)]
pub enum DaemonAction {
    /// Start the background `acemusic` Metal Studio & API daemon and wait until ready.
    Start(DaemonStartArgs),

    /// Gracefully stop the running background `acemusic` daemon.
    Stop(DaemonStopArgs),

    /// Stop the running daemon (if any) and start a fresh one with the given options.
    Restart(DaemonStartArgs),

    /// Show live daemon status, Metal GPU, model residency, uptime, and request counters.
    Status,

    /// Print or follow (`-f`) the background daemon log file (`~/.acemusic/daemon.log`).
    Logs(DaemonLogsArgs),
}

/// CLI arguments for `acemusic daemon start` and `acemusic daemon restart`.
#[derive(Debug, Args, Clone)]
pub struct DaemonStartArgs {
    /// Loopback bind address for the Studio `WebUI` & HTTP API (e.g. `127.0.0.1:23765`).
    #[arg(
        long,
        short = 'b',
        default_value = DEFAULT_BIND_ADDR,
        env = "ACEMUSIC_BIND"
    )]
    pub bind: SocketAddr,

    /// Scheduling mode (`streamed`, `whole-song`, or `staged`).
    #[arg(long, default_value = "streamed")]
    pub mode: String,

    /// Unload Metal weights after this idle duration to reclaim unified memory (`30m`, `1h`,
    /// `90s`, or `off`). The daemon stays alive and auto-reloads on the next request.
    #[arg(
        long,
        default_value = DEFAULT_DAEMON_IDLE_TIMEOUT,
        env = "ACEMUSIC_IDLE_TIMEOUT"
    )]
    pub idle_timeout: String,

    /// Use the deterministic weight-free synthetic backend for smoke testing.
    #[arg(long, default_value_t = false)]
    pub synthetic: bool,

    /// Maximum seconds to wait for model loading and `/health` readiness before returning.
    #[arg(long, default_value_t = 120)]
    pub wait_secs: u64,

    /// Open the local ACE Music Studio `WebUI` in the default browser once ready.
    #[arg(long, default_value_t = false)]
    pub open: bool,
}

/// CLI arguments for `acemusic daemon stop`.
#[derive(Debug, Args)]
pub struct DaemonStopArgs {
    /// Send `SIGKILL` if graceful shutdown does not exit within the timeout.
    #[arg(long, default_value_t = false)]
    pub force: bool,
}

/// CLI arguments for `acemusic daemon logs`.
#[derive(Debug, Args)]
pub struct DaemonLogsArgs {
    /// Number of trailing log lines to print.
    #[arg(long, short = 'n', default_value_t = 50)]
    pub lines: usize,

    /// Follow appended log output until interrupted (Ctrl-C).
    #[arg(long, short = 'f', default_value_t = false)]
    pub follow: bool,
}

/// Persisted metadata for the active local `acemusic` server (`~/.acemusic/daemon.json`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DaemonState {
    /// Server OS process ID.
    pub pid: u32,
    /// Bound socket address string (e.g. `127.0.0.1:23765`).
    pub bind: String,
    /// Client-reachable base URL (e.g. `http://127.0.0.1:23765`).
    pub url: String,
    /// Configured models directory path.
    pub models_dir: String,
    /// Persistent library directory path.
    pub library_dir: String,
    /// Active backend (`"metal-native"` or `"synthetic-deterministic"`).
    pub backend: String,
    /// `"daemon"` or `"foreground"`.
    pub runtime_mode: String,
    /// Unix timestamp (seconds) when the server started.
    pub started_at_unix: u64,
    /// Idle weight-unload timeout in seconds, if enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_secs: Option<u64>,
    /// Log file path when running as background daemon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_file: Option<String>,
    /// Per-instance 256-bit hex token authorizing `POST /internal/shutdown`.
    pub shutdown_token: String,
}

impl fmt::Debug for DaemonState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaemonState")
            .field("pid", &self.pid)
            .field("bind", &self.bind)
            .field("url", &self.url)
            .field("models_dir", &self.models_dir)
            .field("library_dir", &self.library_dir)
            .field("backend", &self.backend)
            .field("runtime_mode", &self.runtime_mode)
            .field("started_at_unix", &self.started_at_unix)
            .field("idle_timeout_secs", &self.idle_timeout_secs)
            .field("log_file", &self.log_file)
            .field("shutdown_token", &"[REDACTED]")
            .finish()
    }
}

/// Machine-readable status output for `acemusic daemon status --json`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DaemonStatusOutput {
    /// Whether a live local daemon/server is reachable.
    pub running: bool,
    /// Client-reachable base URL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Studio `WebUI` URL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub studio_url: Option<String>,
    /// API docs URL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub docs_url: Option<String>,
    /// Daemon log file path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_file: Option<String>,
    /// Live `/health` payload when reachable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub health: Option<HealthResponse>,
    /// Required attribution name.
    pub attribution: &'static str,
    /// Required attribution URL.
    pub attribution_url: &'static str,
}

/// Path to the active daemon state file (`~/.acemusic/daemon.json`).
#[must_use]
pub fn state_path() -> PathBuf {
    acemusic_home().join("daemon.json")
}

/// Path to the background daemon log file (`~/.acemusic/daemon.log`).
#[must_use]
pub fn log_path() -> PathBuf {
    acemusic_home().join("daemon.log")
}

/// Converts a bound `SocketAddr` into a client-connectable localhost URL.
#[must_use]
pub fn connectable_url(addr: SocketAddr) -> String {
    let connect_ip = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    };
    let connect_addr = SocketAddr::new(connect_ip, addr.port());
    format!("http://{connect_addr}")
}

/// Parses a human-readable idle timeout such as `30m`, `1h30m`, `90s`, or `0`/`off`.
pub fn parse_idle_timeout(raw: &str) -> Result<Option<Duration>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("idle timeout cannot be empty");
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "0" | "0s" | "0m" | "0h" | "off" | "none" | "never" | "disable" | "disabled"
    ) {
        return Ok(None);
    }

    if lower.bytes().all(|b| b.is_ascii_digit()) {
        let secs: u64 = lower
            .parse()
            .with_context(|| format!("invalid idle timeout '{trimmed}'"))?;
        if secs == 0 {
            return Ok(None);
        }
        if secs > MAX_IDLE_TIMEOUT_SECS {
            bail!("idle timeout '{trimmed}' exceeds maximum of 30d");
        }
        return Ok(Some(Duration::from_secs(secs)));
    }

    let mut total_secs: u64 = 0;
    let mut num_start: Option<usize> = None;
    for (idx, &b) in lower.as_bytes().iter().enumerate() {
        if b.is_ascii_digit() {
            if num_start.is_none() {
                num_start = Some(idx);
            }
            continue;
        }
        let Some(start) = num_start.take() else {
            bail!("invalid idle timeout '{trimmed}' (expected e.g. 30m, 1h30m, 90s, or off)");
        };
        let value: u64 = lower
            .get(start..idx)
            .ok_or_else(|| anyhow::anyhow!("invalid idle timeout '{trimmed}'"))?
            .parse()
            .with_context(|| format!("invalid numeric value in idle timeout '{trimmed}'"))?;
        let unit_mult: u64 = match b {
            b's' => 1,
            b'm' => 60,
            b'h' => 3_600,
            b'd' => 86_400,
            _ => {
                bail!(
                    "unsupported unit '{}' in idle timeout '{trimmed}' (use s, m, h, or d)",
                    char::from(b)
                );
            }
        };
        let seg_secs = value
            .checked_mul(unit_mult)
            .ok_or_else(|| anyhow::anyhow!("idle timeout '{trimmed}' overflows"))?;
        total_secs = total_secs
            .checked_add(seg_secs)
            .ok_or_else(|| anyhow::anyhow!("idle timeout '{trimmed}' overflows"))?;
    }

    if num_start.is_some() {
        bail!("missing unit suffix at end of idle timeout '{trimmed}' (use s, m, h, or d)");
    }
    if total_secs == 0 {
        return Ok(None);
    }
    if total_secs > MAX_IDLE_TIMEOUT_SECS {
        bail!("idle timeout '{trimmed}' exceeds maximum of 30d");
    }
    Ok(Some(Duration::from_secs(total_secs)))
}

/// Formats a duration in seconds as a concise human-readable string (e.g. `29m 15s`).
#[must_use]
pub fn format_duration_secs(total_secs: u64) -> String {
    let days = total_secs / 86_400;
    let hours = (total_secs % 86_400) / 3_600;
    let mins = (total_secs % 3_600) / 60;
    let secs = total_secs % 60;

    let mut parts = Vec::new();
    if days > 0 {
        parts.push(format!("{days}d"));
    }
    if hours > 0 {
        parts.push(format!("{hours}h"));
    }
    if mins > 0 {
        parts.push(format!("{mins}m"));
    }
    if secs > 0 || parts.is_empty() {
        parts.push(format!("{secs}s"));
    }
    parts.join(" ")
}

/// Current Unix epoch timestamp in seconds.
#[must_use]
pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Synchronously writes `DaemonState` atomically with `0600` permissions (called from `on_bound`).
pub fn write_state_sync(state: &DaemonState) -> Result<()> {
    let path = state_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create state dir '{}'", parent.display()))?;
    }
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let payload = serde_json::to_vec_pretty(state).context("failed to serialize daemon state")?;

    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp_path)
        .with_context(|| format!("failed creating temp state file '{}'", tmp_path.display()))?;
    file.write_all(&payload)
        .with_context(|| format!("failed writing temp state file '{}'", tmp_path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed syncing temp state file '{}'", tmp_path.display()))?;
    drop(file);

    std::fs::rename(&tmp_path, &path)
        .with_context(|| format!("failed committing daemon state '{}'", path.display()))?;
    Ok(())
}

/// Reads persisted `DaemonState` from `~/.acemusic/daemon.json` if present and valid.
pub async fn read_state() -> Option<DaemonState> {
    let bytes = fs::read(state_path()).await.ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Removes `~/.acemusic/daemon.json` only if it still records `expected_pid`.
pub async fn remove_state_if_pid(expected_pid: u32) {
    let path = state_path();
    if let Some(state) = read_state().await
        && state.pid == expected_pid
    {
        let _ = fs::remove_file(path).await;
    }
}

/// Checks whether OS process `pid` exists using `/bin/kill -0 <pid>` (zero `unsafe`).
pub async fn is_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        Command::new("/bin/kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|s| s.success())
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

async fn send_unix_signal(pid: u32, signal: &str) -> Result<bool> {
    if pid == 0 {
        return Ok(false);
    }
    #[cfg(unix)]
    {
        let status = Command::new("/bin/kill")
            .arg(signal)
            .arg(pid.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .with_context(|| format!("failed to invoke /bin/kill {signal} {pid}"))?;
        Ok(status.success())
    }
    #[cfg(not(unix))]
    {
        let _ = (pid, signal);
        Ok(false)
    }
}

/// Auto-discovers a running local `acemusic` server (either `daemon start` or foreground `serve`).
///
/// Checks `~/.acemusic/daemon.json` first and cleans up stale state files if the PID is dead.
/// Falls back to probing `http://127.0.0.1:23765/health` and verifying `service == "acemusic"`.
pub async fn discover_local_server() -> Option<(String, HealthResponse)> {
    if let Some(state) = read_state().await {
        if let Ok(client) = AceMusicClient::new(&state.url)
            && let Ok(health) = client.health(DISCOVERY_TIMEOUT).await
        {
            return Some((state.url, health));
        }
        if !is_process_alive(state.pid).await {
            remove_state_if_pid(state.pid).await;
        }
    }

    let default_url = format!("http://127.0.0.1:{DEFAULT_PORT}");
    let client = AceMusicClient::new(&default_url).ok()?;
    let health = client.health(DISCOVERY_TIMEOUT).await.ok()?;
    if health.service == SERVICE_IDENTIFIER {
        return Some((default_url, health));
    }
    None
}

/// Dispatches `acemusic daemon <action>`.
pub async fn run_daemon(
    models_dir: Option<PathBuf>,
    library_dir: Option<PathBuf>,
    json: bool,
    action: DaemonAction,
) -> Result<()> {
    match action {
        DaemonAction::Start(args) => start_daemon(models_dir, library_dir, json, args).await,
        DaemonAction::Stop(args) => stop_daemon(args.force, json).await,
        DaemonAction::Restart(args) => {
            if read_state().await.is_some() {
                stop_daemon(false, false).await?;
            }
            start_daemon(models_dir, library_dir, json, args).await
        }
        DaemonAction::Status => show_status(json).await,
        DaemonAction::Logs(args) => show_logs(args).await,
    }
}

fn parse_mode_str(raw: &str) -> Result<ExecutionMode> {
    match raw {
        "streamed" => Ok(ExecutionMode::Streamed),
        "whole-song" => Ok(ExecutionMode::WholeSong),
        "staged" => Ok(ExecutionMode::Staged),
        other => bail!("unsupported mode '{other}' (expected streamed|whole-song|staged)"),
    }
}

#[allow(clippy::too_many_lines)]
async fn start_daemon(
    models_dir: Option<PathBuf>,
    library_dir: Option<PathBuf>,
    json: bool,
    args: DaemonStartArgs,
) -> Result<()> {
    let _mode = parse_mode_str(&args.mode)?;
    let parsed_idle = parse_idle_timeout(&args.idle_timeout)?;

    if let Some(existing) = read_state().await {
        if is_process_alive(existing.pid).await
            && let Ok(client) = AceMusicClient::new(&existing.url)
            && let Ok(health) = client.health(Duration::from_millis(500)).await
        {
            if json {
                let out = DaemonStatusOutput {
                    running: true,
                    url: Some(existing.url.clone()),
                    studio_url: Some(format!("{}/", existing.url)),
                    docs_url: Some(format!("{}/docs", existing.url)),
                    log_file: existing.log_file.clone(),
                    health: Some(health),
                    attribution: ATTRIBUTION_TEXT,
                    attribution_url: ATTRIBUTION_URL,
                };
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }
            println!(
                "acemusic daemon is already running (pid={}, url={}, backend={})",
                existing.pid, existing.url, health.backend
            );
            if args.open {
                open_in_browser(&format!("{}/", existing.url)).await?;
            }
            return Ok(());
        }
        if !is_process_alive(existing.pid).await {
            remove_state_if_pid(existing.pid).await;
        }
    }

    if !args.synthetic {
        let resolved_models_dir = models_dir.clone().unwrap_or_else(default_models_dir);
        ensure_model_ready(&resolved_models_dir).await?;
    }

    let home = acemusic_home();
    fs::create_dir_all(&home)
        .await
        .with_context(|| format!("failed to create acemusic home '{}'", home.display()))?;
    let log_file_path = log_path();

    let mut log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file_path)
        .await
        .with_context(|| format!("failed opening daemon log '{}'", log_file_path.display()))?;
    let banner = format!(
        "\n--- acemusic daemon start (ts={}, bind={}, mode={}, synthetic={}, idle_timeout={}) \
         ---\n",
        now_unix_secs(),
        args.bind,
        args.mode,
        args.synthetic,
        parsed_idle.map_or_else(|| "off".to_owned(), |d| format_duration_secs(d.as_secs()))
    );
    let _ = log_file.write_all(banner.as_bytes()).await;
    let _ = log_file.flush().await;
    let std_log_out = log_file.into_std().await;
    let std_log_err = std_log_out
        .try_clone()
        .context("failed cloning daemon log file handle")?;

    let exe = std::env::current_exe().context("failed locating current acemusic executable")?;
    let mut cmd = Command::new(&exe);
    if let Some(dir) = &models_dir {
        cmd.arg("--models-dir").arg(dir);
    }
    if let Some(dir) = &library_dir {
        cmd.arg("--library-dir").arg(dir);
    }
    cmd.arg("serve")
        .arg("--daemon-child")
        .arg("--bind")
        .arg(args.bind.to_string())
        .arg("--mode")
        .arg(&args.mode);
    if args.synthetic {
        cmd.arg("--synthetic");
    }
    if let Some(dur) = parsed_idle {
        cmd.arg("--idle-timeout").arg(format!("{}s", dur.as_secs()));
    } else {
        cmd.arg("--idle-timeout").arg("off");
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(std_log_out))
        .stderr(Stdio::from(std_log_err));

    #[cfg(unix)]
    {
        // Put child in its own process group so terminal Ctrl-C / job control does not kill it.
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed spawning background daemon from '{}'", exe.display()))?;
    let child_pid = child.id().unwrap_or(0);

    if !json {
        eprintln!("Starting acemusic daemon (pid={child_pid})...");
    }

    let deadline = Instant::now() + Duration::from_secs(args.wait_secs.max(5));
    let fixed_url = (args.bind.port() != 0).then(|| connectable_url(args.bind));

    loop {
        if let Some(status) = child
            .try_wait()
            .context("failed polling daemon child status")?
        {
            let tail = read_tail_lines(&log_file_path, 25)
                .await
                .unwrap_or_default();
            bail!(
                "acemusic daemon exited prematurely ({status}). Recent log ({}):\n{tail}",
                log_file_path.display()
            );
        }

        let probe_url = if let Some(ref url) = fixed_url {
            Some(url.clone())
        } else {
            read_state()
                .await
                .filter(|s| s.pid == child_pid)
                .map(|s| s.url)
        };

        if let Some(url) = probe_url
            && let Ok(client) = AceMusicClient::new(&url)
            && let Ok(health) = client.health(Duration::from_millis(300)).await
        {
            if args.open {
                let _ = open_in_browser(&format!("{url}/")).await;
            }
            if json {
                let out = DaemonStatusOutput {
                    running: true,
                    url: Some(url.clone()),
                    studio_url: Some(format!("{url}/")),
                    docs_url: Some(format!("{url}/docs")),
                    log_file: Some(log_file_path.display().to_string()),
                    health: Some(health),
                    attribution: ATTRIBUTION_TEXT,
                    attribution_url: ATTRIBUTION_URL,
                };
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }

            let idle_desc = health.idle_timeout_secs.map_or_else(
                || "disabled (keep weights resident)".to_owned(),
                |s| {
                    format!(
                        "{} (unloads Metal weights when idle; auto-reloads on next request)",
                        format_duration_secs(s)
                    )
                },
            );
            println!("acemusic daemon ready");
            println!("  PID          : {}", health.pid);
            println!("  URL          : {url}");
            println!("  Studio WebUI : {url}/");
            println!("  API Docs     : {url}/docs");
            println!("  GPU          : {}", health.gpu);
            println!("  Backend      : {}", health.backend);
            println!("  Library      : {}", health.library_dir);
            println!("  Idle timeout : {idle_desc}");
            println!("  Log file     : {}", log_file_path.display());
            println!("  Attribution  : {ATTRIBUTION_TEXT} ({ATTRIBUTION_URL})");
            return Ok(());
        }

        if Instant::now() >= deadline {
            let tail = read_tail_lines(&log_file_path, 25)
                .await
                .unwrap_or_default();
            bail!(
                "timed out after {}s waiting for acemusic daemon (pid={child_pid}). Check logs \
                 ({}):\n{tail}",
                args.wait_secs,
                log_file_path.display()
            );
        }

        tokio::time::sleep(Duration::from_millis(120)).await;
    }
}

async fn stop_daemon(force: bool, json: bool) -> Result<()> {
    let Some(state) = read_state().await else {
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "stopped": false,
                    "wasRunning": false
                }))?
            );
        } else {
            println!("acemusic daemon is not running.");
        }
        return Ok(());
    };

    if !is_process_alive(state.pid).await {
        remove_state_if_pid(state.pid).await;
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "stopped": true,
                    "wasRunning": false,
                    "cleanedStalePid": state.pid
                }))?
            );
        } else {
            println!(
                "acemusic daemon (pid={}) was not running; cleaned up stale state file.",
                state.pid
            );
        }
        return Ok(());
    }

    // 1. Prefer authenticated graceful HTTP shutdown.
    if let Ok(client) = AceMusicClient::new(&state.url) {
        let _ = client.shutdown(&state.shutdown_token).await;
    }

    if wait_for_exit(state.pid, Duration::from_secs(5)).await {
        remove_state_if_pid(state.pid).await;
        emit_stop_result(state.pid, "graceful", json)?;
        return Ok(());
    }

    // 2. Fallback to targeted SIGTERM on the recorded PID only.
    let _ = send_unix_signal(state.pid, "-TERM").await;
    if wait_for_exit(state.pid, Duration::from_secs(5)).await {
        remove_state_if_pid(state.pid).await;
        emit_stop_result(state.pid, "sigterm", json)?;
        return Ok(());
    }

    // 3. Optional SIGKILL if `--force` was explicitly requested.
    if force {
        let _ = send_unix_signal(state.pid, "-KILL").await;
        let _ = wait_for_exit(state.pid, Duration::from_secs(3)).await;
        remove_state_if_pid(state.pid).await;
        emit_stop_result(state.pid, "sigkill", json)?;
        return Ok(());
    }

    bail!(
        "acemusic daemon (pid={}) did not exit within 10s; re-run with `acemusic daemon stop \
         --force`",
        state.pid
    );
}

fn emit_stop_result(pid: u32, method: &str, json: bool) -> Result<()> {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "stopped": true,
                "wasRunning": true,
                "pid": pid,
                "method": method
            }))?
        );
    } else {
        println!("Stopped acemusic daemon (pid={pid}, method={method}).");
    }
    Ok(())
}

async fn wait_for_exit(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !is_process_alive(pid).await {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    !is_process_alive(pid).await
}

async fn show_status(json: bool) -> Result<()> {
    let state = read_state().await;
    let discovered = discover_local_server().await;

    let Some((url, health)) = discovered else {
        if json {
            let out = DaemonStatusOutput {
                running: false,
                url: None,
                studio_url: None,
                docs_url: None,
                log_file: state.and_then(|s| s.log_file),
                health: None,
                attribution: ATTRIBUTION_TEXT,
                attribution_url: ATTRIBUTION_URL,
            };
            println!("{}", serde_json::to_string_pretty(&out)?);
        } else {
            println!("acemusic daemon is not running.");
            println!("Start it with: acemusic daemon start");
        }
        return Ok(());
    };

    let log_file = state.and_then(|s| s.log_file);
    if json {
        let out = DaemonStatusOutput {
            running: true,
            url: Some(url.clone()),
            studio_url: Some(format!("{url}/")),
            docs_url: Some(format!("{url}/docs")),
            log_file,
            health: Some(health),
            attribution: ATTRIBUTION_TEXT,
            attribution_url: ATTRIBUTION_URL,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    let weights_status = if health.model_loaded {
        "resident in Apple unified memory"
    } else {
        "unloaded (idle; auto-reloads on next request)"
    };
    println!("acemusic daemon is running");
    println!("  PID          : {}", health.pid);
    println!("  Runtime mode : {}", health.runtime_mode);
    println!("  URL          : {url}");
    println!("  Studio WebUI : {url}/");
    println!("  API Docs     : {url}/docs");
    println!("  GPU          : {}", health.gpu);
    println!("  Backend      : {}", health.backend);
    println!("  Weights      : {weights_status}");
    println!(
        "  Uptime       : {}",
        format_duration_secs(health.uptime_secs)
    );
    println!(
        "  Idle         : {}",
        format_duration_secs(health.idle_secs)
    );
    if let Some(timeout) = health.idle_timeout_secs {
        println!("  Idle unload  : {}", format_duration_secs(timeout));
    } else {
        println!("  Idle unload  : disabled");
    }
    println!(
        "  Requests     : {} total ({} in-flight)",
        health.total_requests, health.in_flight
    );
    println!("  Library      : {}", health.library_dir);
    if let Some(lf) = log_file {
        println!("  Log file     : {lf}");
    }
    Ok(())
}

async fn show_logs(args: DaemonLogsArgs) -> Result<()> {
    let path = log_path();
    if !path.exists() {
        println!("No daemon log file yet at '{}'.", path.display());
        return Ok(());
    }
    let tail = read_tail_lines(&path, args.lines).await?;
    print!("{tail}");
    let _ = io::stdout().flush();

    if !args.follow {
        return Ok(());
    }

    let mut file = fs::File::open(&path)
        .await
        .with_context(|| format!("failed opening '{}'", path.display()))?;
    let mut pos = file.seek(SeekFrom::End(0)).await?;
    let mut buf = vec![0u8; 4096];

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            () = tokio::time::sleep(Duration::from_millis(250)) => {
                if let Ok(meta) = fs::metadata(&path).await
                    && meta.len() < pos
                {
                    pos = 0;
                    file = fs::File::open(&path).await?;
                }
                let _ = file.seek(SeekFrom::Start(pos)).await;
                let n = file.read(&mut buf).await.unwrap_or(0);
                if n > 0 {
                    pos = pos.saturating_add(n as u64);
                    if let Some(slice) = buf.get(..n) {
                        let _ = io::stdout().write_all(slice);
                        let _ = io::stdout().flush();
                    }
                }
            }
        }
    }
    Ok(())
}

async fn read_tail_lines(path: &Path, lines: usize) -> Result<String> {
    let raw = fs::read_to_string(path)
        .await
        .with_context(|| format!("failed reading log file '{}'", path.display()))?;
    let all: Vec<&str> = raw.lines().collect();
    let start = all.len().saturating_sub(lines);
    let mut out = all.get(start..).unwrap_or_default().join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_idle_timeouts() {
        assert_eq!(parse_idle_timeout("off").ok(), Some(None));
        assert_eq!(parse_idle_timeout("0").ok(), Some(None));
        assert_eq!(
            parse_idle_timeout("30m").ok(),
            Some(Some(Duration::from_mins(30)))
        );
        assert_eq!(
            parse_idle_timeout("1h30m").ok(),
            Some(Some(Duration::from_mins(90)))
        );
        assert_eq!(
            parse_idle_timeout("90s").ok(),
            Some(Some(Duration::from_secs(90)))
        );
        assert!(parse_idle_timeout("40d").is_err());
        assert!(parse_idle_timeout("15x").is_err());
    }

    #[test]
    fn test_should_redact_shutdown_token_in_debug() {
        let state = DaemonState {
            pid: 42,
            bind: "127.0.0.1:23765".to_owned(),
            url: "http://127.0.0.1:23765".to_owned(),
            models_dir: "/tmp/models".to_owned(),
            library_dir: "/tmp/lib".to_owned(),
            backend: "metal-native".to_owned(),
            runtime_mode: "daemon".to_owned(),
            started_at_unix: 100,
            idle_timeout_secs: Some(1800),
            log_file: None,
            shutdown_token: "super-secret-hex-token".to_owned(),
        };
        let dbg = format!("{state:?}");
        assert!(!dbg.contains("super-secret-hex-token"));
        assert!(dbg.contains("[REDACTED]"));
    }
}
