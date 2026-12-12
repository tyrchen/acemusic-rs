//! Tracing subscriber setup for `ace-music-rs` server and CLI.
//!
//! All diagnostic logs are written to `stderr` so `stdout` remains clean for machine-readable
//! `--json` output (e.g. Motif and agent integrations).

use anyhow::{Error, Result};
use tracing_subscriber::{EnvFilter, fmt};

/// Default filter used when `RUST_LOG` is not set in server/daemon mode.
pub const DEFAULT_FILTER: &str = "info";

/// Installs the global tracing subscriber writing to `stderr`. `RUST_LOG` overrides
/// [`DEFAULT_FILTER`].
///
/// # Errors
///
/// Returns an error if the filter directive is invalid or a global subscriber is already set.
pub fn init() -> Result<()> {
    init_with_default(DEFAULT_FILTER)
}

/// Installs the global tracing subscriber writing to `stderr` with a custom fallback filter when
/// `RUST_LOG` is unset (e.g. `"warn"` for quiet CLI subcommands).
///
/// # Errors
///
/// Returns an error if the filter directive is invalid or a global subscriber is already set.
pub fn init_with_default(default_filter: &str) -> Result<()> {
    let filter =
        EnvFilter::try_from_default_env().or_else(|_| EnvFilter::try_new(default_filter))?;
    fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .try_init()
        .map_err(Error::from_boxed)
}
