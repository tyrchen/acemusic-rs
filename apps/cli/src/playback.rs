//! Local audio playback helper for `acemusic compose --play` on macOS (`afplay`).

use std::path::Path;

use anyhow::{Context as _, Result, bail};
use tokio::process::Command;

/// Plays a local WAV file synchronously via macOS `/usr/bin/afplay` using safe argv invocation.
pub async fn play_wav(path: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let status = Command::new("/usr/bin/afplay")
            .arg(path)
            .status()
            .await
            .with_context(|| {
                format!("failed to launch /usr/bin/afplay for '{}'", path.display())
            })?;
        if !status.success() {
            bail!("afplay exited with status {status}");
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        bail!("--play is currently supported on macOS via afplay");
    }
}

/// Opens a local HTTP Studio URL in the user's default browser on macOS (`open`).
pub async fn open_in_browser(url: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let status = Command::new("/usr/bin/open")
            .arg(url)
            .status()
            .await
            .with_context(|| format!("failed to launch /usr/bin/open for '{url}'"))?;
        if !status.success() {
            bail!("open exited with status {status}");
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = url;
        bail!("--open is currently supported on macOS");
    }
}
