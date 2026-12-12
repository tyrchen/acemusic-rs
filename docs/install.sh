#!/bin/sh
# One-line installer for acemusic (Apple Silicon macOS 14.0+, M1–M5)
# Usage:
#   curl -fsSL https://tyrchen.github.io/acemusic-rs/install.sh | sh
# Optional env vars:
#   ACEMUSIC_VERSION=v0.1.0            Install a specific release tag (default: latest)
#   ACEMUSIC_INSTALL_DIR=~/.local/bin  Destination directory (default: ~/.local/bin)

set -eu

REPO="tyrchen/acemusic-rs"
INSTALL_DIR="${ACEMUSIC_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
  echo "error: acemusic requires Apple Silicon macOS (Darwin arm64), detected ${OS} ${ARCH}." >&2
  exit 1
fi

MACOS_VER="$(sw_vers -productVersion 2>/dev/null || echo "14.0")"
MACOS_MAJOR="$(echo "$MACOS_VER" | cut -d. -f1)"
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")"

if [ "${MACOS_MAJOR:-0}" -lt 14 ]; then
  echo "error: acemusic requires macOS 14.0 (Sonoma) or later, detected macOS ${MACOS_VER}." >&2
  exit 1
fi

EXPECTED_TIER="Metal 3.1 (simdgroup_matrix + native BF16)"
case "$CHIP" in
  *"Apple M5"*|*"Apple M6"*|*"Apple M7"*)
    if [ "${MACOS_MAJOR:-0}" -ge 26 ]; then
      EXPECTED_TIER="Metal 4.0 NAX"
    fi
    ;;
esac

if [ -n "${ACEMUSIC_VERSION:-}" ]; then
  TAG="$ACEMUSIC_VERSION"
else
  TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
  if [ -z "$TAG" ]; then
    echo "error: failed to resolve latest release tag from GitHub." >&2
    exit 1
  fi
fi

PKG="acemusic-${TAG}-aarch64-apple-darwin"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TAR_URL="${BASE_URL}/${PKG}.tar.gz"
SHA_URL="${BASE_URL}/${PKG}.tar.gz.sha256"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Detected : ${CHIP}, macOS ${MACOS_VER}"
echo "Metal    : ${EXPECTED_TIER} (embedded in single binary)"
echo "Fetching : acemusic ${TAG} (${PKG}.tar.gz)..."
curl -fL --progress-bar "$TAR_URL" -o "${TMP_DIR}/${PKG}.tar.gz"
curl -fsSL "$SHA_URL" -o "${TMP_DIR}/${PKG}.tar.gz.sha256"

echo "Verifying SHA-256 checksum..."
(cd "$TMP_DIR" && shasum -a 256 -c "${PKG}.tar.gz.sha256")

echo "Installing to ${INSTALL_DIR}..."
mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${PKG}.tar.gz" -C "$TMP_DIR"

cp "${TMP_DIR}/${PKG}/acemusic" "${INSTALL_DIR}/acemusic"
chmod +x "${INSTALL_DIR}/acemusic"
xattr -dr com.apple.quarantine "${INSTALL_DIR}/acemusic" 2>/dev/null || true

if command -v codesign >/dev/null 2>&1; then
  codesign --verify --deep --strict "${INSTALL_DIR}/acemusic" >/dev/null 2>&1 \
    && echo "Verified Apple Developer ID code signature." \
    || echo "note: signature verification skipped or unsigned build."
fi

echo ""
echo "Installed: $("${INSTALL_DIR}/acemusic" --version)"
echo "Location : ${INSTALL_DIR}/acemusic"
echo ""
"${INSTALL_DIR}/acemusic" info || true

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH if not already present:"
    echo "  # zsh / bash:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    echo "  # nushell:"
    echo "  \$env.PATH = (\$env.PATH | prepend \"${INSTALL_DIR}\")"
    ;;
esac

echo ""
echo "Quick start (auto-downloads ACE-Music-V1-Flash on first run):"
echo "  acemusic daemon start --open"
echo "  acemusic compose \"Warm analog synthpop\" -d 60 -o song.wav --play"
echo ""
echo "Powered by ACE Music (https://acemusic.ai)."
