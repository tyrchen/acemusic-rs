# acemusic-rs

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="https://tyrchen.github.io/acemusic-rs/">Website &amp; Releases</a> ·
  <a href="https://github.com/tyrchen/acemusic-rs/releases">macOS Releases</a>
</p>

A **Zero-MLX, Zero-Python, native Apple Silicon Metal 3/4** local inference engine, unified CLI (`acemusic`), warm background daemon, and offline **ACE Music Studio** WebUI for **[ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)** — generating full **15 s to 10-minute** 48 kHz 24-bit `-16 LUFS` mastered stereo songs (instrumental or vocals with lyrics) completely locally on Mac.

Powered by **[ACE Music](https://acemusic.ai)**.

`acemusic` ships as a **single ~16 MB signed macOS Apple Silicon binary** with AOT-compiled **Metal 3.1 + Metal 4.0 NAX** shaders statically embedded (`171 KiB`) — **no Python, no PyTorch, no C++ MLX runtime, and no external `.metallib`**. On first run, it automatically downloads and caches only the 15 required checkpoint files (~10.5 GB instead of the 23 GB multi-quant repo) via pure-Rust resumable HTTP Range transfers.

Included out of the box:
- **Unified `acemusic` CLI**: `compose`, `serve`, `daemon`, `presets`, `library`, `info`
- **Auto-routing Warm Daemon (`acemusic daemon`)**: Keeps weights resident in Apple unified memory across CLI/agent calls, with optional idle unloading (`--idle-timeout 30m`) and automatic reload on demand
- **Offline Bilingual Studio WebUI (`GET /`) & API/Motif Docs (`GET /docs`)**: Curated style & Motif film-score presets, collapsible Advanced Settings, monotonic 4-stage live progress with ETA, Web Audio waveform player, and persistent `~/.acemusic/library`
- **Motif & Agent Integration**: Pure JSON on `stdout` (`--json`, diagnostics strictly on `stderr`), built-in Motif video-scoring presets, and synchronous `POST /v1/compose` returning JSON or raw 24-bit stereo WAV

---

## Why `acemusic-rs`?

| Dimension | `acemusic-rs` (Rust + Native Metal 3/4 NAX) | Official Python Stack (PyTorch / MLX) | Cloud Music APIs (e.g. Lyria) |
| --- | --- | --- | --- |
| **Runtime Dependencies** | **None** (macOS system frameworks only) | Python + PyTorch / MLX + multi-GB venv | Internet + API key + per-track billing |
| **Distribution Size** | **~16 MB binary** (~7 MB `.tar.gz`, embedded `171 KiB` `.metallib`) | Multi-GB environment + external metallib | Hosted service |
| **First-Run Setup** | **Zero config** — auto-downloads only the 15 required files (~10.5 GB) with Range resume | Manual `pip` / `hf` setup (~23 GB full repo) | Account & quota setup |
| **Song Length** | **Up to 10 minutes** (48 kHz 24-bit `-16 LUFS` stereo WAV, vocals + lyrics or instrumental) | Up to 10 minutes | Typically 30 s – 2 min clips |
| **Built-in Studio & Daemon** | Offline ZH/EN Studio WebUI + warm daemon + persistent song library | CLI / scripts | Separate web portal |
| **Agent / Motif Ready** | Auto-reuses warm daemon + clean `--json` stdout + `POST /v1/compose` | Custom glue code | Rate limits & cost per cue |

---

## Architecture

### 3-Stage Native Metal Pipeline

1. **Stage 1 — Looped Qwen3.5-2B Language Model (`crates/lm`)**:
   - 24 physical layers (`18 GDN + 6 Full Attention`) expanded to `16 + 8 * depth` logical visits with orthogonal boundary injection (`orthoinj`), strict-FP32 GDN recurrent state (`[16, 128, 128]`), 32,770-row music-stage LM head slicing, exact FP32 window repetition penalty, and 3-stage FSM (`<think>` plan → optional `<abc>` score → 25 Hz acoustic tokens).
2. **Stage 2 — 2B Flow-Matching DiT & BF16 Text Encoders (`crates/dit`)**:
   - Bidirectional Qwen3.5 tower with odd-layer reverse GDN scan, mandatory Layers 18–23 Audio Refiner, deterministic Threefry2x32-20 noise, 15-step (16-NFE) variable-step AB3 ODE solver with per-step progress & mid-window cancellation, 240-locked + 16-redo streaming continuation, and causal BF16 `prompt_encoder`/`lyrics_encoder` with 8-entry LRU cache.
3. **Stage 3 — EAR-VAE2 2D Spectrogram Decoder & Mastering (`crates/decoder`)**:
   - 1D FP32 bottleneck (`128 -> 8192`, `float4`-vectorized) + `pre_split` (`1024 -> 2048`) + shared 7-stage `half4`-vectorized 2D `Conv2d`/`ConvTranspose2d` with per-frequency `SnakeBeta`, 128/32 chunked decoding with per-block progress & cancellation, strict-FP32 4096-point centered iSTFT (`hop = 480`), BS.1770 `-16 LUFS` loudness normalization, 4× oversampled 271-tap soft clip, and 24-bit 48 kHz stereo WAV output.

### Workspace Crates

| Crate | Type | Responsibility |
| --- | --- | --- |
| [`crates/metal-runtime`](crates/metal-runtime) | Library | Dual-standard AOT `.metallib` (Metal 3.1 + Metal 4.0 NAX), unified-memory `ScratchArena`, residency sets, safetensors loader, and compute kernels |
| [`crates/core`](crates/core) | Library | Domain types, YAML `RuntimeConfig`, path-traversal-safe `ModelManifest`, 12 curated presets, persistent `SongLibrary` (`#![forbid(unsafe_code)]`) |
| [`crates/lm`](crates/lm) | Library | Looped Qwen3.5-2B LM, `orthoinj`, strict-FP32 GDN, 3-stage FSM, window repetition penalty (`#![forbid(unsafe_code)]`) |
| [`crates/dit`](crates/dit) | Library | 2B Flow-Matching DiT, Layers 18–23 Audio Refiner, AB3 ODE solver, Threefry2x32 noise, BF16 text encoders (`#![forbid(unsafe_code)]`) |
| [`crates/decoder`](crates/decoder) | Library | EAR-VAE2 2D `SpecDecoder`, FP32 4096-pt iSTFT, BS.1770 `-16 LUFS` mastering, 24-bit WAV encoder (`#![forbid(unsafe_code)]`) |
| [`crates/pipeline`](crates/pipeline) | Library | Streaming timeline with overlap crossfade, `MusicActor`, `MetalMusicEngine` (with idle weight unload), and `SyntheticMusicBackend` (`#![forbid(unsafe_code)]`) |
| [`apps/server`](apps/server) | Library + Binary | Loopback Axum HTTP/SSE server, embedded offline Studio WebUI (`/`), API docs (`/docs`), pure-Rust resumable HF downloader (`hub.rs`) |
| [`apps/cli`](apps/cli) | Binary (`acemusic`) | Unified CLI (`compose`, `serve`, `daemon`, `presets`, `library`, `info`) with warm daemon auto-discovery |

---

## Quick Start

> **Requirements**: Apple Silicon Mac (M1 / M2 / M3 / M4 / M5), **macOS 14.0+**, ~16 GB+ unified memory (24 GB+ recommended for resident mode; `--mode staged` supports 16 GB). On first run, `acemusic` automatically downloads and caches `ACE-Music/ACE-Music-V1-Flash` (~10.5 GB) into `~/.acemusic/models/ACE-Music-V1-Flash` with HTTP Range resume (`HF_ENDPOINT` and `HF_TOKEN` supported).

### Option 1: One-Line Installer (Recommended)

Installs the latest signed Apple Silicon binary (auto-verifies SHA-256 checksum & Apple Developer ID code signature):

```bash
curl -fsSL https://tyrchen.github.io/acemusic-rs/install.sh | sh

# Verify Metal GPU & embedded AOT shaders
acemusic info
```

Optional environment variables: `ACEMUSIC_VERSION=v0.1.0` (pin a tag), `ACEMUSIC_INSTALL_DIR=~/.local/bin`. You can also download release archives directly from [GitHub Releases](https://github.com/tyrchen/acemusic-rs/releases) or browse the [Release Showcase](https://tyrchen.github.io/acemusic-rs/#releases).

### Option 2: Build & Install via Cargo

```bash
cargo install --git https://github.com/tyrchen/acemusic-rs acemusic-cli
# or locally from a clone:
make install
```

### Launch Local Studio & Warm Daemon

```bash
# Recommended: persistent background daemon (auto-downloads weights on first run,
# unloads Metal weights after 30m idle, auto-reloads on demand) + opens Studio WebUI:
acemusic daemon start --open
acemusic daemon status
acemusic daemon logs -f
acemusic daemon stop

# Or run Studio in the foreground (http://127.0.0.1:23765/):
acemusic serve --open

# Try Studio immediately without downloading weights (synthetic dry-run):
acemusic serve --synthetic --open
```

### Compose Music from CLI (Instrumental & Vocals with Lyrics)

```bash
# Instrumental track (auto-reuses running daemon if active)
acemusic compose "Warm analog synthpop with crisp drums and bright arpeggios" \
  --duration 60 --save "Midnight Synth" -o song.wav --play

# Vocal song with multi-line lyrics file (1m 30s)
acemusic compose "Cheerful upbeat children's sing-along with acoustic guitar, glockenspiel, and bright female vocal" \
  --lyrics-file lyrics.txt --duration 90 --bpm 114 --save "Little Red Bus" -o bus.wav --play

# Manage presets & persistent song library (~/.acemusic/library)
acemusic presets
acemusic library list
acemusic library export <song-id> -o exported.wav
```

### Motif & Coding Agent Integration

```bash
# Clean JSON on stdout (logs strictly on stderr) — drop-in local score for Motif:
acemusic compose \
  --preset motif-tech \
  --duration 90 \
  --seed 42 \
  -o build/zh/score.wav \
  --json

# Or call the warm daemon directly over HTTP (returns raw 24-bit stereo WAV):
curl -sS -X POST http://127.0.0.1:23765/v1/compose \
  -H 'content-type: application/json' \
  -d '{"preset":"motif-doc","duration":75,"format":"wav"}' \
  -o build/zh/score.wav
```

---

## Development Tasks

```bash
make fmt                  # cargo +nightly fmt --all
make lint                 # fmt check + strict pedantic clippy -D warnings
make doc                  # RUSTDOCFLAGS="-D warnings" cargo doc
make test                 # workspace unit, integration, and doc tests
make audit                # cargo audit + cargo deny check
make install              # install `acemusic` into ~/.cargo/bin
make package-macos        # build & sign dist/acemusic-<tag>-aarch64-apple-darwin.tar.gz
make publish-release      # tag, push, create GitHub Release & refresh docs/releases.json
```

## License & Attribution

- Source code in this repository is distributed under the MIT License (see [LICENSE.md](LICENSE.md)).
- Model weights and upstream reference specifications belong to **[ACE Music](https://acemusic.ai)** (`ACE-Music/ACE-Music-V1-Flash`, subject to the ACE Music v1 Flash Community License).
