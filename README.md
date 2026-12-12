# ace-music-rs

Pure-Rust, **Zero-MLX** native **Apple Metal 3/4** local music engine, **`acemusic`** CLI, background daemon, and offline **ACE Music Studio** WebUI for **[ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)** (up to 10-minute 48 kHz 24-bit stereo songs).

Powered by **[ACE Music](https://acemusic.ai)**.

## Highlights

- **Unified `acemusic` CLI + Warm Background Daemon**: Keep Apple Metal weights warm in unified memory across CLI & agent invocations (`acemusic daemon start`), with automatic local daemon discovery in `acemusic compose` and idle Metal weight unloading (`--idle-timeout 30m`) that auto-reloads on the next request.
- **Offline Local Studio WebUI (`GET /`) & Docs (`GET /docs`)**: Embedded single-file warm-editorial creative studio (bilingual ZH/EN), curated style & Motif video-scoring presets, live 3-stage SSE generation telemetry (`<think>` plan + `<abc>` notation + progress), Web Audio interactive waveform player, one-click Save to `~/.acemusic/library`, Remix, and CLI/Motif command copy.
- **Agent & Motif Ready**: Clean machine-readable `--json` output on `stdout` (all diagnostics strictly on `stderr`), built-in Motif film-score presets (`motif-tech`, `motif-doc`, `motif-cinematic`, `motif-warm-piano`, `orchestral-epic`), and synchronous `POST /v1/compose` returning JSON metadata or raw 24-bit WAV bytes.
- **Zero MLX, Zero Python**: 100% Rust (`edition = "2024"`) + `objc2-metal` + AOT-compiled dual-standard `.metallib` (`-std=metal3.1` & `-std=metal4.0` with Metal 4 NAX `mpp::tensor_ops::matmul2d` and strict `-fno-fast-math`), embedded directly into the binary.
- **Full Native 3-Stage Architecture**:
  - `crates/lm` — Looped Qwen3.5-2B LM (`18 GDN + 6 Full Attention`, `orthoinj`, strict-FP32 GDN state, 32,770-row music-stage head, 3-stage FSM, lossless `DSpark` verification)
  - `crates/dit` — 2B Flow-Matching DiT (bidirectional Qwen3.5 + odd-layer reverse GDN + Layers 18–23 Audio Refiner, Threefry2x32-20, 15-step variable AB3 ODE, 240-locked + 16-redo continuation, BF16 text encoders with 8-entry LRU cache)
  - `crates/decoder` — EAR-VAE2 2D spectrogram decoder + 128/32 chunking + strict-FP32 4096-pt centered iSTFT (`hop = 480`) + BS.1770 `-16 LUFS` loudness mastering + 4× oversampled 271-tap soft clip + 24-bit 48 kHz WAV encoder.

## Design Documents (Clade)

- Research study: `clade:RES-186`
- RFC: `clade:RFC-104`
- System Design: `clade:DES-438`
- Phased Implementation Plan: `clade:PLAN-103`

## Install `acemusic`

```bash
make install
# or: cargo install --path apps/cli --force
```

## Quick Start

### 1. Probe Apple Metal 3/4 GPU & Environment

```bash
acemusic info
acemusic info --json
```

### 2. Start Warm Daemon & Open Local ACE Music Studio (Zero-Config Auto-Download)

On first run, `acemusic serve`, `acemusic daemon start`, and `acemusic compose` automatically download only the 15 required `ACE-Music/ACE-Music-V1-Flash` files (~10.5 GB) into `~/.acemusic/models/ACE-Music-V1-Flash` with pure-Rust HTTP Range resume (zero Python required; respects `HF_ENDPOINT` and `HF_TOKEN`):

```bash
# Start background daemon with 30m idle Metal weight unload and open http://127.0.0.1:23765/
acemusic daemon start --open

# Or run foreground Studio directly:
acemusic serve --open

# Or try Studio immediately without downloading weights (synthetic dry-run):
acemusic daemon start --synthetic --open

acemusic daemon status
acemusic daemon logs -f
acemusic daemon stop
```

### 3. Compose Music from CLI (Auto-Discovers Warm Daemon)

```bash
# Simple prompt
acemusic compose "Warm analog synthpop with crisp drums and bright arpeggios" -d 60 -o song.wav

# Use a built-in preset, save to local library, and play via macOS afplay
acemusic presets
acemusic compose --preset indie-folk -d 90 --save "Evening Acoustic" -o folk.wav --play

# Manage persistent library (~/.acemusic/library)
acemusic library list
acemusic library export <song-id> -o exported.wav
acemusic library delete <song-id>
```

### 4. Agent & Motif Integration

```bash
# Clean JSON on stdout (logs on stderr) — drop-in local background score for Motif episodes:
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

## HTTP Endpoints (`http://127.0.0.1:23765`)

- `GET /` — Offline **ACE Music Studio** WebUI (ZH/EN)
- `GET /docs` — Offline CLI, Daemon, HTTP API & Motif integration reference
- `GET /health` — Live daemon & Metal weight residency telemetry (`service: "acemusic"`)
- `GET /api/identity` & `GET /api/hardware` — Attribution & Apple Metal 3/4 capabilities
- `GET /api/presets` — Built-in music & Motif video-scoring presets
- `POST /v1/compose` — Synchronous agent endpoint (`format: "json"` or `"wav"`)
- `POST /api/songs` / `GET /api/songs/{id}` / `GET /api/songs/{id}/events` (SSE) / `POST /api/songs/{id}/cancel` / `GET /api/songs/{id}/audio.wav`
- `GET /api/library` / `POST /api/songs/{id}/save` / `GET /api/library/{id}` / `GET /api/library/{id}/audio.wav` / `DELETE /api/library/{id}`
- `POST /internal/shutdown` — Authenticated graceful daemon shutdown (`x-acemusic-token`)

## Common Development Tasks

```bash
make fmt                  # cargo +nightly fmt --all
make lint                 # fmt check + strict pedantic clippy -D warnings
make doc                  # RUSTDOCFLAGS="-D warnings" cargo doc
make test                 # workspace unit, integration, and doc tests
make audit                # cargo audit + cargo deny check
make install              # install `acemusic` into ~/.cargo/bin
make probe                # inspect Apple Metal GPU, models, library, and daemon
make studio-synthetic     # launch foreground Studio WebUI in synthetic dry-run mode
make test-real-checkpoint # run #[ignore] E2E test with ACEMUSIC_MODELS_DIR set
```

## License & Attribution

- Source code in this repository is distributed under the MIT License (see [LICENSE](LICENSE.md)).
- Model weights and upstream reference specifications belong to **[ACE Music](https://acemusic.ai)** (`ACE-Music/ACE-Music-V1-Flash`, subject to the ACE Music v1 Flash Community License).
