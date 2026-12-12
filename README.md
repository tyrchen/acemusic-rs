# ace-music-rs

Pure-Rust, **Zero-MLX** native **Apple Metal 3/4** local inference engine and HTTP/SSE serving daemon for **[ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)** (up to 10-minute 48 kHz stereo songs).

Powered by **[ACE Music](https://acemusic.ai)**.

## Architecture Highlights

- **Zero MLX, Zero Python**: 100% Rust (`edition = "2024"`) + `objc2-metal` + AOT-compiled dual-standard `.metallib` (`-std=metal3.1` & `-std=metal4.0` with Metal 4 NAX `mpp::tensor_ops::matmul2d` and strict `-fno-fast-math`), embedded directly into the binary (~78 KiB).
- **Looped Qwen3.5-2B Language Model (`crates/lm`)**: 24 physical layers (`18 GDN + 6 Full Attention`) expanded to `16 + 8 * depth` logical visits with orthogonal boundary injection (`orthoinj`), strict-FP32 GDN recurrent state (`[16, 128, 128]`), 32,770-row music-stage LM head slicing, exact FP32 frequency-powered window repetition penalty, 3-stage FSM (`plan` / `abc` / `music`), and lossless `DSpark` speculative verification.
- **2B Flow-Matching DiT & BF16 Text Encoders (`crates/dit`)**: Bidirectional Qwen3.5 tower with odd-layer reverse GDN scan, mandatory Layers 18–23 Audio Refiner, deterministic Threefry2x32-20 noise, 15-step (16-NFE) variable-step AB3 ODE solver, 240-locked + 16-redo continuation, and causal BF16 `prompt_encoder`/`lyrics_encoder` with 8-entry LRU cache.
- **EAR-VAE2 2D Spectrogram Decoder & Mastering (`crates/decoder`)**: 1D FP32 bottleneck + 7-stage 2D `Conv2d`/`ConvTranspose2d` with per-frequency `SnakeBeta`, 128/32 chunked decoding, strict-FP32 4096-point centered iSTFT (`hop = 480`), BS.1770 `-16 LUFS` loudness normalization, 4× oversampled 271-tap soft clip, and 24-bit 48 kHz stereo WAV output.
- **Actor Pipeline & Loopback HTTP/SSE Server (`crates/pipeline`, `apps/server`, `apps/cli`)**: Exact 256-frame first-window TTFA streaming, linear PCM overlap crossfade, `< 500 ms` `AtomicBool` cancellation, `127.0.0.1` loopback-only Axum server with 256 KiB body limit, SSE replay streaming, and unified `acemusic-cli`.

## Design Documents (Clade)

- Research study: `clade:RES-186`
- RFC: `clade:RFC-104`
- System Design: `clade:DES-438`
- Phased Implementation Plan: `clade:PLAN-103`

## Quick Start

### 1. Probe Apple Metal 3/4 GPU

```bash
cargo run --release -p acemusic-cli -- hardware
```

### 2. Inspect Local Weights

```bash
huggingface-cli download ACE-Music/ACE-Music-V1-Flash --local-dir ./models/ACE-Music-V1-Flash
cargo run --release -p acemusic-cli -- info --models-dir ./models/ACE-Music-V1-Flash
```

### 3. Generate Audio Locally (CLI)

```bash
# Real weights on native Metal:
cargo run --release -p acemusic-cli -- generate \
  --models-dir ./models/ACE-Music-V1-Flash \
  --caption "Warm analog synthpop with crisp drums and bright arpeggios" \
  --duration 60 \
  --output song.wav

# Weight-free deterministic dry-run (verifies timeline crossfade + -16 LUFS 24-bit WAV):
cargo run --release -p acemusic-cli -- generate \
  --synthetic \
  --caption "Dry run smoke test" \
  --output dry_run.wav
```

### 4. Run Local Loopback HTTP/SSE Server (`127.0.0.1:23765`)

```bash
cargo run --release -p ace-music-rs-server -- --models-dir ./models/ACE-Music-V1-Flash
# Or dry-run mode without weights:
make serve-synthetic
```

HTTP Endpoints:
- `GET /api/identity` — service metadata & ACE Music attribution
- `GET /api/hardware` — native Metal GPU & NAX capabilities
- `POST /api/songs` — submit validated `GenerationRequest` (`202 Accepted`)
- `GET /api/songs/{id}` — session status snapshot
- `GET /api/songs/{id}/events` — SSE stream (`planReady`, `abcReady`, `progress`, `pcmChunk`, `completed`)
- `POST /api/songs/{id}/cancel` — cancel in-flight generation (`< 500 ms`)
- `GET /api/songs/{id}/audio.wav` — download mastered `-16 LUFS` 24-bit 48 kHz stereo WAV

## Common Tasks

```bash
make fmt                  # cargo +nightly fmt --all
make lint                 # fmt check + clippy -D warnings
make test                 # workspace unit, integration, and doc tests
make audit                # cargo audit + cargo deny check
make probe                # probe local Apple Metal GPU capabilities
make serve-synthetic      # start loopback HTTP/SSE server in synthetic dry-run mode
make test-real-checkpoint # run #[ignore] E2E test with ACEMUSIC_MODELS_DIR set
```

## License & Attribution

- Source code in this repository is distributed under the MIT License (see [LICENSE](LICENSE.md)).
- Model weights and upstream reference specifications belong to **[ACE Music](https://acemusic.ai)** (`ACE-Music/ACE-Music-V1-Flash`, subject to the ACE Music v1 Flash Community License).
