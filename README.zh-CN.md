# acemusic-rs

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> ·
  <a href="https://tyrchen.github.io/acemusic-rs/">项目官网与发行版</a> ·
  <a href="https://github.com/tyrchen/acemusic-rs/releases">macOS 下载</a>
</p>

纯 Rust、**零 MLX、零 Python、原生 Apple Silicon Metal 3/4** 的 **[ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)** 本地音乐推理引擎、统一命令行工具（`acemusic`）、常驻后台守护进程与离线 **ACE Music Studio** 创作台 —— 在本机 Mac 上离线生成 **15 秒至 10 分钟**的 48 kHz / 24-bit / `-16 LUFS` 母带级立体声音乐（支持纯音乐与多语言带歌词人声）。

模型技术源自 **[ACE Music](https://acemusic.ai)**。

`acemusic` 打包为**单个 ~16 MB 已签名 macOS Apple Silicon 可执行文件**，编译期静态内嵌 **Metal 3.1 + Metal 4.0 NAX** 双档 AOT 着色器（仅 `171 KiB`）—— **无需 Python、无需 PyTorch、无需 C++ MLX 运行时，也无外部 `.metallib` 依赖**。首次运行时自动通过纯 Rust HTTP Range 断点续传，仅下载推理必需的 15 个文件（约 10.5 GB，跳过原仓库冗余的 4 份量化副本，节省超过一半空间）。

开箱即用：
- **统一 `acemusic` CLI**：`compose`、`serve`、`daemon`、`presets`、`library`、`info`
- **自动路由后台热守护进程（`acemusic daemon`）**：跨 CLI / Agent 调用常驻 Apple 统一内存，默认空闲 30 分钟自动卸载权重释放内存，下次请求自动热重载
- **离线中英双语 Studio 创作台（`GET /`）与文档页（`GET /docs`）**：内置 12 组风格与 Motif 视频配乐预设、默认折叠的「高级设置」、单调 4 阶段实时进度条与剩余时间估算、Web Audio 交互式波形播放器与持久化本地曲库（`~/.acemusic/library`）
- **面向 Motif 与 Coding Agent 友好**：`--json` 仅向 `stdout` 输出纯净结构化 JSON（日志全部走 `stderr`），内置 Motif 配乐预设，并提供同步接口 `POST /v1/compose`（支持返回 JSON 或直接返回 24-bit 立体声 WAV）

---

## 为什么选择 `acemusic-rs`？

| 维度 | `acemusic-rs`（纯 Rust + 原生 Metal 3/4 NAX） | 官方 Python 栈（PyTorch / MLX） | 云端音乐 API（如 Lyria） |
| --- | --- | --- | --- |
| **运行时依赖** | **零依赖**（仅调用 macOS 系统框架） | Python + PyTorch / MLX + 数 GB 虚拟环境 | 联网 + API Key + 按次计费 |
| **分发体积** | **~16 MB 单二进制**（`.tar.gz` 约 7 MB，内嵌 `171 KiB` `.metallib`） | 数 GB 环境 + 外部 metallib | 云端托管 |
| **首次上手** | **零配置** —— 自动断点续传仅需的 15 个文件（约 10.5 GB） | 手动装依赖并下载全量仓库（约 23 GB） | 账号与配额配置 |
| **支持时长** | **最长 10 分钟**（48 kHz 24-bit `-16 LUFS` 立体声，支持歌词人声与纯音乐） | 最长 10 分钟 | 通常仅 30 秒 – 2 分钟片段 |
| **本地创作台与守护进程** | 离线双语 Studio WebUI + 后台热 Daemon + 持久化曲库 | 命令行脚本 | 独立网页端 |
| **Agent / Motif 集成** | 自动复用热 Daemon + 纯净 `--json` + `POST /v1/compose` | 需自行封装 | 受限流与调用成本约束 |

---

## 系统架构

### 三阶段原生 Apple Metal 推理流水线

1. **阶段 1 — Looped Qwen3.5-2B 音乐语言模型（`crates/lm`）**：
   - 24 个物理层（`18 GDN + 6 Full Attention`）按 `16 + 8 * depth` 展开循环，带正交边界注入（`orthoinj`）、严格 FP32 GDN 递推状态（`[16, 128, 128]`）、音乐阶段 32,770 行词头切片、FP32 窗口重复惩罚与三阶段 FSM（`<think>` 编曲计划 → 可选 `<abc>` 乐谱 → 25 Hz 声学 token）。
2. **阶段 2 — 2B Flow-Matching DiT 与 BF16 文本编码器（`crates/dit`）**：
   - 双向 Qwen3.5 主干（奇数层反向 GDN 扫描）、必选 18–23 层 Audio Refiner、确定性 Threefry2x32-20 噪声、15 步（16-NFE）变步长 AB3 ODE 求解器（支持逐步骤进度回调与窗口中途即时取消）、240 锁定帧 + 16 过渡帧流式拼接，以及带 8 条 LRU 缓存的 BF16 `prompt_encoder`/`lyrics_encoder`。
3. **阶段 3 — EAR-VAE2 2D 频谱解码器与母带处理（`crates/decoder`）**：
   - 1D FP32 瓶颈层（`128 -> 8192`，`float4` 向量化）+ `pre_split`（`1024 -> 2048`）+ 7 级 `half4` 向量化 2D `Conv2d`/`ConvTranspose2d`（逐频点 `SnakeBeta`），128/32 分块流式解码（逐块逐声道逐层进度与中途取消），严格 FP32 4096 点居中 iSTFT（`hop = 480`）、BS.1770 `-16 LUFS` 响度标准化、4× 过采样 271 抽头软削波与 24-bit 48 kHz 立体声 WAV 封装。

### 工作区 Crate 结构

| Crate | 类型 | 职责 |
| --- | --- | --- |
| [`crates/metal-runtime`](crates/metal-runtime) | Library | 双标准 AOT `.metallib`（Metal 3.1 + Metal 4.0 NAX）、统一内存 `ScratchArena`、Residency Set、Safetensors 加载器与 Metal 算子内核 |
| [`crates/core`](crates/core) | Library | 领域类型、YAML `RuntimeConfig`、防路径穿越 `ModelManifest`、12 组内置预设、持久化曲库 `SongLibrary`（`#![forbid(unsafe_code)]`） |
| [`crates/lm`](crates/lm) | Library | Looped Qwen3.5-2B 语言模型、`orthoinj`、FP32 GDN、三阶段 FSM 与窗口重复惩罚（`#![forbid(unsafe_code)]`） |
| [`crates/dit`](crates/dit) | Library | 2B Flow-Matching DiT、18–23 层 Audio Refiner、AB3 ODE 求解器、Threefry2x32 噪声与 BF16 文本编码器（`#![forbid(unsafe_code)]`） |
| [`crates/decoder`](crates/decoder) | Library | EAR-VAE2 2D `SpecDecoder`、FP32 4096 点 iSTFT、BS.1770 `-16 LUFS` 母带处理与 24-bit WAV 编码器（`#![forbid(unsafe_code)]`） |
| [`crates/pipeline`](crates/pipeline) | Library | 流式重叠加窗时间轴、`MusicActor`、`MetalMusicEngine`（支持空闲卸载）与无权重 `SyntheticMusicBackend`（`#![forbid(unsafe_code)]`） |
| [`apps/server`](apps/server) | Library + Binary | 仅环回监听的 Axum HTTP/SSE 服务、内嵌离线 Studio WebUI（`/`）、文档页（`/docs`）与纯 Rust 断点续传下载器（`hub.rs`） |
| [`apps/cli`](apps/cli) | Binary（`acemusic`） | 统一命令行工具（`compose` / `serve` / `daemon` / `presets` / `library` / `info`），自动发现并复用热 Daemon |

---

## 快速开始

> **运行要求**：Apple Silicon Mac（M1 / M2 / M3 / M4 / M5），**macOS 14.0+**，建议 24 GB 及以上统一内存（16 GB 机型可使用 `--mode staged` 分阶段运行）。首次运行会自动从 Hugging Face 下载并缓存 `ACE-Music/ACE-Music-V1-Flash` 所需的 15 个文件（约 10.5 GB）至 `~/.acemusic/models/ACE-Music-V1-Flash`，支持断点续传以及 `HF_ENDPOINT` 镜像站 / `HF_TOKEN`。

### 方式一：一键安装脚本（推荐）

自动下载最新已签名的 macOS Apple Silicon 独立二进制，并自动校验 SHA-256 与 Apple Developer ID 签名：

```bash
curl -fsSL https://tyrchen.github.io/acemusic-rs/install.sh | sh

# 检查本机 Apple Metal 硬件与内嵌 AOT 着色器
acemusic info
```

可选环境变量：`ACEMUSIC_VERSION=v0.1.0`（指定版本）、`ACEMUSIC_INSTALL_DIR=~/.local/bin`（自定义目录）。也可直接前往 [GitHub Releases](https://github.com/tyrchen/acemusic-rs/releases) 或 [官网发行版卡片](https://tyrchen.github.io/acemusic-rs/#releases) 手动下载。

### 方式二：通过 Cargo 源码编译安装

```bash
cargo install --git https://github.com/tyrchen/acemusic-rs acemusic-cli
# 或在本地克隆目录中：
make install
```

### 启动本地创作台（Studio）与常驻后台 Daemon

```bash
# 推荐：启动常驻后台守护进程（首次自动拉取权重，空闲 30 分钟自动卸载释放内存）并自动打开 Studio：
acemusic daemon start --open
acemusic daemon status
acemusic daemon logs -f
acemusic daemon stop

# 或前台直接运行 Studio（http://127.0.0.1:23765/，Ctrl-C 秒退）：
acemusic serve --open

# 不下载权重直接体验 Studio 界面与接口（合成干跑模式）：
acemusic serve --synthetic --open
```

### 命令行创作（纯音乐 & 带歌词人声）

```bash
# 生成 60 秒纯音乐（自动复用本地热 Daemon），存入曲库并播放
acemusic compose "Warm analog synthpop with crisp drums and bright arpeggios" \
  --duration 60 --save "Midnight Synth" -o song.wav --play

# 生成 1 分 30 秒带歌词儿歌 / 人声歌曲
acemusic compose "Cheerful upbeat children's sing-along with acoustic guitar, glockenspiel, and bright female vocal" \
  --lyrics-file lyrics.txt --duration 90 --bpm 114 --save "Little Red Bus" -o bus.wav --play

# 查看内置预设与本地持久化曲库（~/.acemusic/library）
acemusic presets
acemusic library list
acemusic library export <song-id> -o exported.wav
```

### Motif 与外部 Agent 集成

```bash
# 纯净 JSON 输出至 stdout（日志严格走 stderr），可直接作为 Motif 本地配乐引擎：
acemusic compose \
  --preset motif-tech \
  --duration 90 \
  --seed 42 \
  -o build/zh/score.wav \
  --json

# 或直接通过 HTTP 调用常驻热 Daemon（返回原始 24-bit 立体声 WAV）：
curl -sS -X POST http://127.0.0.1:23765/v1/compose \
  -H 'content-type: application/json' \
  -d '{"preset":"motif-doc","duration":75,"format":"wav"}' \
  -o build/zh/score.wav
```

---

## 常用开发命令

```bash
make fmt                  # cargo +nightly fmt --all
make lint                 # 格式校验 + 严格 pedantic clippy -D warnings
make doc                  # RUSTDOCFLAGS="-D warnings" cargo doc
make test                 # 工作区单元、集成与文档测试
make audit                # cargo audit + cargo deny check
make install              # 安装 `acemusic` 至 ~/.cargo/bin
make package-macos        # 构建并签名 dist/acemusic-<tag>-aarch64-apple-darwin.tar.gz
make publish-release      # 打 Tag、推送、创建 GitHub Release 并刷新 docs/releases.json
```

## 许可与署名

- 本仓库源代码基于 MIT 协议开源（见 [LICENSE.md](LICENSE.md)）。
- 模型权重及上游规范归属 **[ACE Music](https://acemusic.ai)**（`ACE-Music/ACE-Music-V1-Flash`，遵循 ACE Music v1 Flash Community License）。
