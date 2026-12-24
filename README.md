<h1 align="center">ASMRTranslator Backend</h1>

<p align="center"><strong>日文 ASMR → 字幕 / 中文分段配音 AI 推理后端</strong></p>
<p align="center">可独立运行、无桌面耦合、供任意前端或服务调用的 Python AI/NLP/TTS 引擎</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.11"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/package_manager-uv-DE5FE9?style=flat-square&amp;logo=uv&amp;logoColor=white" alt="uv"></a>
  <a href="https://ffmpeg.org/"><img src="https://img.shields.io/badge/audio-FFmpeg-007808?style=flat-square&amp;logo=ffmpeg&amp;logoColor=white" alt="FFmpeg"></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/platform-Windows_x64-0078D4?style=flat-square" alt="Windows x64"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code_license-Noncommercial-F59E0B?style=flat-square" alt="Code License: PolyForm Noncommercial 1.0.0"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#架构边界">架构边界</a> ·
  <a href="#处理流程">处理流程</a> ·
  <a href="docs/API.md">接口与协议文档</a> ·
  <a href="#开发与打包">开发与打包</a> ·
  <a href="#许可">许可</a>
</p>

---

本仓库是 **ASMRTranslator** 的独立 Python 后端（当前版本 **1.7.0**），专注于 AI/NLP/TTS 能力：

- 可选 **UVR 人声分离预处理**（独立分析轨，不改写原始主音频）
- **VAD 人声检测**（内置原生 `fsmn-vad` 与可插拔 `asmr-vad`）
- **8 种 ASR 引擎**与**多引擎/台本校对**（含 `chickenrice` 文档式转写、`moss-transcribe-diarize`、`common-asr` 插件等）
- **4 条句界检测与时间轴对齐路线**（`joint-vad`、`qwen-force-align`、`moss-native`、`asr-boost`）
- **统一 LLM 字幕处理**（`capSummary` / `capTranslation` / `capPolish` / `capSegmentOptimize` / `capRestructure`）
- **分段 TTS 合成**（`subtitles-only` / `edge-tts` / `mimo-tts` / `fish-audio` / `minimax-tts` / `common-tts`）与音频劣化重生成检查
- **无状态 JSON 原子协议**（`--recognize-segment`、`--subtitle-llm`、`--synthesize-segment`、`--voice-admin`、`--preflight`、`--capabilities`）

> **零桌面耦合**：后端不依赖 `pydub`、`mutagen`、前端配置、插件注册表扫描或远程错误上报。主音频切分、响度匹配、幻听 DSP、监听模式混音、无损高音质双线路渲染、台本导入、ID3 元数据读写与导出全部由调用方（例如桌面端的 Rust 运行时）负责。

## 快速开始

> **运行环境**：Windows x64 · Python 3.11 · uv。仓库随附 Windows 版 FFmpeg / FFprobe 与原生 FSMN-VAD 资源。

```powershell
uv sync --frozen

# 1) 仅生成字幕（subtitles-only）
uv run python main.py "audio.mp3" "subtitles.vtt" --output "./output/demo" --tts-backend subtitles-only

# 2) 生成分段 TTS 音频与 v2 tts-segments 交接契约
uv run python main.py "audio.mp3" "subtitles.vtt" --output "./output/demo" --tts-backend edge-tts

# 3) 查询注册引擎能力清单
uv run python main.py --capabilities
```

字幕支持 **VTT / SRT / LRC**（自动识别编码）；省略字幕时需通过 `--asr-backend`、`--asr-kwargs` 与 `--llm-kwargs` 配置识别和翻译服务。完整参数、stdin/stdout 协议与 Python API 见 [docs/API.md](docs/API.md)。

<details>
<summary>查看全部命令行参数</summary>

```powershell
uv run python main.py --help
```

</details>

## 架构边界

| 职责 | 归属 | 说明 |
| --- | --- | --- |
| VAD / ASR / 多引擎校对 / Detect 对齐 | Python 后端 (`models/`) | 本仓库 |
| LLM 翻译、摘要、润色、重排与分段优化 | Python 后端 (`models/`) | 本仓库 |
| 参考语音截取、TTS 逐段合成与劣化检测 | Python 后端 (`models/`) | 输出 `tts-segments`（`contractVersion: 2`） |
| 音色目录/克隆/设计管理（`--voice-admin`） | Python 后端 (`models/`) | 无状态 JSON 协议 |
| 预检与能力发现（`--preflight` / `--capabilities`） | Python 后端 (`models/`) | 无状态 JSON 协议 |
| 主音频混音、响度匹配、幻听 DSP、监听模式 | 调用方（如 Rust `dubbing_render.rs`） | 支持标准 24kHz 与管线内高音质无损直通双线路 |
| ID3 / 音频元数据读写与封面嵌入 | 调用方（如 Rust `audio_metadata.rs`） | 无 `mutagen` 依赖 |
| 台本解析/版本化（TXT/MD/DOCX） | 调用方（如 Rust `script_import.rs`） | 后端仅接收显式 `--script-path` |
| 插件注册表发现、UI 预设、日志上报 | 调用方 | 后端仅接受显式 `--vad-worker-root` 等参数 |

## 处理流程

```mermaid
flowchart LR
    Audio["原始音频"] --> UVR["UVR 人声分离<br/>可选分析轨"]
    UVR --> VAD["VAD 人声检测<br/>fsmn-vad / asmr-vad"]
    VAD --> ASR["ASR 语音识别<br/>8 种注册引擎 + 可选多引擎校对"]

    subgraph Detect["Detect 句界对齐路线（按需选择）"]
        QAlign["qwen-force-align<br/>词级对齐"]
        FAlign["joint-vad<br/>FSMN + MeCab 联合切分"]
        MAlign["moss-native<br/>句末断句 + 能量低谷"]
        ABoost["asr-boost<br/>ASR 增强边界"]
    end

    ASR --> Detect
    Detect --> LLM["LLM 统一字幕处理<br/>capSegmentOptimize / capRestructure"]
    Subtitle["已有字幕<br/>VTT / SRT / LRC"] --> LLM
    Script["外部台本<br/>--script-path"] --> LLM

    LLM -->|subtitles-only| SubOut["final.vtt<br/>outputMode: subtitles-only"]
    LLM -->|TTS 合成| Ref["参考音频切片<br/>extract_tts_references"]
    Ref --> TTS["TTS 分段合成<br/>+ 可选劣化检测"]
    TTS --> SegOut["debug/_parsed_vtt.json + segments<br/>outputMode: tts-segments (v2)"]
```

## 存储与配置

本后端**完全无 SQLite 依赖**，不创建 `project.sqlite3`，不返回 `sqlite:` 私有 URI，也不扫描桌面端 `~/.asmrts` 或 `%APPDATA%/ASMRTranstor/plugins.json`：

- 阶段断点缓存（UVR / ASR / LLM / TTS / 劣化检测）通过 `--cache-dir <dir>` 启用（基于原子 JSON 文件的 `FileResultCache`）；传 `--no-cache` 或不传时禁用缓存。
- 调试/审计文档（`vad_output/`、`asr_subtitles/`、`detect_output/`、`llm_subtitles/decisions.json` 等）仅在显式传入 `--artifacts-dir <dir>` 时落盘；未传入时使用临时目录并在任务结束后自动删除。
- ASR 切片 WAV（`asr_slices` / `shared_chunks`）始终在临时目录中生成并在转写结束后自动清理。
- 所有配置均通过 CLI 参数、JSON stdin 或环境变量显式传入；运行日志直接输出到 stdout/stderr。

## 开发与打包

- **运行全部测试**：

```powershell
uv run python -m unittest discover -s tests -p "test_*.py"
```

- **构建独立可执行后端**（需要 Node.js）：

```powershell
uv sync --all-groups --frozen
node scripts/build-nuitka.js
```

产物输出至 `build_staging_elec/resources/main.exe`（部署时附带 `ffmpeg_bin/` 下的 FFmpeg 与 FFprobe）。

| 位置 | 用途 |
| --- | --- |
| [`main.py`](main.py) | 命令行入口与无状态协议分发 |
| [`docs/API.md`](docs/API.md) | 独立调用方 API 与 JSON 协议完整文档 |
| [`modules/pipeline.py`](modules/pipeline.py) | 主流程编排（`PipelineConfig` / `TtsStageConfig`） |
| [`modules/asr/`](modules/asr/) | 8 种 ASR 适配器、切片转写与原子协议 |
| [`modules/audio/`](modules/audio/) | 仅含 UVR 分析预处理（主混音已迁移至 Rust） |
| [`modules/detect/`](modules/detect/) | 4 条句界检测与时间轴对齐路线 |
| [`modules/llm/`](modules/llm/) | 多服务商传输层与 5 项独立能力插件 |
| [`modules/subtitle_processing/`](modules/subtitle_processing/) | 字幕业务编排、台本校对与原子协议 |
| [`modules/tts/`](modules/tts/) | TTS 适配器、参考提取、劣化检测与音色管理 |
| [`modules/vad/`](modules/vad/) | 原生 FSMN-VAD 与可插拔 VAD 运行时 |
| [`tests/`](tests/) | 单元测试、架构约束测试与打包端到端测试 |

## 许可

项目原创代码采用 [PolyForm Noncommercial 1.0.0](LICENSE)，仅授权许可规定的非商业用途，禁止未经另行授权的商业使用。修改和再分发须遵守许可条款并保留必要声明。

本项目属于**源码可用（Source Available）**，不属于 OSI 定义的开源软件。第三方代码、模型、字典及 FFmpeg 等资源保留各自许可，详见 [第三方声明](THIRD_PARTY_NOTICES.md)。

[贡献指南](CONTRIBUTING.md) · [安全报告](SECURITY.md)
