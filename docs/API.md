# ASMRTranslator Backend 独立接口与协议文档

本文档面向直接集成 **ASMRTranslator Python 后端**（`main.py` 或 `modules/` Python API）的开发者，不依赖任何桌面前端或 Tauri 运行时。

- 协议版本：主管线输出 **`contractVersion: 2`**（`--capabilities` / 原子命令为 `contractVersion: 1`）
- 配置键命名：统一使用 **canonical `snake_case`**（不再接受 camelCase 兼容别名）
- 音频边界：本后端只负责 AI/NLP/TTS 推理与分段参考/语音生成，不执行主音频混音、响度匹配、幻听 DSP、监听模式合成或 ID3 标签读写

---

## 1. CLI 主管线

### 1.1 基本调用

```powershell
# 有字幕 → 仅生成最终字幕
uv run python main.py "audio.mp3" "subtitles.vtt" `
  --output "./output/demo" `
  --tts-backend subtitles-only

# 有字幕 → 分段 TTS 合成（v2 tts-segments）
uv run python main.py "audio.mp3" "subtitles.vtt" `
  --output "./output/demo" `
  --tts-backend edge-tts `
  --rate "+0%" `
  --tts-pitch "+0Hz"

# 无字幕 → VAD + ASR + LLM + 分段 TTS
uv run python main.py "audio.mp3" `
  --output "./output/demo" `
  --asr-backend fish-asr `
  --asr-kwargs '{"api_key":"YOUR_KEY","language":"ja"}' `
  --llm-kwargs '{"provider":"openai","base_url":"https://api.openai.com/v1","api_key":"YOUR_KEY","model":"gpt-4o-mini","translate_enabled":true}' `
  --tts-backend common-tts `
  --tts-backend-kwargs-stdin
```

### 1.2 主要参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `audio` | 可选 | 源音频路径（主流程必填） |
| `vtt` | 可选 | 源字幕路径（支持 VTT / SRT / LRC；省略时进入 ASR 模式） |
| `--output`, `-o` | 自动 | 音频与最终输出目录 |
| `--cache-dir` | `None` | 可选：无状态文件缓存目录（`FileResultCache`），未提供时禁用缓存 |
| `--no-cache` | `false` | 即使指定了 `--cache-dir` 也禁用缓存 |
| `--artifacts-dir` | `None` | 可选：调试与审计文件输出目录；未指定时自动清理临时目录 |
| `--tts-backend` | `edge-tts` | `subtitles-only` / `edge-tts` / `mimo-tts` / `fish-audio` / `minimax-tts` / `common-tts` |
| `--tts-backend-kwargs` | `None` | TTS 引擎 JSON 配置字符串 |
| `--tts-backend-kwargs-stdin` | `false` | 从 stdin 读取 TTS JSON 配置（推荐用于包含 manifest 或密钥的插件） |
| `--rate` | `+0%` | TTS 语速参数 |
| `--speaker-rate` | `None` | 按说话人覆盖语速（JSON） |
| `--tts-pitch` | `+0Hz` | TTS 音高参数（如 Edge TTS） |
| `--tts-max-concurrent` | `0` | TTS 最大并发（`0` 为自动） |
| `--no-tts-check` | `false` | 跳过 TTS 音频劣化检测与重生成 |
| `--llm-kwargs` | `None` | LLM JSON 配置（`provider`, `base_url`, `api_key`, `model`, `translate_enabled`, `optimize_enabled` 等） |
| `--translation-prompt` | `None` | 当次任务显式传入的翻译/优化提示词 |
| `--script-path` | `None` | 校对台本文件路径（TXT / Markdown / DOCX） |
| `--asr-backend` | `fish-asr` | 见 [第 4 节 注册引擎](#4-注册引擎与配置) |
| `--asr-kwargs` | `None` | ASR JSON 配置字符串 |
| `--asr-references` | `None` | 附加校对引擎 JSON 数组 `[{backend, kwargs}]`，传 `-` 从 stdin 读取 |
| `--asr-max-concurrent` | `3` | ASR 切片并发数 |
| `--uvr-enabled` / `--uvr-endpoint` | `false` / `http://127.0.0.1:8008` | 启用独立的 UVR 分析预处理轨 |
| `--vad-backend` | `fsmn-vad` | `fsmn-vad` 或 `asmr-vad` |
| `--vad-endpoint` | `http://127.0.0.1:8006` | `asmr-vad` 服务地址 |
| `--vad-threshold` | `0.5` | VAD 阈值 `(0, 1)` |
| `--vad-worker-root` | `None` | 显式传入本地 VAD worker 目录（也支持环境变量 `ASMR_VAD_WORKER_ROOT`） |
| `--no-vad` | `false` | 禁用 VAD |
| `--vad-max-end-silence-time` | `1500` | 句间停顿切分阈值（ms） |
| `--vad-max-single-segment-time` | `25000` | 单段最长时长（ms） |
| `--vad-min-sec` / `target-min` / `target-max` / `max` / `max-merge-gap` / `split-window` / `split-overlap` | `0.3` / `5.0` / `25.0` / `25.0` / `2.0` / `20.0` / `4.0` | VAD 切分与合并参数 |
| `--detect-stage` | `false` | 启用 Detect 句界对齐阶段（别名 `--vad-sentence-realignment-beta`） |
| `--sentence-aligner` | `joint-vad` | `joint-vad` / `qwen-force-align` / `moss-native` / `asr-boost` |
| `--qwen-align-endpoint` | `http://127.0.0.1:8007` | Qwen 强制对齐服务端点 |
| `--moss-recalibrate` | `false` | MOSS 专属重校准开关 |
| `--no-asr-boost` | `false` | 关闭 ASR-Boost 边界增强 |
| `--sentence-detector` | `mecab-japanese` | 日语句界检测器 |

> 已移除的桌面参数：`--export-high-quality`、`--crossfade`、`--retain-original`、`--tts-volume`、`--sync-mode`、`--follow-original-rate`、`--phantom-*`、`--follow-translation-overhang`、`--split-workers`、`--build-workers`、`--num-workers`、`--import-script`、`--script-id`、`--list-asr-providers`、`--list-tts-providers` 以及全部单厂商音色管理 CLI flag。

---

## 2. stdout / stderr 事件协议（v2）

主管线执行期间，stdout 逐行输出普通日志以及以下带前缀的 JSON 帧（UTF-8，单行紧凑 JSON）：

### 2.1 `[PROGRESS]`

```json
[PROGRESS]{"stage":"asr.transcribe","label":"正在识别语音","current":1,"total":4}
```

### 2.2 `[PIPELINE_RESULT]`

主管线成功退出前输出唯一一帧：

```json
[PIPELINE_RESULT]{
  "contractVersion": 2,
  "success": true,
  "outputMode": "tts-segments",
  "files": {},
  "blocks": [
    {
      "index": 0,
      "start_ms": 200,
      "end_ms": 2100,
      "speaker": "遥",
      "text": "前辈，今天一起回家吧？",
      "source_text": "先輩、今日は一緒に帰りましょうか？",
      "skip_tts": false
    }
  ],
  "segments": [
    {
      "index": 0,
      "segmentId": "0",
      "startMs": 200,
      "endMs": 2100,
      "speaker": "遥",
      "text": "前辈，今天一起回家吧？",
      "sourceText": "先輩、今日は一緒に帰りましょうか？",
      "skipTts": false,
      "ttsFile": ".../chunk_0/02_tts/tts_0000.wav",
      "speechFile": ".../chunk_0/01_segments/speech_0000.wav"
    }
  ],
  "referenceProfile": {
    "policy": 1,
    "processed": false
  },
  "vadRealignmentSummary": null
}
```

当 `--tts-backend subtitles-only` 时：
- `outputMode` 为 `"subtitles-only"`
- `files` 含 `"finalVtt"`（本地标准 UTF-8 WebVTT 文件路径）
- `finalVttText` 直接内联返回完整 WebVTT 文本，调用方可自行入库或直接消费
- `blocks` 返回序列化字幕块数组；`segments` 为空数组 `[]`

下游混音器可直接消费 `segments` 中的 `ttsFile`、`startMs`、`endMs`、`text`、`skipTts` 与源音频进行混音与无损/标准双线路渲染。

### 2.3 `[PIPELINE_ERROR]`

主管线失败时输出结构化错误帧：

```json
[PIPELINE_ERROR]{
  "contractVersion": 1,
  "code": "TTS_FAILED",
  "stage": "tts",
  "message": "...",
  "action": "retry",
  "retryable": true
}
```

---

## 3. 无状态 JSON 原子协议与查询命令

以下模式均**不**启动主管线、不依赖桌面端，从 stdin 读取单个 JSON 对象（UTF-8），向 stdout 输出单个 JSON 对象。

| CLI Flag | 实现模块 | 用途 |
| --- | --- | --- |
| `--capabilities` | `main.py` | 无需 stdin；返回已注册的 ASR / TTS / VAD / Detect / LLM 能力清单 |
| `--check-vad-runtime` | `modules/vad/` | 无需 stdin；检查原生 FSMN-VAD DLL/GGUF 是否可用 |
| `--check-japanese-runtime` | `modules/detect/` | 无需 stdin；检查 MeCab / UniDic 运行时是否可用 |
| `--preflight` | `modules/preflight.py` | 输入 `{"service": "llm"\|"asr"\|"tts", "config": {...}}`（canonical `snake_case`），校验连通性与凭据 |
| `--recognize-segment` | `modules/asr/atomic.py` | 单段音频重识别（用于工作室局部重识别） |
| `--subtitle-llm` | `modules/subtitle_processing/atomic.py` | 支持 `action`: `optimize-item` / `summarize` / `restructure` 等字幕原子 LLM 操作 |
| `--synthesize-segment` | `modules/tts/atomic.py` | 单段台词重合成（可选 `referenceContext` 复用父级/原声参考） |
| `--voice-admin` | `modules/tts/voice_admin.py` | 统一音色管理：`{"backend": "...", "action": "list_catalog"\|"list_owned"\|"design"\|"clone"\|"delete", "params": {...}}` |

### 3.1 `--capabilities` 示例响应

```json
{
  "contractVersion": 1,
  "asr": [
    {"id": "fish-asr", "label": "Fish ASR", "kind": "online", "supportsAsrBoost": true, "pluginApiVersion": null},
    {"id": "qwen-audio-3.1-asr-flash", "label": "千问 Qwen-Audio 3.1 ASR Flash", "kind": "online", "supportsAsrBoost": false, "pluginApiVersion": null},
    {"id": "fun-asr", "label": "千问 Fun-ASR", "kind": "online", "supportsAsrBoost": true, "pluginApiVersion": null},
    {"id": "mimo-asr", "label": "小米 MiMo ASR", "kind": "online", "supportsAsrBoost": false, "pluginApiVersion": null},
    {"id": "deepseek-asr", "label": "DeepSeek ASR", "kind": "online", "supportsAsrBoost": false, "pluginApiVersion": null},
    {"id": "common-asr", "label": "自定义 ASR", "kind": "plugin", "supportsAsrBoost": true, "pluginApiVersion": "common-asr/1"},
    {"id": "moss-transcribe-diarize", "label": "MOSS Transcribe Diarize", "kind": "plugin", "supportsAsrBoost": false, "pluginApiVersion": "moss-transcribe-diarize/1"}
  ],
  "tts": [
    {"id": "subtitles-only", "label": "只生成字幕", "kind": "builtin", "supportsVoiceCatalog": false, "pluginApiVersion": null},
    {"id": "edge-tts", "label": "Edge TTS", "kind": "builtin", "supportsVoiceCatalog": true, "pluginApiVersion": null},
    {"id": "mimo-tts", "label": "MiMo TTS", "kind": "online", "supportsVoiceCatalog": true, "pluginApiVersion": null},
    {"id": "fish-audio", "label": "Fish Audio", "kind": "online", "supportsVoiceCatalog": true, "pluginApiVersion": null},
    {"id": "minimax-tts", "label": "MiniMax", "kind": "online", "supportsVoiceCatalog": true, "pluginApiVersion": null},
    {"id": "common-tts", "label": "通用 TTS 插件", "kind": "plugin", "supportsVoiceCatalog": false, "pluginApiVersion": "common-tts/1"}
  ],
  "vad": ["fsmn-vad", "asmr-vad"],
  "detect": ["moss-native", "joint-vad", "qwen-force-align", "asr-boost"],
  "llm": ["polish", "restructure", "segment_optimize", "summary", "translation"]
}
```

> 注：除 `--capabilities` 中列出的 7 个引擎外，`modules/asr/factory.py` 还内置文档式转写后端 `chickenrice`（共 8 个注册 ASR 后端）。

---

## 4. 注册引擎与配置

- **ASR (`modules/asr/factory.py`)**：`fish-asr`、`chickenrice`、`common-asr`、`qwen-audio-3.1-asr-flash`、`fun-asr`、`mimo-asr`、`deepseek-asr`、`moss-transcribe-diarize`。
- **TTS (`modules/tts/factory.py`)**：`subtitles-only`、`edge-tts`、`mimo-tts`、`fish-audio`、`minimax-tts`、`common-tts`。
- **VAD (`modules/vad/factory.py`)**：`fsmn-vad`（默认内置）、`asmr-vad`（需配合 `--vad-worker-root` 或 `--vad-endpoint`）。
- **Detect (`modules/detect/factory.py`)**：`joint-vad`、`qwen-force-align`、`moss-native`（仅 MOSS 使用）、`asr-boost`。
- **LLM Capabilities (`modules/llm/factory.py`)**：`polish`、`restructure`、`segment_optimize`、`summary`、`translation`。

所有 `preflight` / `llm_kwargs` / `asr_kwargs` / `tts_backend_kwargs` 均严格使用 `snake_case` 字段（例如 `llm_provider`、`llm_base_url`、`llm_api_key`、`llm_model`、`vad_worker_root`）。

---

## 5. Python API 调用示例

```python
from modules.detect import DetectConfig
from modules.pipeline import PipelineConfig, TtsStageConfig, run_pipeline_with_config
from modules.pool_manager import PoolConfig
from modules.vad.factory import resolve_vad_config

config = PipelineConfig(
    vad_cfg=resolve_vad_config({"enabled": True, "backend": "fsmn-vad"}),
    detect_config=DetectConfig(aligner="joint-vad"),
    detect_enabled=True,
    tts=TtsStageConfig(
        tts_backend="edge-tts",
        tts_rate="+0%",
        tts_pitch="+0Hz",
        tts_check_artifact=True,
    ),
    pool=PoolConfig(tts_concurrency=0, tts_backend="edge-tts"),
    asr_backend="fish-asr",
    asr_kwargs={"api_key": "YOUR_ASR_KEY", "language": "ja"},
    llm_kwargs={
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key": "YOUR_LLM_KEY",
        "model": "gpt-4o-mini",
        "translate_enabled": True,
    },
    script_path=None,
)

result = run_pipeline_with_config("audio.mp3", "", "./output/demo", config)
print(result["output_mode"], len(result.get("segments", [])))
```

也可直接调用便捷入口 `modules.pipeline.run_pipeline(audio_path, vtt_path, output_dir, ...)`，所有参数均为显式默认值。

---

## 6. 输出目录与缓存布局

本后端**不使用 SQLite**，不产生 `project.sqlite3` 或任何 `sqlite:` 引用：

- **音频输出**（`--output`）：仅在 TTS 模式下产生 `<output_dir>/chunk_0/01_segments/speech_XXXX.wav`（参考语音）与 `<output_dir>/chunk_0/02_tts/tts_XXXX.*`（合成语音）。`subtitles-only` 模式下仅写出 `llm_subtitles/final.vtt`（同时通过 `finalVttText` 内联返回）。
- **ASR 临时切片**：始终在系统临时目录中生成并在转写完成后自动删除，不残留 `asr_slices/`。
- **可选缓存目录**（`--cache-dir`）：按 `<cache_dir>/<namespace>/<sha256>.json` 原子存储阶段断点缓存（UVR、ASR、LLM、TTS 合成与劣化检测）。
- **可选审计目录**（`--artifacts-dir`）：仅显式指定时写入 VAD、ASR、Detect、LLM 请求审计与 `decisions.json`。
