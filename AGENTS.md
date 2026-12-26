# Backend Agent Guide

## Scope

This file governs the Python backend rooted at `main.py`, including `modules/`,
`tests/`, backend dependencies, and Python sidecar packaging. Frontend code under
`desktop-tauri/src/` follows its own framework conventions.

## Commit Rules
- follow Conventional Commits Rules

## Architecture Rules

- Treat every pipeline stage as a replaceable module with an explicit input and
  return value. A stage may consume only the previous stage's returned contract,
  configuration passed to it, and injected adapters.
- Keep orchestration in `modules/pipeline.py`; keep domain behavior out of it.
  Orchestration selects implementations, passes outputs forward, logs summaries,
  and handles top-level degradation only.
- Define extension points with an abstract base class or Protocol, a stable data
  contract, and a factory/registry. Adding an implementation must not require a
  conditional chain in `run_pipeline`.
- Separate transformation from persistence. Transformers return structured values;
  dedicated writers persist artifacts and audit data.
- Keep dependency direction aligned with pipeline order. Upstream modules must not
  import or invoke downstream modules.
- Prefer returning new values over mutating caller-owned collections. When legacy
  mutable block models are unavoidable, copy blocks at a stage boundary and state
  mutation behavior in the contract.
- Preserve stable identifiers, ordering, and metadata across stage boundaries unless
  a stage contract explicitly owns changing them.
- Keep the Python backend strictly standalone and decoupled from frontend UI state:
  expose complete CLI flags, Python APIs, and typed JSON payloads that operate
  without a frontend, and never store or depend on frontend-only UI presets or
  client preferences in backend configuration.
- Keep Qwen Force Align and the FSMN/MeCab joint detector as separate intermediate
  pipelines, selected by the detect-stage factory. Qwen owns its configuration and
  word-timestamp sentence policy; FSMN owns speech atoms, mora estimates, and joint
  partitioning. Both consume `DetectStageInput` and return `DetectStageResult` to
  the common subtitle processing and export flow. Do not route Qwen through the FSMN
  aligner registry or pass FSMN sentence evidence into Qwen's partitioner.
- Include the selected intermediate pipeline's effective settings and policy
  version in its cache identity when changing its behavior.
- MOSS consumes project VAD slices sequentially and returns native ASR blocks.
  Detect is user-selected for every backend. MOSS may select only its dedicated
  `moss-native` detect stage, which no other backend may select; the factory
  validates the pairing. Without detect, native blocks go straight to the LLM.
  `moss-native` refines only within each native block,
  preserving outer timestamps, VAD lineage, overlapping speakers, and exact text.
  Punctuation owns candidate boundaries; Qwen word alignment supplies internal
  timestamps only when splitting is needed. Do not route MOSS through the Qwen
  sentence pipeline or FSMN/MeCab. Alignment failure
  explicitly retains the native block. Keep raw ASR and detected output separate
  in the project database and include effective MOSS policy in cache identity.

## Code Conventions

- Keep reusable LLM transport/providers in `modules/llm/`, with one capability
  per `capabilities/capXxx/` directory and registration in `llm/factory.py`.
  Capabilities consume typed text rows and an injected text-generation port;
  they must not import pipeline, audio, or subtitle domain modules. Subtitle
  timing and business orchestration belong in `modules/subtitle_processing/`.
  Per-segment filtering, translation/polishing (driven by the caller's explicit
  `translation_prompt`), and multi-engine ASR/script proofreading run through
  unified LLM subtitle processing (`capSegmentOptimize`); do not reintroduce a
  separate rule-based text cleaning layer or implicit TTS emotion-tag prompt
  injection.
- The desktop Rust runtime owns studio arrangement drafts, SQLite persistence,
  edit orchestration, script import/versioning (TXT/MD/DOCX), audio metadata
  read/write (`id3` + `ffprobe`/`ffmpeg`), main audio mixdown/DSP (standard 24 kHz
  and in-pipeline lossless high-quality dual paths), and direct-copy exports.
  Keep Python strictly as a standalone AI/NLP/TTS backend with zero `pydub`,
  `mutagen`, telemetry upload, or hardcoded desktop plugin registry scanning.
  Pass desktop plugin paths explicitly via `--vad-worker-root` (or
  `ASMR_VAD_WORKER_ROOT`) and script files via `--script-path`.
  Keep Python sidecar operations stateless for studio edits. Use
  `--recognize-segment` for ASR, `--subtitle-llm` for subtitle operations,
  `--synthesize-segment` for TTS, `--voice-admin` for TTS voice
  catalog/lifecycle management, and `--capabilities` to discover registered
  engines. Pass inputs and results through the JSON protocols implemented by
  `modules/asr/atomic.py`, `modules/subtitle_processing/atomic.py`,
  `modules/tts/atomic.py`, and `modules/tts/voice_admin.py`.
- The main pipeline emits `[PIPELINE_RESULT]` with `contractVersion: 2` and
  `outputMode` in `{"subtitles-only", "tts-segments"}`. It returns `blocks`,
  `segments`, `referenceProfile` (and `finalVttText` for `subtitles-only`)
  inline without SQLite URIs or desktop `runs` records.
- Do NOT introduce `sqlite3`, `project.sqlite3`, or desktop schema ownership
  into the Python backend. `modules/storage.py` provides pure stdlib atomic
  UTF-8/binary filesystem helpers only, and `modules/task_cache.py` provides
  `FileResultCache` / `NullResultCache` controlled by `--cache-dir` /
  `--no-cache`. Keep temporary ASR slice directories inside
  `tempfile.TemporaryDirectory` so they auto-clean after transcription, and
  write debug/audit documents only when `--artifacts-dir` is explicitly passed.
- Keep leaf FFmpeg/FFprobe discovery and duration probing in stdlib-only
  `modules/ffmpeg.py`.
- Keep domain implementations consolidated in their owning packages:
  `modules/asr/` (with `AsrStage` and `SlicedDocumentASRAdapter`),
  `modules/audio/` (UVR vocal-separation analysis preprocessing only via
  `AnalysisAudio` / `AudioPreprocessor`), `modules/detect/`, `modules/llm/`,
  `modules/subtitle_processing/`, and `modules/tts/` (with `extract_tts_references`,
  `run_tts_artifact_check`, and stateless voice administration routed through
  `modules/tts/voice_admin.py`).

- Keep public contracts typed and explicit. Use dataclasses, TypedDicts, Protocols,
  or abstract base classes where they make boundaries clearer.
- Keep functions focused. Extract reusable policy and transformation logic from
  orchestration and I/O code.
- Prefer dependency injection for network clients, filesystem adapters, clocks, and
  other external dependencies so modules remain independently testable.
- Create service HTTP clients through `modules/network.py`. Keep proxy discovery,
  direct-first routing, and connection fallback in that shared layer; adapters
  only supply request data and an instance-owned policy for route reuse.
- Avoid hidden global state. Pass configuration explicitly and validate it at the
  boundary where it enters the system.
- Preserve backward compatibility for serialized contracts unless a migration is
  provided and tested.
- Use clear domain-specific exceptions internally instead of leaking transport or
  library exceptions across module boundaries.

## Diagnostics and Failure Behavior

- Keep the Python backend stateless regarding database persistence: write all
  logs to stdout/stderr, keep caches strictly in `--cache-dir` (or disabled
  with `--no-cache`), and avoid leaving temporary debug/slice directories in
  caller output directories unless `--artifacts-dir` is passed.

- Save raw inputs before transforming them. Save optimized/transformed artifacts and
  structured audit documents in the same project database when a transformation
  can discard information.
- Log counts, stage names, and artifact paths; never log secrets or credentials.
- Make fallback and degradation behavior explicit rather than silently changing a
  stage's contract.
- Raise typed domain errors inside adapters. Convert them to user-facing pipeline
  errors only at orchestration boundaries.
- Preserve UTF-8 text in structured and text artifacts and use shared I/O helpers.

## Dependencies and Packaging

- Runtime dependencies belong in `pyproject.toml`; regenerate `uv.lock` with
  `uv lock` and verify with `uv sync --frozen`.
- A package containing runtime data needs a corresponding Nuitka inclusion in
  `scripts/build-nuitka.js` or `nuitka-package.config.yml`.
- Development and packaged backends must resolve runtime data and executables in
  the same explicit way. Do not depend on undeclared machine-global resources.
- Keep Python compatible with the version range declared in `pyproject.toml`.

## Tests and Verification

- Put pure module tests in a matching `tests/test_<module>.py` file.
- Put end-to-end packaged sidecar tests in `tests/packaged/test_<feature>.py` inheriting `PackagedSidecarTestCase` (`tests/packaged/harness.py`). These tests are auto-discovered and executed against the NSIS-installed `resources/main.exe` in a clean-room sandbox during release verification.
- Test contracts and stage boundaries in addition to happy-path text examples.
- Network calls, external APIs, subprocesses, and native integrations must be mocked
  in unit tests. Bundled deterministic runtime data may be exercised locally.
- Run targeted tests while iterating, then run the full backend suite before handoff:

  ```powershell
  uv run python -m unittest discover -s tests -p "test_*.py"
  ```

- Also run `python -m py_compile` for new modules and `git diff --check`.

## Adding a New Stage or Implementation

1. Define the stage's input/output contract without referencing the orchestrator.
2. Define an ABC or Protocol for interchangeable implementations.
3. Implement one concrete adapter and register it in a factory.
4. Add an independent artifact writer if diagnostics are needed.
5. Wire exactly one factory call and one returned value into `pipeline.py`.
6. Add unit tests for the implementation and an integration test proving the next
   stage receives only the returned output.
7. Update this guide only when code conventions, architectural boundaries, or
   verification requirements change.
