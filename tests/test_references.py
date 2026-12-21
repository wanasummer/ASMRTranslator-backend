import asyncio
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock, patch
import wave

import httpx

from modules.asr.base import ASRAdapter, DocumentASRAdapter
from modules.asr.models import ASRResult, ASRSegment, AudioChunk
from modules.asr.qwen_asr_adapter import FunASRAdapter
from modules.asr.references import (
    ParallelReferenceStage,
    RawReferenceRun,
    ReferenceEngine,
    ReferenceInput,
    ReferenceObservation,
    default_reference_concurrency,
    parse_references,
    promote_fallback_blocks,
)
from modules.detect.contracts import AlignedSentenceBlock
from modules.error import ASRError
from modules.llm import LLMConfig
from modules.llm.capabilities.capSegmentOptimize.chunking import partition_proofreading_chunks
from modules.llm.capabilities.capSegmentOptimize.parsing import parse_proofreading_chunk_decisions
from modules.llm.contracts import Proofreading, ReferenceSpan
from modules.llm.factory import create_capabilities
from modules.llm.runtime import LLMRuntime
from modules.pipeline import run_pipeline
from modules.storage import read_json, read_text
from modules.subtitle_processing import SubtitleStageInput
from modules.subtitle_processing.stage import LLMSubtitleStage
from modules.task_cache import FileResultCache
from modules.vad.contracts import AsrSlice
from modules.vad.models import SpeechRegion
from modules.vtt_parser import VTTBlock


def _write_wav(path: Path, seconds: float = 3.0) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * int(16000 * seconds))


class _FakeSliceRefAdapter(ASRAdapter):
    def __init__(self, text_by_call=None, *, fail=False, non_ja=False, delay=0.0, segments=None):
        self._text_by_call = list(text_by_call or [])
        self._fail = fail
        self._non_ja = non_ja
        self._delay = delay
        self._segments = segments
        self.calls = 0

    @property
    def name(self) -> str:
        return "mimo-asr"

    @property
    def timeout(self) -> float:
        return 10.0

    def is_configured(self) -> bool:
        return True

    async def transcribe(self, audio_path: str, language=None, timestamps=True, client=None) -> ASRResult:
        self.calls += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._fail:
            raise ASRError("simulated reference failure")
        segs = list(self._segments) if self._segments is not None else [ASRSegment("テスト", 0.0, 1.0)]
        text = (
            self._text_by_call.pop(0)
            if self._text_by_call
            else ("".join(s.text for s in segs) or "テスト")
        )
        lang = "zh" if self._non_ja else "ja"
        return ASRResult(text=text, duration=1.0, language_code=lang, segments=segs)


class _FakeDocumentRefAdapter(ASRAdapter, DocumentASRAdapter):
    def __init__(self, blocks: list[VTTBlock]):
        self._blocks = blocks
        self.calls = 0

    @property
    def name(self) -> str:
        return "moss-transcribe-diarize"

    @property
    def timeout(self) -> float:
        return 120.0

    def uses_project_vad(self) -> bool:
        return True

    async def transcribe(self, audio_path: str, language=None, timestamps=True, client=None) -> ASRResult:
        raise AssertionError("Document adapter must not use per-slice transcribe")

    async def transcribe_document(self, audio_path: str, slices=None):
        self.calls += 1
        return type("DocRes", (), {"language": "ja", "blocks": list(self._blocks)})()


class ReferenceTests(unittest.TestCase):
    def test_rejects_duplicate_invalid_or_non_japanese_references(self):
        for items in [
            [{"backend": "fish-asr"}],
            [{"backend": "unknown"}],
            [{"backend": "mimo-asr", "kwargs": {"language": "zh"}}],
            {},
        ]:
            with self.assertRaises(ValueError):
                parse_references(items, "fish-asr")

    def test_proofreading_requires_japanese_translation(self):
        with self.assertRaisesRegex(ValueError, "自动翻译"):
            run_pipeline("audio", "", "unused", script_path="script.txt")
        with self.assertRaisesRegex(ValueError, "无字幕"):
            run_pipeline("audio", "bound.srt", "unused", script_path="script.txt")

    def test_engine_concurrency_table(self):
        self.assertEqual(default_reference_concurrency("moss-transcribe-diarize", 6), 1)
        self.assertEqual(default_reference_concurrency("common-asr", 6), 1)
        self.assertEqual(default_reference_concurrency("fish-asr", 8), 3)
        self.assertEqual(default_reference_concurrency("fun-asr", 3), 6)
        self.assertEqual(default_reference_concurrency("mimo-asr", 3), 6)

    def test_script_and_secondary_use_coarse_parallel_and_chunked_llm_with_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "audio.wav"
            _write_wav(source, 3.0)
            script = Path(tmp) / "台本.md"
            script.write_text("おかえり。\nおやすみ。", encoding="utf-8")
            output = Path(tmp) / "generated" / "assets" / "a"

            primary_blocks = [
                VTTBlock(0, 130, 1200, "おかえり"),
                VTTBlock(1, 1250, 2200, "お休み"),
            ]
            ref_adapter = _FakeSliceRefAdapter(
                segments=[
                    ASRSegment("お帰り", 0.13, 1.20),
                    ASRSegment("おやすみ", 1.25, 2.20),
                ]
            )
            fake_chunk = AudioChunk("slice_0000", 0.0, 3.0, str(source))
            llm_responses = [
                '{"flagged": []}',
                "睡前问候",
                json.dumps({
                    "items": [
                        {"index": 0, "action": "keep", "sentences": ["欢迎回来。"], "scriptLine": 1},
                        {"index": 1, "action": "keep", "sentences": ["晚安。"], "scriptLine": 2},
                    ]
                }, ensure_ascii=False),
            ]
            config = dict(
                tts_backend="subtitles-only",
                asr_kwargs={"api_key": "key"},
                asr_references=[{"backend": "mimo-asr", "kwargs": {"api_key": "other"}}],
                script_path=str(script),
                asr_max_concurrent=1,
                llm_kwargs={
                    "provider": "openai",
                    "api_key": "test",
                    "model": "test",
                    "translation_prompt": "使用口语",
                    "max_retries": 0,
                },
            )
            with patch("modules.vad.stage.run_vad_stage", return_value=[SpeechRegion(0.0, 3.0)]), \
                    patch("modules.asr.segmentation.extraction.extract_ranges", return_value=[fake_chunk]) as extract_mock, \
                    patch("modules.asr.slice_engine.transcribe_slices", return_value=primary_blocks) as primary_mock, \
                    patch("modules.asr.references.create_asr", return_value=ref_adapter), \
                    patch.object(LLMRuntime, "_post_uncached", side_effect=llm_responses) as complete:
                for _ in range(2):
                    result = run_pipeline(
                        str(source),
                        "",
                        str(output),
                        cache_dir=str(output / "cache"),
                        artifacts_dir=str(output),
                        **config,
                    )
                    vtt_text = read_text(result["final_vtt"])
                    self.assertIn("欢迎回来。", vtt_text)
                    self.assertIn("晚安。", vtt_text)

                primary_mock.assert_called_once()
                self.assertEqual(ref_adapter.calls, 1)
                self.assertEqual(extract_mock.call_args.kwargs["sample_rate"], 16000)
                self.assertEqual(extract_mock.call_args.kwargs["channels"], 1)
                # 1 capAsrDetect + 1 summary + 1 chunked proofreading call (cached on 2nd run).
                self.assertEqual(complete.await_count, 3)
                chunk_user = json.loads(complete.await_args_list[2].args[1])
                self.assertEqual(chunk_user["scriptCandidates"], {"1": "おかえり。", "2": "おやすみ。"})
                self.assertEqual(chunk_user["items"][0]["asr"], {"fish-asr": "おかえり", "mimo-asr": "お帰り"})
                audit = read_json(output / "llm_subtitles/decisions.json")["records"]
                self.assertEqual(audit[0]["scriptLine"], "おかえり。")
                self.assertEqual(audit[1]["scriptLine"], "おやすみ。")
                ref_audit = read_json(output / "asr_subtitles/reference_audit.json")
                self.assertEqual(ref_audit["engines"]["mimo-asr"]["ok"], 1)

    def test_document_adapter_runs_once_in_reference_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "audio.wav"
            _write_wav(source, 4.0)
            blocks = [
                VTTBlock(0, 0, 2000, "おはよう"),
                VTTBlock(1, 2000, 4000, "おやすみ"),
            ]
            doc_adapter = _FakeDocumentRefAdapter([
                VTTBlock(0, 100, 1900, "おはよう！", speaker="S01"),
                VTTBlock(1, 2100, 3900, "おやすみ！", speaker="S01"),
            ])
            stage = ParallelReferenceStage(
                (ReferenceEngine("moss-transcribe-diarize", {}),),
                FileResultCache(tmp, "asr_references"),
                workers=3,
            )
            with patch("modules.asr.references.create_asr", return_value=doc_adapter):
                res = stage.run(ReferenceInput(str(source), "fish-asr", tuple(blocks)))
            self.assertEqual(doc_adapter.calls, 1)
            self.assertEqual(res.transcripts[0]["moss-transcribe-diarize"], "おはよう！")
            self.assertEqual(res.transcripts[1]["moss-transcribe-diarize"], "おやすみ！")

    def test_parallel_reference_engines_and_progress_and_coarse_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "audio.wav"
            _write_wav(source, 4.0)
            parent = AsrSlice("p0", 0, 4000, 0, 4000, ("r0",))
            blocks = [
                VTTBlock(
                    0, 0, 2000, "一句目", asr_slice=parent,
                    aligned_sentence=AlignedSentenceBlock("p0-s0", "p0", 0, 2000, "一句目", ("r0",), "m", "high", source_start_ms=0, source_end_ms=4000),
                ),
                VTTBlock(
                    1, 2000, 4000, "二句目", asr_slice=parent,
                    aligned_sentence=AlignedSentenceBlock("p0-s1", "p0", 2000, 4000, "二句目", ("r0",), "m", "high", source_start_ms=0, source_end_ms=4000),
                ),
            ]
            # Coarse-only engine (single segment across 0..4000) vs delayed fast engine
            a1 = _FakeSliceRefAdapter(delay=0.25, segments=[ASRSegment("全体テキスト", 0.0, 4.0)])
            a2 = _FakeSliceRefAdapter(delay=0.25, segments=[ASRSegment("一", 0.0, 2.0), ASRSegment("二", 2.0, 4.0)])

            def _factory(backend, **_kwargs):
                return a1 if backend == "mimo-asr" else a2

            stage = ParallelReferenceStage(
                (ReferenceEngine("mimo-asr", {}), ReferenceEngine("deepseek-asr", {})),
                FileResultCache(tmp, "asr_references"),
                workers=3,
            )
            progress_buf = io.StringIO()
            t0 = time.perf_counter()
            with patch("modules.asr.references.create_asr", side_effect=_factory), \
                    patch("sys.stdout", progress_buf):
                res = stage.run(ReferenceInput(str(source), "fish-asr", tuple(blocks)))
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.45)  # parallel (< 0.25 + 0.25)
            # Fine timestamps projected onto blocks 0 and 1
            self.assertEqual(res.transcripts[0]["deepseek-asr"], "一")
            self.assertEqual(res.transcripts[1]["deepseek-asr"], "二")
            # Coarse 1:N observation emitted as coarse_spans
            self.assertEqual(len(res.coarse_spans), 1)
            self.assertEqual(res.coarse_spans[0].backend, "mimo-asr")
            self.assertEqual(res.coarse_spans[0].text, "全体テキスト")
            self.assertIn("[PROGRESS]", progress_buf.getvalue())

    def test_fault_tolerance_reference_failure_and_primary_fallback_and_all_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "audio.wav"
            _write_wav(source, 2.0)

            # Case 1: Reference engine fails -> zero retries, pipeline still succeeds
            out1 = Path(tmp) / "case1"
            failing_ref = _FakeSliceRefAdapter(fail=True)
            blocks = [VTTBlock(0, 0, 2000, "こんにちは")]
            with patch("modules.vad.stage.run_vad_stage", return_value=[SpeechRegion(0.0, 2.0)]), \
                    patch("modules.asr.slice_engine.transcribe_slices", return_value=blocks), \
                    patch("modules.asr.references.create_asr", return_value=failing_ref), \
                    patch.object(LLMRuntime, "_post_uncached", side_effect=[
                        "摘要",
                        '{"items":[{"index":0,"action":"keep","sentences":["你好。"]}]}',
                    ]):
                res1 = run_pipeline(
                    str(source), "", str(out1),
                    tts_backend="subtitles-only",
                    asr_kwargs={"api_key": "k"},
                    asr_references=[{"backend": "mimo-asr", "kwargs": {"api_key": "k2"}}],
                    llm_kwargs={"provider": "openai", "api_key": "k", "model": "m", "max_retries": 0},
                )
            self.assertEqual(failing_ref.calls, 1)  # no retry
            self.assertIn("你好。", read_text(res1["final_vtt"]))
            self.assertTrue(res1["warnings"])

            # Case 2: Primary ASR fails completely, reference ASR promoted to fallback primary
            out2 = Path(tmp) / "case2"
            good_ref = _FakeSliceRefAdapter(segments=[ASRSegment("ただいま", 0.0, 2.0)])
            with patch("modules.vad.stage.run_vad_stage", return_value=[SpeechRegion(0.0, 2.0)]), \
                    patch("modules.asr.slice_engine.transcribe_slices", side_effect=ASRError("primary down")), \
                    patch("modules.asr.references.create_asr", return_value=good_ref), \
                    patch.object(LLMRuntime, "_post_uncached", side_effect=[
                        "摘要",
                        '{"items":[{"index":0,"action":"keep","sentences":["我回来了。"]}]}',
                    ]):
                res2 = run_pipeline(
                    str(source), "", str(out2),
                    tts_backend="subtitles-only",
                    asr_kwargs={"api_key": "k"},
                    asr_references=[{"backend": "mimo-asr", "kwargs": {"api_key": "k2"}}],
                    llm_kwargs={"provider": "openai", "api_key": "k", "model": "m", "max_retries": 0},
                )
            self.assertIn("我回来了。", read_text(res2["final_vtt"]))
            self.assertTrue(any("自动回退使用" in w for w in res2["warnings"]))

            # Case 3: ALL ASR engines fail -> pipeline still completes without raising
            out3 = Path(tmp) / "case3"
            bad_ref = _FakeSliceRefAdapter(fail=True)
            with patch("modules.vad.stage.run_vad_stage", return_value=[SpeechRegion(0.0, 2.0)]), \
                    patch("modules.asr.slice_engine.transcribe_slices", side_effect=ASRError("primary down")), \
                    patch("modules.asr.references.create_asr", return_value=bad_ref):
                res3 = run_pipeline(
                    str(source), "", str(out3),
                    tts_backend="subtitles-only",
                    asr_kwargs={"api_key": "k"},
                    asr_references=[{"backend": "mimo-asr", "kwargs": {"api_key": "k2"}}],
                    llm_kwargs={"provider": "openai", "api_key": "k", "model": "m", "max_retries": 0},
                )
            self.assertTrue(res3["warnings"])
            self.assertIn("WEBVTT", read_text(res3["final_vtt"]))

    def test_fun_asr_transcribe_batch_partial_failure_does_not_abort(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                p1 = Path(tmp) / "a.wav"
                p2 = Path(tmp) / "b.wav"
                _write_wav(p1, 1.0)
                _write_wav(p2, 1.0)
                submits = []

                async def handler(request: httpx.Request) -> httpx.Response:
                    if request.url.path.endswith("/uploads"):
                        return httpx.Response(200, json={"data": {
                            "upload_host": "https://upload.example.com",
                            "upload_dir": "tmp/batch",
                            "oss_access_key_id": "id",
                            "policy": "pol",
                            "signature": "sig",
                        }})
                    if request.url.host == "upload.example.com":
                        return httpx.Response(200)
                    if request.url.path.endswith("/services/audio/asr/transcription"):
                        payload = json.loads(request.content)
                        submits.append(payload["input"]["file_urls"])
                        return httpx.Response(200, json={"output": {"task_id": "batch-1"}})
                    if request.url.path.endswith("/tasks/batch-1"):
                        return httpx.Response(200, json={"output": {
                            "task_status": "SUCCEEDED",
                            "results": [
                                {"file_url": submits[0][0], "subtask_status": "SUCCEEDED", "transcription_url": "https://res.example.com/1.json"},
                                {"file_url": submits[0][1], "subtask_status": "FAILED", "message": "internal error"},
                            ],
                        }})
                    if str(request.url) == "https://res.example.com/1.json":
                        return httpx.Response(200, json={"transcripts": [{"text": "おはよう"}]})
                    return httpx.Response(404)

                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                    outcomes = await FunASRAdapter(api_key="k", poll_interval=0.01).transcribe_batch(
                        [str(p1), str(p2)], client=client, batch_size=20
                    )
                self.assertEqual(len(submits), 1)
                self.assertEqual(len(submits[0]), 2)
                self.assertIsInstance(outcomes[0], ASRResult)
                self.assertEqual(outcomes[0].text, "おはよう")
                self.assertIsInstance(outcomes[1], ASRError)

        asyncio.run(_run())

    def test_fun_asr_transcribe_batch_aligns_https_resolved_urls_out_of_order_and_missing(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                p0 = Path(tmp) / "slice.wav"
                p1 = Path(tmp) / "silent.wav"
                p2 = Path(tmp) / "日本語 クリップ.wav"
                _write_wav(p0, 1.0)
                _write_wav(p1, 1.0)
                _write_wav(p2, 1.0)
                submits = []

                async def handler(request: httpx.Request) -> httpx.Response:
                    if request.url.path.endswith("/uploads"):
                        return httpx.Response(200, json={"data": {
                            "upload_host": "https://upload.example.com",
                            "upload_dir": "tmp/batch",
                            "oss_access_key_id": "id",
                            "policy": "pol",
                            "signature": "sig",
                        }})
                    if request.url.host == "upload.example.com":
                        return httpx.Response(200)
                    if request.url.path.endswith("/services/audio/asr/transcription"):
                        payload = json.loads(request.content)
                        submits.append(payload["input"]["file_urls"])
                        return httpx.Response(200, json={"output": {"task_id": "batch-oos"}})
                    if request.url.path.endswith("/tasks/batch-oos"):
                        # Simulate DashScope OssResourceResolve rewriting oss:// -> signed https://,
                        # returning subtasks in reverse completion order, and omitting p1.
                        from urllib.parse import quote
                        u0 = quote(submits[0][0][len("oss://"):], safe="/")
                        u2 = quote(submits[0][2][len("oss://"):], safe="/")
                        return httpx.Response(200, json={"output": {
                            "task_status": "SUCCEEDED",
                            "results": [
                                {
                                    "file_url": f"https://dashscope-instant.oss-cn-beijing.aliyuncs.com/{u2}?Expires=99&Signature=s2",
                                    "subtask_status": "SUCCEEDED",
                                    "transcription_url": "https://res.example.com/2.json",
                                },
                                {
                                    "file_url": f"https://dashscope-instant.oss-cn-beijing.aliyuncs.com/{u0}?Expires=99&Signature=s0",
                                    "subtask_status": "SUCCEEDED",
                                    "transcription_url": "https://res.example.com/0.json",
                                },
                            ],
                        }})
                    if str(request.url) == "https://res.example.com/0.json":
                        return httpx.Response(200, json={"transcripts": [{"text": "先頭のセリフ"}]})
                    if str(request.url) == "https://res.example.com/2.json":
                        return httpx.Response(200, json={"transcripts": [{"text": "三番目のセリフ"}]})
                    return httpx.Response(404)

                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                    outcomes = await FunASRAdapter(api_key="k", poll_interval=0.01).transcribe_batch(
                        [str(p0), str(p1), str(p2)], client=client, batch_size=20
                    )
                self.assertIsInstance(outcomes[0], ASRResult)
                self.assertEqual(outcomes[0].text, "先頭のセリフ")
                # Omitted middle subtask must NOT steal p0 or p2's transcript via positional fallback.
                self.assertIsInstance(outcomes[1], ASRError)
                self.assertIsInstance(outcomes[2], ASRResult)
                self.assertEqual(outcomes[2].text, "三番目のセリフ")

        asyncio.run(_run())

    def test_chunking_sequential_context_merge_and_fail_open(self):
        # 1. Dual-cap + pause-boundary chunking
        rows = [
            VTTBlock(0, 0, 1000, "a"),
            VTTBlock(1, 1200, 2200, "b"),
            VTTBlock(2, 5000, 6000, "c"),  # 2800ms pause after index 1
        ]
        chunks = partition_proofreading_chunks(rows, max_items=10, max_chars=5000, min_items_for_pause_cut=2, pause_cut_gap_ms=1500)
        self.assertEqual([[b.index for b in c] for c in chunks], [[0, 1], [2]])

        # 2. Merge guardrail validation
        bad_merge = parse_proofreading_chunk_decisions(
            '{"items":[{"action":"merge","mergeIndices":[0,2],"sentences":["跨段"]}]}',
            rows,
            allow_merge=True,
        )
        self.assertIsNone(bad_merge)  # non-contiguous rejected

        good_merge = parse_proofreading_chunk_decisions(
            '{"items":[{"action":"merge","mergeIndices":[0,1],"sentences":["合并句。"]}]}',
            rows[:2],
            allow_merge=True,
        )
        assert good_merge is not None
        self.assertEqual(good_merge[0].action, "merge")
        self.assertEqual(good_merge[0].merged_indices, (0, 1))
        self.assertEqual(good_merge[1].action, "delete")

        # 2b. Multi-clause (5-way) contiguous merge within 20s and single-index merge -> keep normalization
        five_clauses = [
            VTTBlock(36, 207750, 212670, "あんまり大きな声出しちゃ"),
            VTTBlock(37, 213940, 214670, "ダメだよ"),
            VTTBlock(38, 215140, 217580, "ほら、まだ学校だ"),
            VTTBlock(39, 218740, 220930, "し、こんなことしてるのバレたら"),
            VTTBlock(40, 221950, 223490, "大変だもんね."),
        ]
        five_merged = parse_proofreading_chunk_decisions(
            '{"items":[{"index":36,"action":"merge","mergeIndices":[36,37,38,39,40],"sentences":["不能太大声哦，要是被发现就麻烦了。"]}]}',
            five_clauses,
            allow_merge=True,
        )
        assert five_merged is not None
        self.assertEqual(five_merged[36].action, "merge")
        self.assertEqual(five_merged[36].merged_indices, (36, 37, 38, 39, 40))
        for follower in (37, 38, 39, 40):
            self.assertEqual(five_merged[follower].action, "delete")

        singleton_merge = parse_proofreading_chunk_decisions(
            '{"items":[{"index":36,"action":"merge","mergeIndices":[36],"sentences":["不能太大声哦。"]}]}',
            [five_clauses[0]],
            allow_merge=False,
        )
        assert singleton_merge is not None
        self.assertEqual(singleton_merge[36].action, "keep")
        self.assertEqual(singleton_merge[36].sentences, ("不能太大声哦。",))

        # 3. Sequential cursor progression + merge output + fail-open degradation in SubtitleStage
        class _FakeGen:
            cache = None

            def __init__(self):
                self.calls = []
                self.responses = [
                    "摘要",
                    # Chunk 0 (items 0,1): merge 0+1
                    json.dumps({"items": [{"action": "merge", "mergeIndices": [0, 1], "sentences": ["昨晚买的书我读完了。"], "scriptLine": 1}]}, ensure_ascii=False),
                    # Chunk 1 (item 2): invalid response -> fail-open degrades to skip_tts=True!
                    "not json",
                ]

            def request_key(self, system, user, max_tokens):
                return f"{len(self.calls)}:{hash(user)}"

            async def complete(self, system, user, max_tokens=None):
                self.calls.append((system, user, max_tokens))
                return self.responses.pop(0)

        cfg = LLMConfig(provider="openai", api_key="k", model="m", max_retries=0)
        gen = _FakeGen()
        caps = create_capabilities(cfg, runtime=gen)
        # Force 2 chunks by setting tight pause gap on blocks
        stage_blocks = (
            VTTBlock(0, 0, 1000, "昨日買った本を"),
            VTTBlock(1, 1100, 2200, "全部読んだよ"),
            VTTBlock(2, 10000, 11000, "壊れた段"),
        )
        with patch("modules.llm.capabilities.capSegmentOptimize.service.partition_proofreading_chunks",
                   return_value=[list(stage_blocks[:2]), list(stage_blocks[2:])]):
            out = LLMSubtitleStage(cfg, caps).run(SubtitleStageInput(
                stage_blocks,
                source="asr",
                preserve_source_timeline=True,
                transcripts={0: {"fish": "昨日買った本を"}, 1: {"fish": "全部読んだよ"}, 2: {"fish": "壊れた段"}},
                script_lines=("昨日買った本を全部読んだよ。", "次のセリフ。"),
                reference_spans=(ReferenceSpan("mimo-asr", 0, 2200, "昨日買った本を全部読んだよ"),),
                fail_open=True,
            ))

        # Verify previousTranslations carried from chunk 0 into chunk 1
        chunk1_payload = json.loads(gen.calls[2][1])
        self.assertEqual(chunk1_payload["previousTranslations"], ["昨晚买的书我读完了。"])
        self.assertEqual(len(out.blocks), 2)
        self.assertEqual((out.blocks[0].start_ms, out.blocks[0].end_ms, out.blocks[0].text), (0, 2200, "昨晚买的书我读完了。"))
        self.assertEqual(out.blocks[0].source_text, "昨日買った本を全部読んだよ")
        self.assertTrue(out.blocks[1].skip_tts)
        self.assertEqual(out.blocks[1].text, "")
        self.assertEqual(out.blocks[1].source_text, "壊れた段")
        self.assertTrue(out.warnings)

    def test_proofreading_missing_recovery_preserves_contiguous_merge_and_syncs_singleton_prompt(self):
        class _RecoveryGen:
            cache = None

            def __init__(self):
                self.calls = []
                self.responses = [
                    "摘要",
                    # First chunk call (0, 1, 2): decides 0 only, omits contiguous tail (1, 2).
                    json.dumps({"items": [{"index": 0, "action": "keep", "sentences": ["你看，我们还在学校呢。"]}]}, ensure_ascii=False),
                    # Contiguous missing run [1, 2]: merges 1+2 cleanly instead of splitting into duplicate singletons.
                    json.dumps({"items": [{"index": 1, "action": "merge", "mergeIndices": [1, 2], "sentences": ["要是被人发现我们在做这种事，可就麻烦了。"]}]}, ensure_ascii=False),
                    # Second chunk call (3, 4, 5): decides middle 4 only, leaving non-contiguous singletons [3] and [5].
                    json.dumps({"items": [{"index": 4, "action": "keep", "sentences": ["中间句。"]}]}, ensure_ascii=False),
                    # Singleton recovery for [3]: even if LLM emits single-index merge, it normalizes to keep.
                    json.dumps({"items": [{"index": 3, "action": "merge", "mergeIndices": [3], "sentences": ["不能太大声哦。"]}]}, ensure_ascii=False),
                    # Singleton recovery for [5]:
                    json.dumps({"items": [{"index": 5, "action": "keep", "sentences": ["结尾句。"]}]}, ensure_ascii=False),
                ]

            def request_key(self, system, user, max_tokens):
                return f"{len(self.calls)}:{hash(user)}"

            async def complete(self, system, user, max_tokens=None):
                self.calls.append((system, user, max_tokens))
                return self.responses.pop(0)

        cfg = LLMConfig(provider="openai", api_key="k", model="m", max_retries=0)
        gen = _RecoveryGen()
        caps = create_capabilities(cfg, runtime=gen)
        blocks = (
            VTTBlock(0, 0, 1500, "ほら、まだ学校だ"),
            VTTBlock(1, 1700, 3200, "し、こんなことしてるのバレたら"),
            VTTBlock(2, 3400, 4800, "大変だもんね."),
            VTTBlock(3, 10000, 11500, "あんまり大きな声出しちゃ"),
            VTTBlock(4, 11700, 13000, "真ん中"),
            VTTBlock(5, 13200, 14500, "最後"),
        )
        with patch(
            "modules.llm.capabilities.capSegmentOptimize.service.partition_proofreading_chunks",
            return_value=[list(blocks[:3]), list(blocks[3:])],
        ):
            out = LLMSubtitleStage(cfg, caps).run(SubtitleStageInput(
                blocks,
                source="asr",
                preserve_source_timeline=True,
                transcripts={b.index: {"deepseek-asr": b.text} for b in blocks},
                fail_open=True,
            ))

        # Contiguous tail recovery call (calls[2]) kept allow_merge=True prompt and carried block 0 in previousTranslations.
        self.assertIn('"action": "merge"', gen.calls[2][0])
        self.assertEqual(json.loads(gen.calls[2][1])["previousTranslations"], ["你看，我们还在学校呢。"])
        # Singleton recovery calls (calls[4] and calls[5]) switched to allow_merge=False prompt.
        self.assertIn("当前模式不允许跨片段合并", gen.calls[4][0])
        self.assertIn("当前模式不允许跨片段合并", gen.calls[5][0])
        self.assertEqual(
            [(b.start_ms, b.end_ms, b.text, b.skip_tts) for b in out.blocks],
            [
                (0, 1500, "你看，我们还在学校呢。", False),
                (1700, 4800, "要是被人发现我们在做这种事，可就麻烦了。", False),
                (10000, 11500, "不能太大声哦。", False),
                (11700, 13000, "中间句。", False),
                (13200, 14500, "结尾句。", False),
            ],
        )

    def test_reference_slice_timeout_and_empty_exception_log_reason(self):
        class _RaisingAdapter(ASRAdapter):
            def __init__(self, exc_factory):
                self._exc_factory = exc_factory

            @property
            def name(self) -> str:
                return "mimo-asr"

            @property
            def timeout(self) -> float:
                return 10.0

            def is_configured(self) -> bool:
                return True

            async def transcribe(self, audio_path: str, language=None, timestamps=True, client=None) -> ASRResult:
                raise self._exc_factory()

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "audio.wav"
            _write_wav(source, 2.0)
            blocks = (VTTBlock(0, 0, 1000, "テスト"),)

            # 1. asyncio.wait_for timeout produces an empty-string TimeoutError
            slow = _FakeSliceRefAdapter(delay=0.2)
            stage_timeout = ParallelReferenceStage(
                (ReferenceEngine("mimo-asr", {}),),
                FileResultCache(tmp, "asr_references"),
                workers=1,
                slice_timeout=0.05,
            )
            buf_timeout = io.StringIO()
            with patch("modules.asr.references.create_asr", return_value=slow), \
                    patch("sys.stdout", buf_timeout):
                res_timeout = stage_timeout.run(ReferenceInput(str(source), "fish-asr", blocks))
            self.assertEqual(len(res_timeout.issues), 1)
            self.assertIn("请求超时（超过 0.05s）", res_timeout.issues[0].error)
            self.assertIn("请求超时（超过 0.05s）", buf_timeout.getvalue())

            # 2. Message-less transport exception falls back to exception class name
            stage_empty = ParallelReferenceStage(
                (ReferenceEngine("deepseek-asr", {}),),
                FileResultCache(tmp, "asr_references"),
                workers=1,
            )
            buf_empty = io.StringIO()
            with patch("modules.asr.references.create_asr", return_value=_RaisingAdapter(lambda: httpx.ReadTimeout(""))), \
                    patch("sys.stdout", buf_empty):
                res_empty = stage_empty.run(ReferenceInput(str(source), "fish-asr", blocks))
            self.assertEqual(len(res_empty.issues), 1)
            self.assertIn("ReadTimeout", res_empty.issues[0].error)
            self.assertIn("ReadTimeout", buf_empty.getvalue())

    def test_promote_fallback_blocks_skips_punctuation_only_observations(self):
        slices = (
            SpeechRegion(0.0, 1.0, speech_start_ms=0, speech_end_ms=1000),
            SpeechRegion(2.0, 3.0, speech_start_ms=2000, speech_end_ms=3000),
            SpeechRegion(4.0, 5.0, speech_start_ms=4000, speech_end_ms=5000),
            SpeechRegion(6.0, 7.0, speech_start_ms=6000, speech_end_ms=7000),
            SpeechRegion(8.0, 9.0, speech_start_ms=8000, speech_end_ms=9000),
        )
        raw = RawReferenceRun(
            observations_by_backend={
                "qwen-audio-3.1-asr-flash": [
                    ReferenceObservation("qwen-audio-3.1-asr-flash", 0, 1000, "…", False),
                    ReferenceObservation("qwen-audio-3.1-asr-flash", 2000, 3000, "……", False),
                    ReferenceObservation("qwen-audio-3.1-asr-flash", 4000, 5000, "ーーー", False),
                    ReferenceObservation("qwen-audio-3.1-asr-flash", 6000, 7000, "♡♪", False),
                    ReferenceObservation("qwen-audio-3.1-asr-flash", 8000, 9000, "...", False),
                ],
                "fun-asr": [
                    ReferenceObservation("fun-asr", 8000, 9000, "おはよう", False),
                ],
            },
            issues=(),
            elapsed_seconds=0.0,
            engine_stats={},
        )
        blocks, issues = promote_fallback_blocks([], slices, raw, "deepseek-asr")
        self.assertEqual(len(blocks), 1)
        self.assertEqual((blocks[0].start_ms, blocks[0].end_ms, blocks[0].text), (8000, 9000, "おはよう"))
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].backend, "fun-asr")
