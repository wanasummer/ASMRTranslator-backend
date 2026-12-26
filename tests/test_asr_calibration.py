"""Unit and integration tests for ASR Chinese-hallucination calibration & LLM caps."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from modules.asr.calibration import (
    AsrCalibrationInput,
    AsrCalibrationStage,
    write_calibration_audit,
)
from modules.llm import LLMConfig, LLMRuntime
from modules.llm.capabilities.capAsrBoundary import AsrBoundaryCapability
from modules.llm.capabilities.capAsrDetect import AsrDetectCapability
from modules.llm.capabilities.capAsrResolve import AsrResolveCapability
from modules.llm.contracts import AsrBoundaryDecision, AsrResolveDecision
from modules.pipeline import run_pipeline
from modules.storage import read_json
from modules.vad.contracts import AsrSlice
from modules.vad.models import SpeechRegion
from modules.vtt_parser import VTTBlock


class _ScriptedRuntime:
    cache = None

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, int | None]] = []

    def request_key(self, system: str, user: str, max_tokens: int | None) -> str:
        return f"k:{len(self.calls)}"

    async def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        self.calls.append((system, user, max_tokens))
        return self.responses.pop(0)


class AsrCalibrationCapabilitiesTests(unittest.TestCase):
    def test_cap_asr_detect_parses_retries_and_excludes_user_prompt(self) -> None:
        sentinel_prompt = "SECRET_USER_TRANSLATION_STYLE_PROMPT"
        cfg = LLMConfig(
            provider="openai",
            api_key="k",
            model="m",
            max_retries=1,
            translation_prompt=sentinel_prompt,
        )
        runtime = _ScriptedRuntime([
            "not valid json",
            '```json\n{"flagged": [2, 999, true, "bad"]}\n```',
        ])
        cap = AsrDetectCapability(runtime, cfg)
        rows = [
            VTTBlock(1, 0, 1000, "大丈夫？"),
            VTTBlock(2, 1000, 2000, "你好"),
        ]
        result = asyncio.run(cap.detect_chinese(rows))
        self.assertEqual(result, {2})
        self.assertEqual(len(runtime.calls), 2)
        for system, user, _ in runtime.calls:
            self.assertNotIn(sentinel_prompt, system)
            self.assertNotIn(sentinel_prompt, user)
        self.assertEqual(runtime.calls[0][1], "1\t大丈夫？\n2\t你好")

    def test_cap_asr_boundary_parses_retries_and_excludes_user_prompt(self) -> None:
        sentinel_prompt = "SECRET_USER_PROMPT_BOUNDARY"
        cfg = LLMConfig(
            provider="openai",
            api_key="k",
            model="m",
            max_retries=1,
            translation_prompt=sentinel_prompt,
        )
        runtime = _ScriptedRuntime([
            '{"expandLeft": "yes", "expandRight": true}',
            '{"expandLeft": true, "expandRight": true, "reason": "both sides clipped"}',
        ])
        cap = AsrBoundaryCapability(runtime, cfg)
        decision = asyncio.run(cap.diagnose(
            ["谢谢", "你好"],
            ["前の文1", "前の文2", "前の文3"],
            ["次の文1", "次の文2", "次の文3"],
            start_ms=1000,
            end_ms=2500,
        ))
        self.assertEqual(decision, AsrBoundaryDecision(True, True, "both sides clipped"))
        payload = json.loads(runtime.calls[0][1])
        self.assertEqual(payload["prevJapanese"], ["前の文2", "前の文3"])
        self.assertEqual(payload["nextJapanese"], ["次の文1", "次の文2"])
        self.assertEqual(payload["durationMs"], 1500)
        for system, user, _ in runtime.calls:
            self.assertNotIn(sentinel_prompt, system)
            self.assertNotIn(sentinel_prompt, user)

    def test_cap_asr_resolve_keep_delete_and_excludes_user_prompt(self) -> None:
        sentinel_prompt = "SECRET_USER_PROMPT_RESOLVE"
        cfg = LLMConfig(
            provider="openai",
            api_key="k",
            model="m",
            max_retries=1,
            translation_prompt=sentinel_prompt,
        )
        runtime = _ScriptedRuntime([
            '{"action": "keep", "text": ""}',
            '{"action": "keep", "text": "ねえ、聞いてる？", "reason": "fits context"}',
            '{"action": "skip", "reason": "pure breathing"}',
        ])
        cap = AsrResolveCapability(runtime, cfg)
        keep_dec = asyncio.run(cap.resolve(["你", "你好", "你在吗"], "温柔聊天", ["前"], ["后"]))
        self.assertEqual(keep_dec, AsrResolveDecision("keep", "ねえ、聞いてる？", "fits context"))
        del_dec = asyncio.run(cap.resolve(["谢谢", "谢谢观看", "感谢"], "温柔聊天", ["前"], ["后"]))
        self.assertEqual(del_dec, AsrResolveDecision("delete", "", "pure breathing"))
        for system, user, _ in runtime.calls:
            self.assertNotIn(sentinel_prompt, system)
            self.assertNotIn(sentinel_prompt, user)


class AsrCalibrationStageTests(unittest.TestCase):
    def test_pure_kana_and_clean_japanese_make_no_retries(self) -> None:
        detect_fn = AsyncMock(return_value=set())
        detect = SimpleNamespace(detect_chinese=detect_fn)
        recognizer = AsyncMock()
        stage = AsrCalibrationStage(llm_detect=detect, recognizer=recognizer)

        kana_only = (VTTBlock(0, 0, 1000, "こんにちは"), VTTBlock(1, 1000, 2000, "おやすみ"))
        res_kana = stage.run(AsrCalibrationInput("a.wav", kana_only, "fish-asr", {}))
        self.assertEqual(res_kana.blocks, kana_only)
        detect_fn.assert_not_awaited()
        recognizer.assert_not_awaited()

        clean_kanji = (VTTBlock(0, 0, 1000, "大丈夫？"),)
        res_kanji = stage.run(AsrCalibrationInput("a.wav", clean_kanji, "fish-asr", {}))
        self.assertEqual(res_kanji.blocks, clean_kanji)
        detect_fn.assert_awaited_once()
        recognizer.assert_not_awaited()

    def test_language_zh_is_completely_bypassed(self) -> None:
        detect_fn = AsyncMock()
        detect = SimpleNamespace(detect_chinese=detect_fn)
        recognizer = AsyncMock()
        stage = AsrCalibrationStage(llm_detect=detect, recognizer=recognizer)
        blocks = (VTTBlock(0, 0, 1000, "谢谢观看"),)
        res = stage.run(AsrCalibrationInput("a.wav", blocks, "chickenrice", {}, language="zh"))
        self.assertEqual(res.blocks, blocks)
        detect_fn.assert_not_awaited()
        recognizer.assert_not_awaited()

    def test_retry2_recovers_and_preserves_timestamps_and_slice(self) -> None:
        slice_ref = AsrSlice("s0", 1000, 3000, 1000, 3000, ("r0",))
        original = VTTBlock(
            0, 1000, 3000, "谢谢观看",
            asr_slice=slice_ref,
            source_text="谢谢观看",
            asr_boost_spans=({"start_ms": 1000, "end_ms": 3000, "text": "谢谢观看"},),
        )
        recognizer = AsyncMock(return_value="ゆっくり休んでね。")
        stage = AsrCalibrationStage(recognizer=recognizer)
        res = stage.run(AsrCalibrationInput("a.wav", (original,), "fish-asr", {}))
        recognizer.assert_awaited_once_with(1000, 3000)
        self.assertEqual(res.stats.recovered_retry2, 1)
        out = res.blocks[0]
        self.assertEqual(out.text, "ゆっくり休んでね。")
        self.assertEqual(out.source_text, "ゆっくり休んでね。")
        self.assertEqual((out.start_ms, out.end_ms), (1000, 3000))
        self.assertEqual(out.asr_slice, slice_ref)
        self.assertEqual(out.asr_boost_spans, ())

    def test_boundary_expansion_modes_only_affect_recognition_interval(self) -> None:
        cases = [
            (True, False, 500, 2000),
            (False, True, 1000, 2500),
            (True, True, 500, 2500),
            (False, False, 1000, 2000),
        ]
        for exp_l, exp_r, want_s, want_e in cases:
            with self.subTest(expand_left=exp_l, expand_right=exp_r):
                slice_ref = AsrSlice("s0", 1000, 2000, 1000, 2000, ("r0",))
                block = VTTBlock(0, 1000, 2000, "谢谢观看", asr_slice=slice_ref)
                prev_b = VTTBlock(0, 0, 900, "おはよう")
                cur_b = VTTBlock(1, 1000, 2000, "谢谢观看", asr_slice=slice_ref)
                next_b = VTTBlock(2, 2100, 3000, "おやすみ")
                del block
                recognizer = AsyncMock(side_effect=["请订阅", "ねえ、大丈夫？"])
                detect = SimpleNamespace(detect_chinese=AsyncMock(side_effect=[{1}, set()]))
                boundary = SimpleNamespace(diagnose=AsyncMock(return_value=AsrBoundaryDecision(exp_l, exp_r, "diag")))
                resolver = SimpleNamespace(resolve=AsyncMock())
                stage = AsrCalibrationStage(
                    llm_detect=detect,
                    boundary_analyzer=boundary,
                    resolver=resolver,
                    recognizer=recognizer,
                    duration_probe=lambda _p: 5.0,
                )
                res = stage.run(AsrCalibrationInput("a.wav", (prev_b, cur_b, next_b), "fish-asr", {}))
                self.assertEqual(recognizer.await_args_list[0].args, (1000, 2000))
                self.assertEqual(recognizer.await_args_list[1].args, (want_s, want_e))
                self.assertEqual(res.stats.recovered_retry3, 1)
                self.assertEqual(res.blocks[1].start_ms, 1000)
                self.assertEqual(res.blocks[1].end_ms, 2000)
                self.assertEqual(res.blocks[1].asr_slice, slice_ref)
                self.assertEqual(res.blocks[1].text, "ねえ、大丈夫？")
                resolver.resolve.assert_not_awaited()

    def test_right_expansion_clamps_to_audio_duration_and_left_clamps_to_zero(self) -> None:
        block = VTTBlock(0, 200, 4800, "谢谢观看")
        recognizer = AsyncMock(side_effect=["请订阅", "おかえり。"])
        boundary = SimpleNamespace(diagnose=AsyncMock(return_value=AsrBoundaryDecision(True, True, "both")))
        stage = AsrCalibrationStage(
            boundary_analyzer=boundary,
            resolver=SimpleNamespace(resolve=AsyncMock()),
            recognizer=recognizer,
            duration_probe=lambda _p: 5.0,
        )
        res = stage.run(AsrCalibrationInput("a.wav", (block,), "fish-asr", {}))
        self.assertEqual(recognizer.await_args_list[1].args, (0, 5000))
        self.assertEqual((res.blocks[0].start_ms, res.blocks[0].end_ms), (200, 4800))

    def test_retry3_still_flagged_lazily_summarizes_once_and_resolves_keep_and_delete(self) -> None:
        blocks = (
            VTTBlock(0, 0, 1000, "おはよう"),
            VTTBlock(1, 1000, 2000, "谢谢观看"),
            VTTBlock(2, 2000, 3000, "请点赞"),
            VTTBlock(3, 3000, 4000, "またね"),
        )
        # Attempt 2 & 3 for both block 1 and block 2 remain flagged Chinese.
        recognizer = AsyncMock(side_effect=["谢谢", "感谢收看", "订阅", "你好"])
        detect = SimpleNamespace(detect_chinese=AsyncMock(side_effect=[{1, 2}, {2}]))
        boundary = SimpleNamespace(diagnose=AsyncMock(return_value=AsrBoundaryDecision(False, False, "retry")))
        summarizer = SimpleNamespace(summarize=AsyncMock(return_value="温柔早安剧情"))
        resolver = SimpleNamespace(resolve=AsyncMock(side_effect=[
            AsrResolveDecision("keep", "起きてる？", "context match"),
            AsrResolveDecision("delete", "", "pure breathing noise"),
        ]))
        stage = AsrCalibrationStage(
            llm_detect=detect,
            boundary_analyzer=boundary,
            resolver=resolver,
            summarizer=summarizer,
            recognizer=recognizer,
        )
        res = stage.run(AsrCalibrationInput("a.wav", blocks, "fish-asr", {}))
        summarizer.summarize.assert_awaited_once()
        self.assertEqual(resolver.resolve.await_count, 2)
        self.assertEqual(res.stats.resolved_keep, 1)
        self.assertEqual(res.stats.removed_noise, 1)
        self.assertEqual(
            [(b.index, b.text, b.start_ms, b.end_ms) for b in res.blocks],
            [
                (0, "おはよう", 0, 1000),
                (1, "起きてる？", 1000, 2000),
                (2, "またね", 3000, 4000),
            ],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = write_calibration_audit(tmpdir, res)
            audit = read_json(audit_path)
            self.assertEqual(audit["resolvedKeep"], 1)
            self.assertEqual(audit["removedNoise"], 1)
            self.assertEqual(len(audit["records"]), 2)

    def test_empty_retry2_or_retry3_removes_block(self) -> None:
        blocks = (
            VTTBlock(0, 0, 1000, "谢谢观看"),
            VTTBlock(1, 1000, 2000, "请订阅"),
            VTTBlock(2, 2000, 3000, "おやすみ"),
        )
        recognizer = AsyncMock(side_effect=["", "感谢", ""])
        boundary = SimpleNamespace(diagnose=AsyncMock(return_value=AsrBoundaryDecision(False, False)))
        stage = AsrCalibrationStage(
            boundary_analyzer=boundary,
            resolver=SimpleNamespace(resolve=AsyncMock()),
            recognizer=recognizer,
        )
        res = stage.run(AsrCalibrationInput("a.wav", blocks, "fish-asr", {}))
        self.assertEqual(res.stats.removed_noise, 2)
        self.assertEqual([(b.index, b.text) for b in res.blocks], [(0, "おやすみ")])

    def test_unconfigured_llm_runs_deterministic_and_retry2_only(self) -> None:
        blocks = (
            VTTBlock(0, 0, 1000, "谢谢观看"),
            VTTBlock(1, 1000, 2000, "请订阅"),
        )
        recognizer = AsyncMock(side_effect=["ただいま", "还是中文"])
        stage = AsrCalibrationStage(recognizer=recognizer)
        res = stage.run(AsrCalibrationInput("a.wav", blocks, "fish-asr", {}))
        self.assertEqual(res.stats.recovered_retry2, 1)
        self.assertEqual(res.stats.unresolved, 1)
        self.assertEqual(res.blocks[0].text, "ただいま")
        self.assertEqual(res.blocks[1].text, "请订阅")
        self.assertTrue(any("未配置 LLM" in w for w in res.warnings))

    def test_pipeline_runs_calibration_before_detect_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            audio = root / "source.wav"
            audio.write_bytes(b"RIFF")
            out_dir = root / "work"
            raw_blocks = [
                VTTBlock(0, 0, 2000, "谢谢观看"),
                VTTBlock(1, 2000, 4000, "おやすみ"),
            ]
            seen_by_detect: list[str] = []

            class _FakeDetectStage:
                def run(self, stage_input, _artifacts_dir):
                    seen_by_detect.extend(b.text for b in stage_input.asr_blocks)
                    return SimpleNamespace(blocks=stage_input.asr_blocks, summary={"ok": True})

            class _FakeAdapter:
                name = "fish-asr"
                timeout = 30.0

                def is_configured(self) -> bool:
                    return True

                async def transcribe(self, _path, language=None, timestamps=True, client=None):
                    from modules.asr.models import ASRResult, ASRSegment
                    return ASRResult("おかえり", 2.0, [ASRSegment("おかえり", 0.0, 2.0)])

            llm_responses = [
                '{"flagged": []}',  # capAsrDetect on raw block 0 (wait: block 0 already deterministic!)
                "日常",             # summary
                '{"action":"keep","sentences":["我回来了。"]}',
                '{"action":"keep","sentences":["晚安。"]}',
            ]
            with patch("modules.vad.stage.run_analysis_stage", return_value=([SpeechRegion(0.0, 4.0)], [])), \
                    patch("modules.asr.slice_engine.transcribe_slices", return_value=raw_blocks), \
                    patch("modules.asr.calibration.create_asr", return_value=_FakeAdapter()), \
                    patch("modules.asr.calibration.extract_chunk"), \
                    patch("modules.detect.create_detect_stage", return_value=_FakeDetectStage()), \
                    patch.object(LLMRuntime, "_post_uncached", side_effect=llm_responses), \
                    redirect_stdout(StringIO()):
                result = run_pipeline(
                    str(audio),
                    "",
                    str(out_dir),
                    tts_backend="subtitles-only",
                    asr_backend="fish-asr",
                    asr_kwargs={"api_key": "k", "language": "ja"},
                    detect_enabled=True,
                    llm_kwargs={
                        "provider": "openai",
                        "api_key": "k",
                        "model": "m",
                        "max_retries": 0,
                        "max_concurrent": 1,
                    },
                    artifacts_dir=str(out_dir),
                )
            self.assertEqual(seen_by_detect, ["おかえり", "おやすみ"])
            self.assertTrue((out_dir / "asr_subtitles" / "calibration_audit.json").is_file())
            self.assertIn("我回来了。", result["final_vtt_text"])


if __name__ == "__main__":
    unittest.main()
