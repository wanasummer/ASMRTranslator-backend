"""Tests for one-step per-segment translation, polishing, and deletion decisions."""

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from modules.error import LLMError
from modules.llm import LLMConfig, runtime as llm_runtime
from modules.llm.capabilities.capSegmentOptimize.parsing import parse_segment_decision
from modules.llm.capabilities.capSegmentOptimize.prompts import (
    DEFAULT_USER_PROMPT_FALLBACK,
    build_proofreading_chunk_system,
    build_segment_system,
    format_full_context,
    format_segment_user,
)
from modules.llm.factory import create_capabilities
from modules.pipeline import run_pipeline
from modules.storage import read_text
from modules.subtitle_processing import SubtitleStageInput
from modules.subtitle_processing.factory import create_subtitle_stage
from modules.vtt_parser import VTTBlock
from tests.llm_support import FakeHttpx, FakeResponse, process_asr, process_subtitles


def _openai_resp(content: str) -> FakeResponse:
    return FakeResponse(200, {"choices": [{"message": {"content": content}}]})


def _cfg(**overrides):
    base = {
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key": "sk-test",
        "model": "gpt-test",
        "max_retries": 0,
        "translation_prompt": "清洗语气词并保留主要对话。",
    }
    base.update(overrides)
    return base


class SegmentOptimizePromptTests(unittest.TestCase):
    def test_system_prompt_keeps_fixed_prefix_and_places_user_prompt_at_end(self):
        blocks = [
            VTTBlock(index=0, start_ms=0, end_ms=1000, text="おはようございます", speaker="遥"),
            VTTBlock(index=1, start_ms=1000, end_ms=2000, text="んっ…"),
        ]
        ctx = format_full_context(blocks)
        system_asr = build_segment_system(
            "清晨问候", ctx, source="asr", user_prompt="自定义要求"
        )
        self.assertIn("【单片段边界与内容归属（固定规则）】", system_asr)
        self.assertIn("【整体情节分析】\n清晨问候", system_asr)
        self.assertIn("0\t遥\tおはようございます\n1\tんっ…", system_asr)
        self.assertNotIn("[whispering]", system_asr)
        self.assertNotIn("情绪标签", system_asr)
        self.assertTrue(system_asr.endswith("【用户翻译与优化要求（请严格遵循以下规则判断每个片段应保留润色还是删除）】\n自定义要求"))

        system_default = build_segment_system(
            "清晨问候", ctx, source="asr", user_prompt=""
        )
        self.assertNotIn("(laughs)", system_default)
        self.assertNotIn("情绪标签", system_default)
        self.assertIn(DEFAULT_USER_PROMPT_FALLBACK, system_default)

        system_locked = build_segment_system(
            "清晨问候", ctx, source="subtitles", user_prompt="去短句", allow_split=False
        )
        self.assertNotIn("情绪标签", system_locked)
        self.assertIn("只放 1 个字符串", system_locked)

        proof_system = build_proofreading_chunk_system(
            "清晨问候", ctx, user_prompt="自定义要求"
        )
        for prompt_text in (system_asr, proof_system):
            self.assertIn("严禁将舔耳", prompt_text)
            self.assertIn("舔舐的声音", prompt_text)
            self.assertNotIn("[whispering]", prompt_text)
            self.assertNotIn("(laughs)", prompt_text)
            self.assertNotIn("情绪标签", prompt_text)

    def test_anthropic_official_endpoint_adds_ephemeral_cache_control_for_long_system(self):
        long_system = "固定上下文\n" * 400
        official = create_capabilities(
            LLMConfig(provider="anthropic", base_url="https://api.anthropic.com", api_key="k", model="claude-test")
        )
        payload = official.runtime.provider.payload(long_system, '{"index":0,"text":"a"}')
        self.assertEqual(
            payload["system"],
            [{"type": "text", "text": long_system, "cache_control": {"type": "ephemeral"}}],
        )

        proxy = create_capabilities(
            LLMConfig(provider="anthropic", base_url="https://api.deepseek.com/anthropic", api_key="k", model="deepseek-chat")
        )
        proxy_payload = proxy.runtime.provider.payload(long_system, '{"index":0,"text":"a"}')
        self.assertEqual(proxy_payload["system"], long_system)


class SegmentDecisionParsingTests(unittest.TestCase):
    def test_parses_keep_and_normalizes_tags_and_symbols(self):
        decision = parse_segment_decision('```json\n{"action":"keep","sentences":["whispering 你好♡～"]}\n```', 3)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.index, 3)
        self.assertEqual(decision.action, "keep")
        self.assertEqual(decision.sentences, ("[whispering] 你好~",))

    def test_parses_delete_and_aliases(self):
        for raw in (
            '{"action":"delete","reason":"纯喘息语气词"}',
            '{"action":"SKIP","reason":"short"}',
            '{"delete":true,"reason":"noise"}',
        ):
            decision = parse_segment_decision(raw, 1)
            self.assertIsNotNone(decision)
            assert decision is not None
            self.assertEqual(decision.action, "delete")
            self.assertEqual(decision.sentences, ())

    def test_empty_keep_sentences_returns_none_to_trigger_retry(self):
        self.assertIsNone(parse_segment_decision('{"action":"keep","sentences":["♡♡"]}', 0))
        self.assertIsNone(parse_segment_decision('{"action":"keep","sentences":[]}', 0))
        self.assertIsNone(parse_segment_decision("not json", 0))


class SegmentOptimizeServiceAndStageTests(unittest.TestCase):
    def test_identical_system_prefix_across_all_segment_requests(self):
        blocks = [
            VTTBlock(index=0, start_ms=0, end_ms=2000, text="おはようございます"),
            VTTBlock(index=1, start_ms=2000, end_ms=3000, text="んっ…"),
            VTTBlock(index=2, start_ms=3000, end_ms=5000, text="ゆっくりしてね"),
        ]
        fake = FakeHttpx([
            _openai_resp("剧情摘要"),
            _openai_resp('{"action":"keep","sentences":["早上好。"]}'),
            _openai_resp('{"action":"delete","reason":"纯喘息"}'),
            _openai_resp('{"action":"keep","sentences":["好好休息哦。"]}'),
        ])
        with mock.patch.object(llm_runtime, "httpx", fake):
            out, stats = process_asr(blocks, _cfg())

        self.assertEqual(len(fake.calls), 4)
        segment_systems = [call["json"]["messages"][0]["content"] for call in fake.calls[1:]]
        self.assertEqual(len(set(segment_systems)), 1)
        self.assertEqual(
            [call["json"]["messages"][1]["content"] for call in fake.calls[1:]],
            [format_segment_user(b) for b in blocks],
        )
        self.assertEqual([(b.index, b.text, b.source_text) for b in out], [
            (0, "早上好。", "おはようございます"),
            (1, "好好休息哦。", "ゆっくりしてね"),
        ])
        self.assertEqual(stats["kept"], 2)
        self.assertEqual(stats["deleted"], 1)
        self.assertEqual(stats["translated"], 2)

    def test_invalid_response_retries_and_exhausted_raises(self):
        blocks = [VTTBlock(index=0, start_ms=0, end_ms=1000, text="テスト")]
        fake_recover = FakeHttpx([
            _openai_resp('{"action":"keep","sentences":[]}'),
            _openai_resp('{"action":"keep","sentences":["测试。"]}'),
        ])
        with mock.patch.object(llm_runtime, "httpx", fake_recover):
            cap = create_capabilities(LLMConfig(**_cfg(max_retries=1))).segment_optimize
            decisions = asyncio.run(cap.process(blocks, "摘要", user_prompt="保留"))
        self.assertEqual(decisions[0].sentences, ("测试。",))

        fake_fail = FakeHttpx([
            _openai_resp("bad"),
            _openai_resp("still bad"),
        ])
        with mock.patch.object(llm_runtime, "httpx", fake_fail):
            cap = create_capabilities(LLMConfig(**_cfg(max_retries=1))).segment_optimize
            with self.assertRaises(LLMError):
                asyncio.run(cap.process(blocks, "摘要", user_prompt="保留"))

    def test_cache_hits_and_ignores_max_concurrent_but_busts_on_prompt_change(self):
        blocks = [
            VTTBlock(index=0, start_ms=0, end_ms=1000, text="ああ"),
            VTTBlock(index=1, start_ms=1000, end_ms=2000, text="本気だよ"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            fake1 = FakeHttpx([
                _openai_resp('{"action":"delete","reason":"语气词"}'),
                _openai_resp('{"action":"keep","sentences":["我是认真的。"]}'),
            ])
            with mock.patch.object(llm_runtime, "httpx", fake1):
                cap1 = create_capabilities(LLMConfig(**_cfg(max_concurrent=1)), directory).segment_optimize
                res1 = asyncio.run(cap1.process(blocks, "摘要", user_prompt="要求A"))
            self.assertEqual(res1[0].action, "delete")
            self.assertEqual(res1[1].sentences, ("我是认真的。",))
            self.assertEqual(len(fake1.calls), 2)

            # Changing max_concurrent alone should reuse cached decisions with zero HTTP calls.
            fake2 = FakeHttpx([])
            with mock.patch.object(llm_runtime, "httpx", fake2):
                cap2 = create_capabilities(LLMConfig(**_cfg(max_concurrent=8)), directory).segment_optimize
                res2 = asyncio.run(cap2.process(blocks, "摘要", user_prompt="要求A"))
            self.assertEqual(res2, res1)
            self.assertEqual(fake2.calls, [])

            # Changing user_prompt must invalidate cache and re-query.
            fake3 = FakeHttpx([
                _openai_resp('{"action":"keep","sentences":["啊啊。"]}'),
                _openai_resp('{"action":"keep","sentences":["我是认真的。"]}'),
            ])
            with mock.patch.object(llm_runtime, "httpx", fake3):
                cap3 = create_capabilities(LLMConfig(**_cfg(max_concurrent=2)), directory).segment_optimize
                res3 = asyncio.run(cap3.process(blocks, "摘要", user_prompt="要求B"))
            self.assertEqual(res3[0].action, "keep")
            self.assertEqual(len(fake3.calls), 2)

    def test_deleted_segments_removed_in_preserve_source_timeline_and_subtitles_only_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "source.wav"
            audio.write_bytes(b"fake audio")
            vtt = root / "source.vtt"
            vtt.write_text(
                "WEBVTT\n\n"
                "1\n00:00:00.000 --> 00:00:01.000\n嗯…\n\n"
                "2\n00:00:01.000 --> 00:00:03.000\n今天辛苦了。\n",
                encoding="utf-8",
            )
            out_dir = root / "work"
            fake = FakeHttpx([
                _openai_resp("日常安慰"),
                _openai_resp('{"action":"delete","reason":"纯语气词"}'),
                _openai_resp('{"action":"keep","sentences":["今天也辛苦你啦。"]}'),
            ])
            with mock.patch.object(llm_runtime, "httpx", fake):
                result = run_pipeline(
                    str(audio),
                    str(vtt),
                    str(out_dir),
                    tts_backend="subtitles-only",
                    llm_kwargs=_cfg(),
                    artifacts_dir=str(out_dir),
                )
            final_content = read_text(result["final_vtt"])
            self.assertNotIn("嗯…", final_content)
            self.assertIn("今天也辛苦你啦。", final_content)

            audit_path = out_dir / "llm_subtitles" / "decisions.json"
            audit = json.loads(read_text(audit_path))
            self.assertEqual(audit["keptCount"], 1)
            self.assertEqual(audit["deletedCount"], 1)
            self.assertEqual(audit["records"][0]["action"], "delete")
            self.assertEqual(audit["records"][1]["action"], "keep")

    def test_preserve_source_timeline_omits_deleted_asr_blocks(self):
        blocks = [
            VTTBlock(index=0, start_ms=0, end_ms=1000, text="あー"),
            VTTBlock(index=1, start_ms=1000, end_ms=3000, text="おやすみ"),
        ]
        fake = FakeHttpx([
            _openai_resp("晚安"),
            _openai_resp('{"action":"delete","reason":"语气词"}'),
            _openai_resp('{"action":"keep","sentences":["晚安。"]}'),
        ])
        with mock.patch.object(llm_runtime, "httpx", fake):
            out, stats = process_asr(blocks, _cfg(), preserve_source_timeline=True)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].text, "晚安。")
        self.assertEqual(out[0].source_text, "おやすみ")
        self.assertEqual(out[0].start_ms, 1000)
        self.assertEqual(out[0].end_ms, 3000)
        self.assertEqual(stats["deleted"], 1)

    def test_cli_translation_prompt_flag_overrides_llm_kwargs_standalone(self):
        import main as cli_main
        from io import StringIO
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "source.wav"
            audio.write_bytes(b"fake")
            vtt = root / "source.vtt"
            vtt.write_text("WEBVTT\n", encoding="utf-8")
            llm_json = json.dumps({
                "provider": "openai",
                "api_key": "sk-test",
                "model": "gpt-test",
            })
            with mock.patch.dict(os.environ), mock.patch(
                "sys.argv",
                [
                    "main.py",
                    str(audio),
                    str(vtt),
                    "--tts-backend",
                    "subtitles-only",
                    "--llm-kwargs",
                    llm_json,
                    "--translation-prompt",
                    "CLI 独立提示词",
                ],
            ), mock.patch(
                "main.run_pipeline",
                return_value={"final_vtt": "final.vtt", "log_path": "run.log", "run_result": "ok"},
            ) as mocked_pipeline, redirect_stdout(StringIO()):
                cli_main.main()
            self.assertEqual(
                mocked_pipeline.call_args.kwargs["llm_kwargs"]["translation_prompt"],
                "CLI 独立提示词",
            )


if __name__ == "__main__":
    unittest.main()
