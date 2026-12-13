import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modules.asr.references import parse_references
from modules.llm.runtime import LLMRuntime
from modules.pipeline import run_pipeline
from modules.storage import read_json, read_text
from modules.vad.models import SpeechRegion
from modules.vtt_parser import VTTBlock


class ReferenceTests(unittest.TestCase):
    def test_rejects_duplicate_invalid_or_non_japanese_references(self):
        for items in [[{"backend": "fish-asr"}], [{"backend": "unknown"}],
                      [{"backend": "mimo-asr", "kwargs": {"language": "zh"}}], {}]:
            with self.assertRaises(ValueError):
                parse_references(items, "fish-asr")

    def test_script_and_secondary_use_primary_intervals_and_cached_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "audio.wav"
            source.write_bytes(b"audio")
            script = Path(tmp) / "台本.md"
            script.write_text("おかえり。\nおやすみ。", encoding="utf-8")
            output = Path(tmp) / "generated" / "assets" / "a"
            blocks = [VTTBlock(0, 130, 1200, "おかえり"), VTTBlock(1, 1250, 2200, "お休み")]
            config = dict(tts_backend="subtitles-only", asr_kwargs={"api_key": "key"},
                          asr_references=[{"backend": "mimo-asr", "kwargs": {"api_key": "other"}}],
                          script_path=str(script), asr_max_concurrent=1,
                          llm_kwargs={"provider": "openai", "api_key": "test", "model": "test",
                                      "translation_prompt": "使用口语", "max_retries": 0})
            with patch("modules.pipeline._run_vad_stage", return_value=[SpeechRegion(0, 3)]), \
                    patch("modules.asr_engine.transcribe_slices", return_value=blocks) as primary, \
                    patch("modules.asr.references.recognize_segment_payload", side_effect=[
                        {"language": "ja", "text": "お帰り"}, {"language": "ja", "text": "おやすみ"}
                    ]) as secondary, \
                    patch.object(LLMRuntime, "_post_uncached", side_effect=[
                        "睡前问候", '{"line":1}', '{"action":"keep","sentences":["欢迎","回来。"]}',
                        '{"line":2}', '{"action":"keep","sentences":["晚安。"]}',
                    ]) as complete:
                for _ in range(2):
                    result = run_pipeline(str(source), "", str(output), **config)
                    self.assertIn("欢迎回来。", read_text(result["final_vtt"]))
                primary.assert_called_once()
                self.assertEqual(complete.await_count, 5)
                self.assertEqual([(c.args[0]["start_ms"], c.args[0]["end_ms"]) for c in secondary.call_args_list],
                                 [(130, 1200), (1250, 2200)])
                _, first, translation, second, _ = complete.await_args_list
                self.assertEqual(json.loads(first.args[1])["后文日语"], ["お休み"])
                self.assertEqual(json.loads(second.args[1])["前文中文"], ["欢迎回来。"])
                self.assertIn("睡前问候", translation.args[0])
                self.assertIn("使用口语", translation.args[0])
                self.assertNotEqual(first.args[0], translation.args[0])
                user = json.loads(translation.args[1])
                self.assertEqual(user["asr"], {"fish-asr": "おかえり", "mimo-asr": "お帰り"})
                self.assertEqual(user["scriptLine"], "おかえり。")
                audit = read_json(output / "llm_subtitles/decisions.json")["records"]
                self.assertEqual(audit[1]["scriptLine"], "おやすみ。")
                self.assertEqual(audit[0]["sentences"], ["欢迎回来。"])

    def test_proofreading_requires_japanese_translation(self):
        with self.assertRaisesRegex(ValueError, "自动翻译"):
            run_pipeline("audio", "", "unused", script_path="script.txt")
        with self.assertRaisesRegex(ValueError, "无字幕"):
            run_pipeline("audio", "bound.srt", "unused", script_path="script.txt")
