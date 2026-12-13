import asyncio
import json
import unittest
from unittest.mock import AsyncMock, Mock

from modules.error import LLMError
from modules.llm import LLMConfig
from modules.llm.contracts import Proofreading
from modules.llm.factory import create_capabilities
from modules.vtt_parser import VTTBlock


class ScriptMatchTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Mock(cache=None)
        self.runtime.complete = AsyncMock()
        self.caps = create_capabilities(LLMConfig(max_retries=0), runtime=self.runtime)
        self.row = VTTBlock(11, 50, 800, "はい")

    def process(self, lines):
        proof = Proofreading({11: {"fish": "はい", "mimo": "ハイ"}}, lines, self.caps.script_match)
        return asyncio.run(self.caps.segment_optimize.process([self.row], "概览", proof=proof))

    def test_no_match_never_invents_script_text(self):
        self.runtime.complete.side_effect = ['{"line": null}', '{"action":"keep","sentences":["好的"]}']
        self.assertEqual(self.process(("先生",))[11].sentences, ("好的",))
        self.assertIsNone(json.loads(self.runtime.complete.await_args.args[1])["scriptLine"])

    def test_invalid_or_unoffered_line_is_not_used(self):
        for response in ['{"line": 2}', '{"line": true}', "编造的台词"]:
            self.runtime.complete.return_value = response
            with self.assertRaises(LLMError):
                self.process(("はい",))

    def test_track_can_start_late_in_long_document(self):
        lines = ("一つ前のトラック",) * 1200 + ("ただいま帰りました。",)
        self.runtime.complete.return_value = '```json\n{"line":1201}\n```'
        match = asyncio.run(self.caps.script_match.match(
            lines, [], {"fish": "ただいま帰りました"}, [], 0, 20, None))
        self.assertEqual(match, 1200)

    def test_multi_asr_without_script_skips_matching(self):
        self.runtime.complete.return_value = '{"action":"keep","sentences":["好的"]}'
        self.process(())
        self.runtime.complete.assert_awaited_once()
        self.assertEqual(json.loads(self.runtime.complete.await_args.args[1])["asr"],
                         {"fish": "はい", "mimo": "ハイ"})
