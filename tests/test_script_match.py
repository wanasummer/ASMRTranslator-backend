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

    def process(self, lines, *, fail_open=True):
        proof = Proofreading(
            transcripts={11: {"fish": "はい", "mimo": "ハイ"}},
            lines=lines,
            fail_open=fail_open,
        )
        return asyncio.run(self.caps.segment_optimize.process([self.row], "概览", proof=proof))

    def test_no_match_never_invents_script_text(self):
        self.runtime.complete.return_value = (
            '{"items":[{"index":11,"action":"keep","sentences":["好的"],"scriptLine":null}]}'
        )
        decisions = self.process(("先生",))
        self.assertEqual(decisions[11].sentences, ("好的",))
        self.assertEqual(decisions[11].script_line, "")
        self.runtime.complete.assert_awaited_once()
        payload = json.loads(self.runtime.complete.await_args.args[1])
        self.assertEqual(payload["scriptCandidates"], {"1": "先生"})

    def test_invalid_or_unoffered_line_is_not_used(self):
        for response in (
            '{"items":[{"index":11,"action":"keep","sentences":["好的"],"scriptLine":2}]}',
            '{"items":[{"index":11,"action":"keep","sentences":["好的"],"scriptLine":true}]}',
        ):
            self.runtime.complete.return_value = response
            decisions = self.process(("はい",))
            self.assertEqual(decisions[11].sentences, ("好的",))
            self.assertEqual(decisions[11].script_line, "")

        self.runtime.complete.return_value = "编造的台词"
        degraded = self.process(("はい",), fail_open=True)
        self.assertTrue(degraded[11].degraded)
        self.assertEqual(degraded[11].sentences, ())

        with self.assertRaises(LLMError):
            self.process(("はい",), fail_open=False)

    def test_track_can_start_late_in_long_document(self):
        lines = ("一つ前のトラック",) * 1200 + ("ただいま帰りました。",)
        row = VTTBlock(0, 0, 2000, "ただいま帰りました")
        proof = Proofreading(transcripts={}, lines=lines)
        self.runtime.complete.return_value = (
            '{"items":[{"index":0,"action":"keep","sentences":["我回来了。"],"scriptLine":1201}]}'
        )
        decisions = asyncio.run(self.caps.segment_optimize.process([row], "概览", proof=proof))
        self.runtime.complete.assert_awaited_once()
        payload = json.loads(self.runtime.complete.await_args.args[1])
        self.assertEqual(payload["scriptCandidates"]["1201"], lines[-1])
        self.assertEqual(decisions[0].script_line, lines[-1])

    def test_multi_asr_without_script_skips_matching(self):
        self.runtime.complete.return_value = '{"items":[{"index":11,"action":"keep","sentences":["好的"]}]}'
        self.process(())
        self.runtime.complete.assert_awaited_once()
        payload = json.loads(self.runtime.complete.await_args.args[1])
        self.assertNotIn("scriptCandidates", payload)
        self.assertEqual(payload["items"][0]["asr"], {"fish": "はい", "mimo": "ハイ"})
