"""Unit tests for stateless subtitle LLM operations."""
from __future__ import annotations

import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from modules.llm.contracts import RestructureOperation, RestructurePlan
from modules.subtitle_processing.atomic import run_subtitle_llm_payload


class _FakeEditor:
    def __init__(self, *, fail_summary: bool = False):
        self.fail_summary = fail_summary

    async def optimize_from_japanese(self, block, japanese: str) -> str:
        return f"译:{japanese}"

    async def optimize_chinese_text(self, block, chinese: str) -> str:
        return f"润:{chinese}"

    async def optimize_japanese_text(self, block, japanese: str) -> str:
        return f"日:{japanese}"

    async def summarize(self, rows) -> str:
        if self.fail_summary:
            raise RuntimeError("summary down")
        return f"共{len(rows)}段剧情"

    async def restructure(self, rows, summary: str, instruction: str) -> RestructurePlan:
        return RestructurePlan(
            operations=(RestructureOperation("merge", (rows[0].index, rows[1].index), f"{summary}:{instruction}"),),
            rejected=("保留原句",),
        )


class AtomicSubtitleLlmTests(unittest.TestCase):
    def test_optimize_item_and_optimize_items_modes(self):
        cfg = {"llmProvider": "openai", "llmModel": "gpt-4o-mini", "llmApiKey": "k"}
        res_item = run_subtitle_llm_payload(
            {
                "action": "optimize-item",
                "mode": "auto",
                "config": cfg,
                "item": {"index": 5, "text": "旧", "japanese": "おはよう"},
            },
            editor_factory=lambda _: _FakeEditor(),
        )
        self.assertEqual(res_item, {"success": True, "item": {"index": 5, "text": "译:おはよう", "japanese": "おはよう"}})

        res_items = run_subtitle_llm_payload(
            {
                "action": "optimize-items",
                "mode": "chinese",
                "config": cfg,
                "items": [{"index": 1, "text": "一句", "japanese": ""}],
            },
            editor_factory=lambda _: _FakeEditor(),
        )
        self.assertEqual(res_items, {"success": True, "items": [{"index": 1, "text": "润:一句", "japanese": ""}]})

    def test_summarize_degrades_gracefully_and_restructure_returns_operations(self):
        cfg = {"llmProvider": "openai", "llmModel": "gpt-4o-mini", "llmApiKey": "k"}
        items = [
            {"index": 1, "text": "甲", "sourceText": "A", "startMs": 0, "endMs": 1000},
            {"index": 2, "text": "乙", "sourceText": "B", "startMs": 1000, "endMs": 2000},
        ]
        summary_ok = run_subtitle_llm_payload(
            {"action": "summarize", "config": cfg, "items": items},
            editor_factory=lambda _: _FakeEditor(),
        )
        self.assertEqual(summary_ok, {"success": True, "summary": "共2段剧情", "summaryError": None})

        summary_degraded = run_subtitle_llm_payload(
            {"action": "summarize", "config": cfg, "items": items},
            editor_factory=lambda _: _FakeEditor(fail_summary=True),
        )
        self.assertTrue(summary_degraded["success"])
        self.assertEqual(summary_degraded["summary"], "")
        self.assertIsNotNone(summary_degraded["summaryError"])

        plan = run_subtitle_llm_payload(
            {
                "action": "restructure",
                "config": cfg,
                "items": items,
                "summary": "摘要",
                "instruction": "合顺",
            },
            editor_factory=lambda _: _FakeEditor(),
        )
        self.assertEqual(
            plan,
            {
                "success": True,
                "operations": [{"kind": "merge", "indices": [1, 2], "text": "摘要:合顺"}],
                "rejected": ["保留原句"],
            },
        )

    def test_cli_subtitle_llm_handles_errors_as_json(self):
        import main

        stdout = StringIO()
        stdin = StringIO(json.dumps({"action": "unknown", "config": {"llmProvider": "openai", "llmModel": "m", "llmApiKey": "k"}}))
        with (
            patch.dict(os.environ),
            patch.object(sys, "argv", ["main.py", "--subtitle-llm"]),
            patch.object(sys, "stdin", stdin),
            redirect_stdout(stdout),
        ):
            main.main()
        parsed = json.loads(stdout.getvalue().strip())
        self.assertFalse(parsed["success"])
        self.assertIn("error", parsed)


if __name__ == "__main__":
    unittest.main()
