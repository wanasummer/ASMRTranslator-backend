"""Unit tests for deterministic non-JIS Simplified Chinese ASR guard."""
from __future__ import annotations

import unittest

from modules.asr.language_guard import (
    NonJisSimplifiedAsrGuard,
    find_non_jis_simplified_hanzi,
    has_cjk_hanzi,
)


class AsrLanguageGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = NonJisSimplifiedAsrGuard()

    def test_has_cjk_hanzi(self) -> None:
        self.assertFalse(has_cjk_hanzi(""))
        self.assertFalse(has_cjk_hanzi("…じゃあ、ベッドいこうか。"))
        self.assertFalse(has_cjk_hanzi("あー、きもちいい"))
        self.assertTrue(has_cjk_hanzi("…じゃあ、ベッド行こうか。"))
        self.assertTrue(has_cjk_hanzi("大丈夫？"))
        self.assertTrue(has_cjk_hanzi("耳を舐める"))

    def test_japanese_asmr_kanji_are_not_flagged(self) -> None:
        samples = [
            "舐喘囁咥頬濡悶蕩凛大丈夫無理先輩本当旦那様",
            "愛聴声時間気話一生懸命意味不明了解",
            "耳元で囁いてあげるね。大丈夫？痛くない？",
            "頬が熱いよ、濡れてきちゃった…",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(find_non_jis_simplified_hanzi(text), ())
                res = self.guard.check(text)
                self.assertFalse(res.flagged)
                self.assertEqual(res.offending_chars, ())

    def test_simplified_chinese_hallucinations_are_flagged(self) -> None:
        samples = [
            ("谢谢观看", ("谢", "观")),
            ("请不吝点赞订阅转发", ("请", "赞", "订", "阅", "转", "发")),
            ("这是什么声音", ("这",)),
            ("欢迎收看本期视频", ("欢", "视", "频")),
            ("じゃあ、谢谢", ("谢",)),
        ]
        for text, expected_subset in samples:
            with self.subTest(text=text):
                res = self.guard.check(text)
                self.assertTrue(res.flagged)
                self.assertEqual(res.reason, "non_jis_simplified_hanzi")
                for ch in expected_subset:
                    self.assertIn(ch, res.offending_chars)

    def test_deduplicates_offending_chars_in_first_seen_order(self) -> None:
        self.assertEqual(find_non_jis_simplified_hanzi("谢谢观谢观"), ("谢", "观"))


if __name__ == "__main__":
    unittest.main()
