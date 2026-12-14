"""Tests for TTS provider availability discovery and consumer routing."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest
from unittest.mock import patch

from modules.tts import (
    TTSProviderInfo,
    get_default_voice_map,
    get_tts_cli_choices,
    get_tts_concurrency_cap,
    list_available_tts_providers,
    prepare_text_for_adapter,
    resolve_tts_model_from_config,
)
from modules.tts.fish_audio_adapter import FishAudioTTSAdapter
from modules.tts.minimax_tts_adapter import MiniMaxTTSAdapter


class TTSProviderConsumerTests(unittest.TestCase):
    def test_builtins_always_available_and_paid_or_plugins_reflect_config(self):
        providers = {
            item.id: item
            for item in list_available_tts_providers(config={}, plugins=[])
        }
        self.assertEqual(
            list(providers.keys()),
            ["subtitles-only", "edge-tts", "mimo-tts", "fish-audio", "minimax-tts", "common-tts"],
        )
        self.assertTrue(providers["subtitles-only"].available)
        self.assertFalse(providers["subtitles-only"].requires_verification)
        self.assertTrue(providers["edge-tts"].available)
        self.assertEqual(providers["edge-tts"].config_source, "builtin")
        self.assertFalse(providers["edge-tts"].requires_verification)

        self.assertFalse(providers["fish-audio"].available)
        self.assertTrue(providers["fish-audio"].requires_verification)
        self.assertFalse(providers["common-tts"].available)

        with_config = {
            item.id: item
            for item in list_available_tts_providers(
                config={"fish_api_key": "fish-key", "mimo_api_key": "mimo-key"},
                plugins=[{"id": "voice-plugin", "apiVersion": "common-tts/1", "discoveryError": None}],
            )
        }
        self.assertIsInstance(with_config["fish-audio"], TTSProviderInfo)
        self.assertTrue(with_config["fish-audio"].available)
        self.assertEqual(with_config["fish-audio"].config_source, "config")
        self.assertTrue(with_config["mimo-tts"].available)
        self.assertFalse(with_config["minimax-tts"].available)
        self.assertTrue(with_config["common-tts"].available)
        self.assertEqual(with_config["common-tts"].config_source, "plugin")

    def test_consumer_defaults_caps_and_model_resolution(self):
        self.assertEqual(get_default_voice_map("edge-tts")["default"], "zh-CN-XiaoxiaoNeural")
        self.assertEqual(get_default_voice_map("mimo-tts")["default"], "mimo_default")
        self.assertEqual(get_tts_concurrency_cap("minimax-tts"), 8)
        self.assertEqual(get_tts_concurrency_cap("fish-audio"), 6)
        self.assertIsNone(get_tts_concurrency_cap("nonexistent-tts"))
        self.assertEqual(
            resolve_tts_model_from_config("minimax-tts", {"minimaxModel": "speech-02-hd"}),
            "speech-02-hd",
        )
        self.assertEqual(
            resolve_tts_model_from_config("fish-audio", {"fishModel": "s2.1-pro"}),
            "s2.1-pro",
        )
        self.assertEqual(
            get_tts_cli_choices(),
            ["subtitles-only", "edge-tts", "mimo-tts", "fish-audio", "minimax-tts", "common-tts"],
        )

    def test_real_adapters_own_prepare_text_policy(self):
        fish = FishAudioTTSAdapter(api_key="k")
        mm28 = MiniMaxTTSAdapter(api_key="k", model="speech-2.8-hd")
        mm26 = MiniMaxTTSAdapter(api_key="k", model="speech-2.6-hd")
        self.assertEqual(prepare_text_for_adapter(fish, "[whispering] 你好"), "[whispering] 你好")
        self.assertEqual(prepare_text_for_adapter(mm28, "[whispering] 哈哈哈(laughs)"), "哈哈哈(laughs)")
        self.assertEqual(prepare_text_for_adapter(mm26, "[whispering] 哈哈哈(laughs)"), "哈哈哈")

    def test_cli_list_tts_providers_outputs_valid_json(self):
        import main as app_main

        stdout = io.StringIO()
        payload = json.dumps({
            "config": {"minimaxApiKey": "mm-key"},
            "plugins": [],
        })
        with patch.dict(os.environ), \
             patch.object(sys, "argv", ["main.py", "--list-tts-providers"]), \
             patch.object(sys, "stdin", io.StringIO(payload)), \
             patch.object(sys.stdin, "isatty", return_value=False, create=True), \
             contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as exited:
                app_main.main()
        self.assertEqual(exited.exception.code, 0)
        items = {entry["id"]: entry for entry in json.loads(stdout.getvalue())}
        self.assertTrue(items["edge-tts"]["available"])
        self.assertTrue(items["minimax-tts"]["available"])
        self.assertFalse(items["fish-audio"]["available"])


if __name__ == "__main__":
    unittest.main()
