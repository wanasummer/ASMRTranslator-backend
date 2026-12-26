"""Tests for ASR provider availability discovery and consumer routing."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from modules.asr import (
    ASRAdapter,
    ASRProviderInfo,
    ASRProviderSpec,
    check_asr_connection,
    get_asr_provider,
    list_available_asr_providers,
    register_asr_provider,
    supports_asr_boost,
)
from modules.asr.consumer import _PROVIDER_REGISTRY


class _DummyASRAdapter(ASRAdapter):
    @property
    def name(self) -> str:
        return "custom-test-asr"

    @property
    def timeout(self) -> float:
        return 10.0

    async def transcribe(self, audio_path: str, language=None, timestamps=True, client=None):
        raise NotImplementedError


class ASRProviderConsumerTests(unittest.IsolatedAsyncioTestCase):
    def test_discovery_evaluates_config_and_installed_plugins_independently_of_connectivity(self):
        providers = {
            item.id: item
            for item in list_available_asr_providers(config={}, plugins=[])
        }
        self.assertEqual(set(providers), {
            "fish-asr",
            "qwen-audio-3.1-asr-flash",
            "fun-asr",
            "mimo-asr",
            "deepseek-asr",
            "common-asr",
            "moss-transcribe-diarize",
        })
        self.assertTrue(all(not item.available for item in providers.values()))
        self.assertIn("Fish ASR API Key 未配置", providers["fish-asr"].missing_requirements)

        configured = {
            item.id: item
            for item in list_available_asr_providers(
                config={
                    "asr_api_key": "fish-key",
                    "qwen_asr_api_key": "qwen-key",
                    "qwen_asr_workspace_id": "",
                    "mimo_asr_api_key": "mimo-key",
                    "deepseek_asr_api_key": "ds-key",
                    "asr_base_url": "http://127.0.0.1",
                    "asr_port": 8000,
                },
                plugins=[
                    {"id": "custom-asr", "apiVersion": "common-asr/1", "discoveryError": None},
                    {"id": "moss", "apiVersion": "moss-transcribe-diarize/1", "discoveryError": "broken"},
                ],
            )
        }
        self.assertTrue(configured["fish-asr"].available)
        self.assertEqual(configured["fish-asr"].config_source, "config")
        self.assertFalse(configured["qwen-audio-3.1-asr-flash"].available)
        self.assertIn("百炼 Workspace ID 未配置", configured["qwen-audio-3.1-asr-flash"].missing_requirements)
        self.assertTrue(configured["fun-asr"].available)
        self.assertTrue(configured["mimo-asr"].available)
        self.assertTrue(configured["deepseek-asr"].available)
        self.assertTrue(configured["common-asr"].available)
        self.assertEqual(configured["common-asr"].config_source, "plugin")
        self.assertFalse(configured["moss-transcribe-diarize"].available)

    def test_discovery_without_arguments_does_not_scan_desktop_files(self):
        providers = {
            item.id: item
            for item in list_available_asr_providers()
        }
        self.assertTrue(all(not item.available for item in providers.values()))

    def test_custom_asr_provider_registration_and_boost_query(self):
        called = AsyncMock()
        spec = ASRProviderSpec(
            id="custom-test-asr",
            label="Custom Test ASR",
            kind="online",
            adapter_cls=_DummyASRAdapter,
            requires_verification=True,
            supports_asr_boost=True,
            evaluate_availability=lambda cfg, _plg: (bool(cfg.get("token")), "config" if cfg.get("token") else "none", []),
            check_connection=called,
        )
        try:
            register_asr_provider(spec)
            self.assertIs(get_asr_provider("custom-test-asr"), spec)
            self.assertTrue(supports_asr_boost("custom-test-asr"))
            found = {item.id: item for item in list_available_asr_providers({"token": "ok"}, [])}
            self.assertIsInstance(found["custom-test-asr"], ASRProviderInfo)
            self.assertTrue(found["custom-test-asr"].available)
        finally:
            _PROVIDER_REGISTRY.pop("custom-test-asr", None)

        self.assertFalse(supports_asr_boost("moss-transcribe-diarize"))
        self.assertTrue(supports_asr_boost("fish-asr"))

    async def test_check_asr_connection_routes_via_registered_spec(self):
        probe = AsyncMock()
        spec = ASRProviderSpec(
            id="custom-probe-asr",
            label="Custom Probe ASR",
            kind="online",
            adapter_cls=_DummyASRAdapter,
            evaluate_availability=lambda _c, _p: (True, "config", []),
            check_connection=probe,
        )
        try:
            register_asr_provider(spec)
            await check_asr_connection({"asrEngine": "custom-probe-asr"})
            probe.assert_awaited_once()
        finally:
            _PROVIDER_REGISTRY.pop("custom-probe-asr", None)

    def test_cli_capabilities_outputs_registered_engines_json(self):
        import main as app_main

        stdout = io.StringIO()
        with patch.object(sys, "argv", ["main.py", "--capabilities"]), \
             contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as exited:
                app_main.main()
        self.assertEqual(exited.exception.code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["contractVersion"], 1)
        asr_ids = {entry["id"] for entry in payload["asr"]}
        self.assertIn("fish-asr", asr_ids)
        self.assertIn("moss-transcribe-diarize", asr_ids)
        self.assertIn("fsmn-vad", payload["vad"])
        self.assertIn("asmr-vad", payload["vad"])
        self.assertIn("joint-vad", payload["detect"])
        self.assertIn("segment_optimize", payload["llm"])


if __name__ == "__main__":
    unittest.main()
