"""Core end-to-end packaged sidecar tests covering >90% of real user workflows."""

from __future__ import annotations

import json
from pathlib import Path

from modules.storage import contains
from .harness import PackagedSidecarTestCase, RecordedRequest


class PackagedWorkflowTests(PackagedSidecarTestCase):
    def test_native_vad_and_japanese_mecab_runtimes_in_clean_room(self) -> None:
        for flag in ("--check-vad-runtime", "--check-japanese-runtime"):
            res = self.run_sidecar([flag], inject_env=False)
            payload = json.loads(res.stdout.strip())
            self.assertTrue(payload.get("available"), f"{flag} unavailable: {payload}")

    def test_preflight_protocol_and_custom_stub_route_extensibility(self) -> None:
        config = {
            "llm_provider": "openai",
            "llm_base_url": f"{self.stub.base_url}/v1",
            "llm_api_key": "cleanroom-llm-key",
            "llm_model": "gpt-4o-mini",
            "asr_engine": "common-asr",
            "asr_base_url": f"{self.stub.base_url}/asr",
            "asr_port": self.stub.port,
            "tts_backend": "common-tts",
            "common_tts_manifest": self.common_tts_manifest(),
            "common_tts_base_url": f"{self.stub.base_url}/tts",
            "common_tts_api_key": "cleanroom-tts-key",
            "common_tts_parameters": {},
        }
        for service in ("llm", "asr", "tts"):
            res = self.run_sidecar(
                ["--preflight"],
                stdin={"service": service, "config": config},
                inject_env=True,
            )
            payload = json.loads(res.stdout.strip())
            self.assertTrue(payload.get("success"), f"Preflight {service} failed: {payload}")

        # Verify custom route override works for future feature tests
        def custom_asr_health(_req: RecordedRequest):
            return 503, {}, {"status": "busy", "ready": False}

        self.stub.add_route("GET", "/asr/health", custom_asr_health)
        res = self.run_sidecar(
            ["--preflight"],
            stdin={"service": "asr", "config": config},
            inject_env=True,
        )
        payload = json.loads(res.stdout.strip())
        self.assertFalse(payload.get("success"))

    def test_subtitle_tts_segments_and_stateless_sidecar_protocols(self) -> None:
        fixture = self.create_user_project()
        out_dir = fixture.project_dir / "generated" / "assets" / "01導入_A"

        # 1. Main pipeline produces v2 tts-segments handoff (audio mixdown/HQ/ID3 live in Rust)
        #    Run with inject_env=False so PATH only has System32 and ASMR_FFMPEG_DIR is unset.
        cache_dir = self.temp_root / "pipeline_cache"
        res = self.run_sidecar(
            [
                str(fixture.source_mp3),
                str(fixture.source_lrc),
                "--output",
                str(out_dir),
                "--cache-dir",
                str(cache_dir),
                "--llm-kwargs",
                json.dumps(self.llm_kwargs(), ensure_ascii=False),
                "--tts-backend",
                "common-tts",
                "--tts-backend-kwargs-stdin",
            ],
            stdin=self.common_tts_kwargs(),
            inject_env=False,
        )
        result = self.extract_pipeline_result(res.stdout)
        self.assertTrue(result.get("success"))
        self.assertEqual(result.get("contractVersion"), 2)
        self.assertEqual(result.get("outputMode"), "tts-segments")

        # Zero SQLite created by the standalone Python sidecar.
        self.assertFalse((fixture.project_dir / "generated" / "project.sqlite3").exists())
        self.assertGreater(len(result.get("blocks") or []), 0)
        self.assertFalse((out_dir / "output.mp3").exists())
        self.assertFalse((out_dir / "output.wav").exists())
        self.assertTrue(cache_dir.is_dir())

        segments = result.get("segments") or []
        self.assertGreater(len(segments), 0)
        for seg in segments:
            if not seg.get("skipTts"):
                tts_file = seg.get("ttsFile")
                self.assertTrue(tts_file and Path(tts_file).is_file(), f"Missing TTS file: {seg}")

        # 2. Stateless Atomic Sidecar Protocols (--synthesize-segment & --subtitle-llm)
        seg_res = self.run_sidecar(
            ["--synthesize-segment"],
            stdin={
                "text": "单独重生成的测试台词",
                "speaker": "遥",
                "ttsBackend": "common-tts",
                "rate": "+0%",
                "pitch": "+0Hz",
                "ttsKwargs": self.common_tts_kwargs(),
                "outputDir": str(out_dir / "arrangement" / "audio"),
                "referenceContext": {"workDir": str(out_dir), "index": 0},
            },
            inject_env=True,
        )
        seg_payload = json.loads(seg_res.stdout.strip())
        self.assertTrue(seg_payload.get("success"), seg_payload)
        synthesized_path = out_dir / "arrangement" / "audio"
        self.assertTrue(seg_payload.get("path", "").startswith(str(synthesized_path)))

        opt_res = self.run_sidecar(
            ["--subtitle-llm"],
            stdin={
                "action": "optimize-item",
                "mode": "translate",
                "config": self.llm_kwargs(),
                "item": {"index": 0, "text": "旧文本", "japanese": "先輩、帰りましょう"},
            },
            inject_env=True,
        )
        opt_payload = json.loads(opt_res.stdout.strip())
        self.assertTrue(opt_payload.get("success"), opt_payload)
        self.assertTrue(opt_payload["item"]["text"].strip())

        sum_res = self.run_sidecar(
            ["--subtitle-llm"],
            stdin={
                "action": "summarize",
                "config": self.llm_kwargs(),
                "items": [
                    {
                        "index": 0,
                        "text": "前辈，我们一起回家吧",
                        "sourceText": "先輩、帰りましょう",
                        "startMs": 0,
                        "endMs": 2000,
                    }
                ],
            },
            inject_env=True,
        )
        sum_payload = json.loads(sum_res.stdout.strip())
        self.assertTrue(sum_payload.get("success"), sum_payload)
        self.assertIn("剧情摘要", sum_payload.get("summary", ""))

    def test_no_subtitle_native_vad_asr_produces_tts_segments(self) -> None:
        fixture = self.create_user_project()
        out_dir = fixture.project_dir / "generated" / "assets" / "01導入_B"

        res = self.run_sidecar(
            [
                str(fixture.source_mp3),
                "--output",
                str(out_dir),
                "--asr-backend",
                "common-asr",
                "--asr-kwargs",
                json.dumps({"endpoint": f"{self.stub.base_url}/asr", "output_language": "ja"}),
                "--llm-kwargs",
                json.dumps(self.llm_kwargs(), ensure_ascii=False),
                "--tts-backend",
                "common-tts",
                "--tts-backend-kwargs-stdin",
            ],
            stdin=self.common_tts_kwargs(),
            inject_env=True,
        )
        result = self.extract_pipeline_result(res.stdout)
        self.assertTrue(result.get("success"))
        self.assertEqual(result.get("contractVersion"), 2)
        self.assertEqual(result.get("outputMode"), "tts-segments")
        self.assertTrue(any(r.path == "/asr/job" for r in self.stub.requests))

    def test_cli_help_lists_deepseek_asr_backend(self) -> None:
        res = self.run_sidecar(["--help"], inject_env=False)
        self.assertIn("deepseek-asr", res.stdout)


if __name__ == "__main__":
    unittest.main()
