import io
import json
import wave
from zipfile import ZipFile

from modules.storage import read_json
from .harness import PackagedSidecarTestCase, _extract_multipart_field


class PackagedScriptTests(PackagedSidecarTestCase):
    def test_two_recognizers_and_script_match_through_cli(self):
        fixture = self.create_user_project()
        output = fixture.project_dir / "generated" / "assets" / "台本校对"
        script = self.temp_root / "台本.txt"
        script.write_text("先輩、帰りましょう。", encoding="utf-8")

        def moss(req):
            request_id = _extract_multipart_field(req.body.decode(errors="ignore"), "request_id")
            with wave.open(io.BytesIO(req.body[req.body.index(b"RIFF"):])) as audio:
                duration = round(audio.getnframes() * 1000 / audio.getframerate())
            return 200, {}, {
                "service": "moss-transcribe-diarize", "api_version": "moss-transcribe-diarize/1",
                "duration_ms": duration, "request_id": request_id, "timeline_source": "model",
                "language": "ja", "blocks": [{"index": 1, "start_ms": 0, "end_ms": duration,
                                                "text": "先輩、帰ろう。", "speaker": "S01"}],
            }

        def chat(req):
            usr = json.loads(req.body)["messages"][-1]["content"]
            if usr.startswith("{"):
                payload = json.loads(usr)
                if isinstance(payload, dict) and "scriptCandidates" in payload and "items" in payload:
                    return 200, {}, {"choices": [{"message": {"content": json.dumps({
                        "items": [
                            {
                                "index": item["index"],
                                "action": "keep",
                                "sentences": ["前辈，一起回家吧。"],
                                "scriptLine": 1,
                            }
                            for item in payload["items"]
                        ]
                    }, ensure_ascii=False)}}]}
            return self.stub._default_route(req)

        self.stub.add_route("POST", "/transcribe", moss)
        self.stub.add_route("POST", "/v1/chat/completions", chat)
        refs = [{"backend": "moss-transcribe-diarize", "kwargs": {"endpoint": self.stub.base_url}}]
        self.run_sidecar([
            str(fixture.source_mp3), "--output", str(output), "--tts-backend", "subtitles-only",
            "--cache-dir", str(self.temp_root / "script_cache"),
            "--artifacts-dir", str(output),
            "--asr-backend", "common-asr", "--asr-kwargs", json.dumps({"endpoint": self.stub.base_url + "/asr"}),
            "--script-path", str(script), "--llm-kwargs", json.dumps(self.llm_kwargs()), "--asr-references=-",
        ], stdin=json.dumps(refs) + "\n")
        records = read_json(output / "llm_subtitles/decisions.json")["records"]
        self.assertTrue(records)
        for row in records:
            self.assertEqual(row["scriptLine"], "先輩、帰りましょう。")
            self.assertIn("common-asr", row["asr"])
            self.assertEqual(row["asr"]["moss-transcribe-diarize"], "先輩、帰ろう。")
            self.assertEqual(len(row["sentences"]), 1)
