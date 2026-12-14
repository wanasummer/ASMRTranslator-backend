"""Unit tests for unified DocumentASRAdapter wrapping and AsrStage."""
from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from modules.asr.base import DocumentASRAdapter
from modules.asr.models import ASRSegment
from modules.asr.references import ReferenceEngine
from modules.asr.sliced_document_adapter import SlicedDocumentASRAdapter, create_document_asr
from modules.asr.stage import AsrStage, AsrStageInput
from modules.error import ASRError
from modules.vad.models import SpeechRegion
from modules.vtt_parser import VTTBlock


class AsrStageTests(unittest.TestCase):
    def test_create_document_asr_wraps_slice_backends_and_preserves_native_document_adapters(self):
        native_doc = Mock()
        native_doc.uses_project_vad = Mock(return_value=False)
        native_doc.transcribe_document = Mock()
        self.assertIsInstance(native_doc, DocumentASRAdapter)

        with patch("modules.asr.create_asr", return_value=native_doc):
            resolved = create_document_asr("chickenrice", {"endpoint": "http://127.0.0.1:8000"})
            self.assertIs(resolved, native_doc)

        wrapped = create_document_asr(
            "fish-asr",
            {"api_key": "k", "fish_asr": {"ignore_timestamps": False}},
            output_dir="out",
            max_workers=2,
            fault_tolerant=True,
        )
        self.assertIsInstance(wrapped, SlicedDocumentASRAdapter)
        self.assertIsInstance(wrapped, DocumentASRAdapter)
        self.assertTrue(wrapped.uses_project_vad())

        expected_blocks = [VTTBlock(0, 0, 1500, "おはよう")]
        with patch("modules.asr.slice_engine.transcribe_slices", return_value=expected_blocks) as m_transcribe:
            result = asyncio.run(wrapped.transcribe_document("audio.wav", [SpeechRegion(0.0, 1.5)]))
        self.assertEqual(result.blocks, expected_blocks)
        self.assertEqual(result.language, "ja")
        self.assertTrue(m_transcribe.call_args.kwargs["allow_partial_failure"])

    def test_asr_stage_promotes_reference_fallback_when_primary_fails(self):
        class _RefAdapter:
            name = "mimo-asr"
            timeout = 10.0

            def is_configured(self):
                return True

            async def transcribe(self, audio_path, language=None, timestamps=True, client=None):
                from modules.asr.models import ASRResult
                return ASRResult("おかえり", 2.0, "ja", [ASRSegment("おかえり", 0.0, 2.0)])

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "work"
            source = Path(directory) / "in.wav"
            import wave
            with wave.open(str(source), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\x00\x00" * 32000)
            chunk_wav = Path(directory) / "chunk.wav"
            chunk_wav.write_bytes(source.read_bytes())
            from modules.asr.models import AudioChunk
            fake_chunk = [AudioChunk("c0", 0.0, 2.0, str(chunk_wav))]
            with patch("modules.vad.stage.run_vad_stage", return_value=[SpeechRegion(0.0, 2.0)]), \
                    patch("modules.asr.segmentation.extraction.extract_ranges", return_value=fake_chunk), \
                    patch("modules.asr.slice_engine.transcribe_slices", side_effect=ASRError("primary down")), \
                    patch("modules.asr.references.create_asr", return_value=_RefAdapter()):
                res = AsrStage().run(
                    AsrStageInput(
                        audio_path=str(source),
                        output_dir=str(out),
                        asr_backend="fish-asr",
                        asr_kwargs={"api_key": "k"},
                        vad_cfg={"enabled": True},
                        proofreading_enabled=True,
                        proofreading_engines=(ReferenceEngine("mimo-asr", {"api_key": "r"}),),
                    )
                )
        self.assertTrue(res.primary_degraded)
        self.assertEqual([b.text for b in res.blocks], ["おかえり"])
        self.assertTrue(any("自动回退使用" in w for w in res.warnings))


if __name__ == "__main__":
    unittest.main()
