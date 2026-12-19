"""Unified DocumentASRAdapter wrapper for slice-based ASR backends."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Optional

from ..vtt_parser import VTTBlock
from . import slice_engine
from .base import DocumentASRAdapter
from .factory import create_asr as _raw_create_asr, get_asr_adapter_class
from .models import AudioChunk


@dataclass(frozen=True)
class SlicedDocumentResult:
    blocks: list[VTTBlock]
    language: str
    source: str
    timeline_source: str = "project-vad"
    preserve_source_timeline: bool = False
    issues: tuple[dict[str, Any], ...] = ()


class SlicedDocumentASRAdapter:
    """Expose slice-based ``ASRAdapter`` backends through ``DocumentASRAdapter``."""

    def __init__(
        self,
        backend: str,
        asr_kwargs: Optional[dict[str, Any]] = None,
        *,
        output_dir: str = ".",
        max_workers: int = 3,
        fault_tolerant: bool = False,
        pre_extracted_chunks: Optional[list[AudioChunk]] = None,
        cache_dir: Optional[str] = None,
        artifacts_dir: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.asr_kwargs = dict(asr_kwargs or {})
        self.output_dir = output_dir
        self.max_workers = max_workers
        self.fault_tolerant = fault_tolerant
        self.pre_extracted_chunks = pre_extracted_chunks
        self.cache_dir = cache_dir
        self.artifacts_dir = artifacts_dir

    def uses_project_vad(self) -> bool:
        return True

    def transcribe_document_sync(self, audio_path: str, slices=None) -> SlicedDocumentResult:
        issues: list[dict[str, Any]] = []
        slice_kwargs: dict[str, Any] = {
            "max_workers": self.max_workers,
            "cache_dir": self.cache_dir,
            "artifacts_dir": self.artifacts_dir,
        }
        if self.fault_tolerant:
            slice_kwargs.update({
                "allow_partial_failure": True,
                "extra_429_tries": 0,
                "max_retries_override": 0,
                "per_slice_timeout": 25.0,
                "sample_rate": 16000,
                "channels": 1,
                "issues_out": issues,
            })
            if self.pre_extracted_chunks is not None:
                slice_kwargs["pre_extracted_chunks"] = self.pre_extracted_chunks
        blocks = slice_engine.transcribe_slices(
            audio_path,
            self.backend,
            self.asr_kwargs,
            self.output_dir,
            slices,
            **slice_kwargs,
        )
        return SlicedDocumentResult(
            blocks=blocks,
            language="ja",
            source=self.backend,
            timeline_source="project-vad",
            preserve_source_timeline=False,
            issues=tuple(issues),
        )

    async def transcribe_document(self, audio_path: str, slices=None) -> SlicedDocumentResult:
        # slice_engine drives asyncio.run internally; run on a worker thread when
        # called from an active async loop.
        return await asyncio.to_thread(self.transcribe_document_sync, audio_path, slices)


def create_document_asr(
    backend: str,
    asr_kwargs: Optional[dict[str, Any]] = None,
    *,
    output_dir: str = ".",
    max_workers: int = 3,
    fault_tolerant: bool = False,
    pre_extracted_chunks: Optional[list[AudioChunk]] = None,
    cache_dir: Optional[str] = None,
    artifacts_dir: Optional[str] = None,
) -> DocumentASRAdapter:
    """Return a unified ``DocumentASRAdapter`` for any registered ASR backend."""
    import modules.asr as asr_pkg

    kwargs = dict(asr_kwargs or {})
    cls = get_asr_adapter_class(backend)
    is_native_doc = cls is not None and callable(getattr(cls, "transcribe_document", None))
    is_patched_factory = asr_pkg.create_asr is not _raw_create_asr

    if is_native_doc or is_patched_factory:
        candidate = asr_pkg.create_asr(backend, **kwargs)
        if isinstance(candidate, DocumentASRAdapter):
            return candidate

    return SlicedDocumentASRAdapter(
        backend,
        kwargs,
        output_dir=output_dir,
        max_workers=max_workers,
        fault_tolerant=fault_tolerant,
        pre_extracted_chunks=pre_extracted_chunks,
        cache_dir=cache_dir,
        artifacts_dir=artifacts_dir,
    )
