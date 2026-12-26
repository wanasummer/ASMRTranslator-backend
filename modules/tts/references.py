"""Stable parent-ASR reference identity, independent of subtitle placement."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path


def write_reference_profile(work: str | Path, source: str, reference: str, identity: str) -> None:
    """Persist the conditioning source separately from extraction and synthesis."""
    from ..storage import save_json
    from ..task_cache import file_digest
    save_json(str(Path(work) / "chunk_0/01_segments/reference_profile.json"), {
        "policy": 1, "source_path": source, "reference_path": reference,
        "analysis_identity": identity, "reference_sha256": file_digest(reference),
        "processed": Path(source).resolve() != Path(reference).resolve(),
    })


def supports_parent_reference(backend: str, settings: dict | None) -> bool:
    """Prepare parent audio only when the plugin declares that asset role."""
    if backend != "common-tts":
        return False
    capabilities = (settings or {}).get("manifest", {}).get("capabilities", {})
    return any("source_asr_block" in capabilities.get(key, ())
               for key in ("required_assets", "optional_assets"))


def block_reference_path(directory: str | Path, identity: str, start_ms: int, end_ms: int) -> Path:
    key = sha256(f"{identity}:{start_ms}:{end_ms}".encode("utf-8")).hexdigest()[:24]
    return Path(directory) / f"asr_block_{key}.wav"


def parent_span(block) -> tuple[str, int, int]:
    """Prefer the detected block's ASR parent; an unsplit block is its own parent."""
    aligned = getattr(block, "aligned_sentence", None)
    start = getattr(aligned, "source_start_ms", None)
    end = getattr(aligned, "source_end_ms", None)
    identity = getattr(aligned, "source_block_id", None)
    if start is None or end is None:
        start, end = block.start_ms, block.end_ms
        identity = str(block.index)
    return str(identity), int(start), int(end)


def arrangement_segment(work: Path, row: dict) -> dict:
    """Rebind immutable generation assets for a regenerated studio fragment."""
    segment = dict(row)
    ctx = dict(segment.get("tts_context") or {})
    explicit_processing = row.get("reference_audio_processing")
    if explicit_processing in ("processed", "original"):
        ctx["reference_audio_processing"] = explicit_processing
    else:
        from ..storage import contains, read_json
        profile_path = work / "chunk_0/01_segments/reference_profile.json"
        if contains(profile_path):
            profile = read_json(profile_path)
            ctx["reference_audio_processing"] = "processed" if profile["processed"] else "original"
    if ctx:
        segment["tts_context"] = ctx
    directory = work / "chunk_0/01_segments"
    index = row["index"]
    for key, prefix in (("speech_file", "speech"), ("segment_file", "seg")):
        path = directory / f"{prefix}_{index:04d}.wav"
        if path.is_file():
            segment[key] = str(path)
    if all(row.get(key) is not None for key in ("source_block_id", "source_start_ms", "source_end_ms")):
        path = block_reference_path(directory, row["source_block_id"], row["source_start_ms"], row["source_end_ms"])
        if path.is_file():
            segment["asr_block_file"] = str(path)
            segment.setdefault("tts_context", {}).update({key: row[key] for key in ("source_block_id", "source_start_ms", "source_end_ms")})
    return segment


def extract_tts_references(
    audio_path: str,
    blocks: list,
    output_dir: str,
    *,
    reference_audio_path: str | None = None,
    include_asr_blocks: bool = False,
) -> list[dict]:
    """Extract lightweight 24 kHz conditioning reference WAVs without mixing main audio."""
    import os
    import subprocess
    import wave
    from ..ffmpeg import get_audio_duration, get_ffmpeg_path

    os.makedirs(output_dir, exist_ok=True)
    ref_source = reference_audio_path if reference_audio_path and os.path.isfile(reference_audio_path) else audio_path
    total_duration_ms = int(get_audio_duration(audio_path) * 1000)
    normalized_ref = os.path.join(output_dir, "_reference_24k_stereo.wav")
    cmd = [
        get_ffmpeg_path(), "-y", "-v", "error", "-i", ref_source,
        "-vn", "-map_metadata", "-1", "-c:a", "pcm_s16le",
        "-ar", "24000", "-ac", "2", normalized_ref,
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if res.returncode != 0 or not os.path.isfile(normalized_ref):
        detail = (res.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg 参考音频解码失败: {detail or '未生成参考 WAV'}")

    segments: list[dict] = []
    written_parents: set[Path] = set()
    try:
        with wave.open(normalized_ref, "rb") as ref:
            frame_rate = ref.getframerate()
            frame_count = ref.getnframes()
            params = ref.getparams()
            processed = os.path.abspath(ref_source) != os.path.abspath(audio_path)
            if processed and abs(frame_count / frame_rate - total_duration_ms / 1000.0) > 0.05:
                raise ValueError("Reference audio timeline does not match source audio duration")

            for idx, block in enumerate(blocks):
                start_ms = max(0, int(block.start_ms))
                end_ms = max(start_ms, min(total_duration_ms, int(block.end_ms)))
                speech_start = min(frame_count, round(start_ms * frame_rate / 1000))
                speech_end = min(frame_count, round(end_ms * frame_rate / 1000))
                ref.setpos(speech_start)
                speech_path = os.path.join(output_dir, f"speech_{idx:04d}.wav")
                with wave.open(speech_path, "wb") as target:
                    target.setparams(params)
                    target.writeframes(ref.readframes(max(0, speech_end - speech_start)))

                parent = {}
                if include_asr_blocks:
                    identity, parent_start, parent_end = parent_span(block)
                    if not 0 <= parent_start < parent_end <= total_duration_ms:
                        raise ValueError("ASR block reference is outside the source timeline")
                    parent_path = block_reference_path(output_dir, identity, parent_start, parent_end)
                    if parent_path not in written_parents:
                        ref.setpos(min(frame_count, round(parent_start * frame_rate / 1000)))
                        with wave.open(str(parent_path), "wb") as target:
                            target.setparams(params)
                            target.writeframes(
                                ref.readframes(
                                    max(0, round(parent_end * frame_rate / 1000) - round(parent_start * frame_rate / 1000))
                                )
                            )
                        written_parents.add(parent_path)
                    parent = {
                        "asr_block_file": str(parent_path),
                        "tts_context": {
                            "source_block_id": identity,
                            "source_start_ms": parent_start,
                            "source_end_ms": parent_end,
                        },
                    }
                segments.append({
                    **parent,
                    "tts_context": {
                        "reference_audio_processing": "processed" if processed else "original",
                        **parent.get("tts_context", {}),
                    },
                    "index": idx,
                    "segment_id": str(block.index),
                    "speech_file": speech_path,
                    "source_text": getattr(block, "source_text", ""),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "original_start_ms": start_ms,
                    "original_end_ms": end_ms,
                    "speaker": block.speaker,
                    "text": block.text,
                    "skip_tts": bool(getattr(block, "skip_tts", False)),
                })
    finally:
        try:
            os.remove(normalized_ref)
        except FileNotFoundError:
            pass
    return segments
