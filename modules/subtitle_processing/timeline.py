"""Pure subtitle time allocation; language models do not own audio timestamps."""

def _merge_asr_slice(group):
    from dataclasses import replace

    lead_slice = getattr(group[0], "asr_slice", None)
    if lead_slice is None:
        return None
    end_ms = group[-1].end_ms
    last_slice = getattr(group[-1], "asr_slice", None)
    ext_end = max(
        lead_slice.extraction_end_ms,
        last_slice.extraction_end_ms if last_slice is not None else end_ms,
        end_ms,
    )
    region_ids = []
    for item in group:
        item_slice = getattr(item, "asr_slice", None)
        if item_slice is not None:
            for rid in item_slice.region_ids:
                if rid not in region_ids:
                    region_ids.append(rid)
    return replace(
        lead_slice,
        extraction_end_ms=ext_end,
        speech_end_ms=end_ms,
        region_ids=tuple(region_ids) or lead_slice.region_ids,
    )


def _build_sentence_blocks(
    slice_blocks,
    per_slice: dict[int, list[str]],
    preserve_timeline=False,
    preserve_source_timeline=False,
    deleted_indices: set[int] | frozenset[int] = frozenset(),
    merged_groups: dict[int, tuple[int, ...]] | None = None,
    fallback_skip_indices: set[int] | frozenset[int] = frozenset(),
):
    """Build sentence-level blocks by allocating each slice's time proportionally.

    For every slice, its ``[start_ms, end_ms]`` window is divided among its
    sentences by character count (the last sentence absorbs rounding remainder).
    Slices in ``deleted_indices`` or slices with no parsed Chinese sentences are
    DISCARDED — deleted segments never emit subtitles or TTS, and raw
    transcripts are never kept as a fallback. The exception is a block already
    classified ``skip_tts`` by an upstream stage (when not in ``deleted_indices``)
    or a fail-open degraded block in ``fallback_skip_indices``: it is preserved
    as an original-audio placeholder. Blocks are re-indexed globally, in order.

    With ``preserve_timeline``, return independent copies of each translated
    row on its parent's full timeline and carry its slice contract forward.
    The next alignment stage owns assigning real time boundaries. Missing
    translations remain original-audio placeholders in this mode.

    With ``preserve_source_timeline``, the previous detect stage already owns
    sentence boundaries. Multiple strings returned by the translator are joined
    back into that Japanese sentence's single timeline block instead of deriving
    new boundaries from Chinese punctuation. Adjacent blocks in ``merged_groups``
    are combined onto ``[first.start_ms, last.end_ms]``.
    """
    from ..vtt_parser import VTTBlock

    blocks_by_index = {b.index: b for b in slice_blocks}

    if preserve_source_timeline:
        from dataclasses import replace
        out = []
        for block in slice_blocks:
            if block.index in deleted_indices:
                continue
            source_text = getattr(block, "source_text", "") or block.text
            if block.index in fallback_skip_indices:
                out.append(replace(
                    block,
                    index=len(out),
                    text="",
                    source_text=source_text,
                    skip_tts=True,
                    translation_available=False,
                ))
                continue
            sentences = per_slice.get(block.index, ()) if not block.skip_tts else ()
            if not sentences:
                out.append(replace(
                    block,
                    index=len(out),
                    text="",
                    source_text=source_text,
                    skip_tts=True,
                    translation_available=False,
                ))
            elif merged_groups and block.index in merged_groups:
                group = [blocks_by_index[idx] for idx in merged_groups[block.index] if idx in blocks_by_index]
                if not group:
                    group = [block]
                merged_source = "".join((getattr(item, "source_text", "") or item.text) for item in group)
                out.append(replace(
                    block,
                    index=len(out),
                    start_ms=group[0].start_ms,
                    end_ms=group[-1].end_ms,
                    text="".join(sentences),
                    source_text=merged_source,
                    asr_slice=_merge_asr_slice(group),
                    translation_available=True,
                ))
            else:
                out.append(replace(
                    block,
                    index=len(out),
                    text="".join(sentences),
                    source_text=source_text,
                    translation_available=True,
                ))
        return out

    if preserve_timeline:
        from dataclasses import replace
        out = []
        for block in slice_blocks:
            if block.index in deleted_indices:
                continue
            source_text = getattr(block, "source_text", "") or block.text
            if block.index in fallback_skip_indices:
                out.append(replace(
                    block,
                    index=len(out),
                    text="",
                    source_text=source_text,
                    skip_tts=True,
                    translation_available=False,
                ))
                continue
            sentences = per_slice.get(block.index, ()) if not block.skip_tts else ()
            if not sentences:
                out.append(replace(
                    block,
                    index=len(out),
                    text="",
                    source_text=source_text,
                    skip_tts=True,
                    translation_available=False,
                ))
            else:
                for text in sentences:
                    out.append(replace(
                        block,
                        index=len(out),
                        text=text,
                        source_text=source_text,
                        translation_available=True,
                    ))
        return out

    out = []
    next_index = 0
    for b in slice_blocks:
        if b.index in deleted_indices:
            continue
        if b.skip_tts or b.index in fallback_skip_indices:
            # A previous stage (or fail-open fallback) classified this slice as original-only.
            # Keep source_text while clearing text so Chinese draft never shows raw Japanese.
            out.append(VTTBlock(
                index=next_index, start_ms=b.start_ms, end_ms=b.end_ms,
                text="", speaker=b.speaker,
                speaker_confidence=b.speaker_confidence, skip_tts=True,
                source_text=getattr(b, "source_text", "") or b.text,
                translation_available=False,
            ))
            next_index += 1
            continue
        sentences = per_slice.get(b.index)
        if not sentences:
            # No Chinese translation for this slice — drop it outright rather
            # than keep the raw (often Japanese) transcript in the output.
            continue
        total_chars = sum(len(s) for s in sentences)
        if total_chars <= 0:
            continue
        group = (
            [blocks_by_index[idx] for idx in merged_groups[b.index] if idx in blocks_by_index]
            if merged_groups and b.index in merged_groups
            else [b]
        ) or [b]
        source_text = "".join((getattr(item, "source_text", "") or item.text) for item in group)
        span_start = group[0].start_ms
        span_end = group[-1].end_ms
        span = span_end - span_start
        cursor = span_start
        for i, s in enumerate(sentences):
            if i == len(sentences) - 1:
                end = span_end
            else:
                end = min(span_end, cursor + int(round(span * len(s) / total_chars)))
            out.append(VTTBlock(
                index=next_index, start_ms=cursor, end_ms=max(cursor, end),
                text=s, speaker=b.speaker,
                speaker_confidence=b.speaker_confidence,
                source_text=source_text,
                translation_available=True,
            ))
            next_index += 1
            cursor = end
    return out
