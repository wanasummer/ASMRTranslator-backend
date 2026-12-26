"""ASR slice shaping for FSMN-VAD output — pure functions, no ML dependency.

FSMN-VAD already performs native sentence segmentation, so the raw regions
returned by :class:`~modules.vad.engine.FSMNVAD` are sentence-level. These
functions turn those raw regions into ASR transcription slices:

* ``optimize_asmr_segments`` groups short fragments into the target-duration
  golden band (absorbing nearby short lines, keeping isolated sub-second ASMR
  lines), and
* ``split_long_segment`` divides any span that still exceeds the max length
  into balanced contiguous pieces, optionally shifting each cut to the
  quietest RMS energy valley via ``cut_finder``.

Both are pure and trivially testable offline.
"""

import math

from .models import SpeechRegion


def find_energy_valley(
    samples,
    sample_rate: int,
    target_sec: float,
    search_start_sec: float,
    search_end_sec: float,
    *,
    window_ms: int = 50,
    hop_ms: int = 10,
    smooth_ms: int = 150,
) -> float:
    """Return the lowest smoothed RMS energy timestamp near ``target_sec``.

    Operates purely on numeric sample sequences (no numpy/ffmpeg dependency).
    A gentle quadratic distance tie-breaker keeps flat silence or steady BGM
    centered at ``target_sec``.
    """
    lo = min(search_start_sec, search_end_sec)
    hi = max(search_start_sec, search_end_sec)
    clamped_target = min(max(target_sec, lo), hi)
    if sample_rate <= 0 or hi <= lo or not samples:
        return round(clamped_target, 2)

    total = len(samples)
    start_idx = max(0, min(total, int(lo * sample_rate)))
    end_idx = max(start_idx, min(total, int(hi * sample_rate)))
    win = max(1, int(sample_rate * window_ms / 1000))
    hop = max(1, int(sample_rate * hop_ms / 1000))
    if end_idx - start_idx < win:
        return round(clamped_target, 2)

    seg = samples[start_idx:end_idx]
    prefix = [0.0] * (len(seg) + 1)
    acc = 0.0
    for i, s in enumerate(seg):
        v = float(s)
        acc += v * v
        prefix[i + 1] = acc

    energies: list[float] = []
    times: list[float] = []
    pos = 0
    inv_win = 1.0 / win
    inv_sr = 1.0 / sample_rate
    while pos + win <= len(seg):
        energies.append((prefix[pos + win] - prefix[pos]) * inv_win)
        times.append((start_idx + pos + win * 0.5) * inv_sr)
        pos += hop

    if not energies:
        return round(clamped_target, 2)

    smooth_frames = max(1, round(smooth_ms / max(1, hop_ms)))
    if smooth_frames > 1 and len(energies) >= smooth_frames:
        half = smooth_frames // 2
        e_prefix = [0.0] * (len(energies) + 1)
        e_acc = 0.0
        for i, e in enumerate(energies):
            e_acc += e
            e_prefix[i + 1] = e_acc
        smoothed = []
        for i in range(len(energies)):
            a = max(0, i - half)
            b = min(len(energies), a + smooth_frames)
            a = max(0, b - smooth_frames)
            smoothed.append((e_prefix[b] - e_prefix[a]) / (b - a))
    else:
        smoothed = energies

    min_e = min(smoothed)
    max_e = max(smoothed)
    span_e = max_e - min_e
    flat = span_e <= 1e-12
    half_width = max((hi - lo) * 0.5, 0.1)

    best_score = float("inf")
    best_t = clamped_target
    for t, e in zip(times, smoothed):
        e_norm = 0.0 if flat else (e - min_e) / span_e
        dist_norm = (t - clamped_target) / half_width
        score = e_norm + 0.05 * dist_norm * dist_norm
        if score < best_score:
            best_score = score
            best_t = t

    return round(min(max(best_t, lo), hi), 2)


def split_long_segment(
    region: SpeechRegion,
    window_sec: float = 10.0,
    overlap_sec: float = 1.0,
    max_sec: float = 15.0,
    *,
    hard_max_sec: float | None = None,
    valley_search_sec: float = 3.0,
    cut_finder=None,
) -> list[SpeechRegion]:
    """Split ``region`` into balanced contiguous spans when it exceeds ``max_sec``.

    A region already within ``max_sec`` is returned unchanged. Longer regions
    are divided into ``ceil(dur / max_sec)`` roughly equal pieces (avoiding
    short trailing stubs such as ``20s + 5s``). When ``cut_finder`` is supplied,
    each nominal boundary shifts within ``±valley_search_sec`` to the quietest
    energy valley while keeping every resulting piece within ``hard_max_sec``
    (defaults to ``max_sec + 5.0``). ``window_sec`` and ``overlap_sec`` remain
    accepted for caller compatibility.
    """
    del window_sec, overlap_sec
    dur = region.duration
    if dur <= max_sec:
        return [region]
    n_parts = max(2, math.ceil(dur / max_sec))
    effective_hard_max = max(
        max_sec,
        hard_max_sec if hard_max_sec is not None else max_sec + 5.0,
    )
    min_piece = min(4.0, (dur / n_parts) * 0.5)
    radius = min(max(0.0, valley_search_sec), (dur / n_parts) * 0.25)

    cuts: list[float] = [region.start]
    prev_cut = region.start
    for k in range(1, n_parts):
        remaining_parts = n_parts - k
        target = region.start + dur * k / n_parts
        lo = max(target - radius, prev_cut + min_piece, region.end - remaining_parts * effective_hard_max)
        hi = min(target + radius, prev_cut + effective_hard_max, region.end - remaining_parts * min_piece)
        if lo > hi:
            cut = min(max(target, prev_cut + min_piece), region.end - remaining_parts * min_piece)
        elif cut_finder is not None and hi > lo:
            found = float(cut_finder(target, lo, hi))
            cut = min(max(found, lo), hi)
        else:
            cut = min(max(target, lo), hi)
        cuts.append(cut)
        prev_cut = cut
    cuts.append(region.end)

    return [
        SpeechRegion(cuts[i], cuts[i + 1])
        for i in range(len(cuts) - 1)
        if cuts[i + 1] > cuts[i]
    ]


def optimize_asmr_segments(regions, **kwargs) -> list[SpeechRegion]:
    """Compatibility entry point returning only the optimized extraction ranges."""
    return optimize_asmr_segments_with_lineage(regions, **kwargs)[0]


def optimize_asmr_segments_with_lineage(
    regions,
    *,
    min_sec: float = 0.3,
    target_min_sec: float = 5.0,
    target_max_sec: float = 25.0,
    max_sec: float = 25.0,
    max_merge_gap_sec: float = 2.0,
    split_window_sec: float = 20.0,
    split_overlap_sec: float = 1.0,
    padding_sec: float = 0.4,
    audio_duration_sec: float | None = None,
    hard_max_sec: float | None = None,
    valley_search_sec: float = 3.0,
    cut_finder=None,
) -> tuple[list[SpeechRegion], tuple[tuple[SpeechRegion, tuple[int, ...], bool], ...]]:
    """Smooth raw FSMN-VAD regions into ASR slices.

    FSMN-VAD splits at > ``max_end_silence_time`` pauses, so raw regions are
    already sentence-level; this pass groups nearby regions into ASR-sized
    slices approaching ``target_max_sec``. Absorb the next region when its
    gap <= ``max_merge_gap_sec`` and either the accumulated slice is shorter
    than ``target_min_sec`` or the merged span stays <= ``target_max_sec``.
    Short fragment rescue may exceed the target; ``max_sec`` still controls
    splitting after merging.
    Fragments still under ``min_sec`` after merging are dropped (the default
    0.3s keeps genuine sub-second ASMR lines). Any span longer than ``max_sec``
    is split via :func:`split_long_segment`. Each resulting slice is then
    widened by ``padding_sec`` on both sides (clamped to the source audio
    boundaries when ``audio_duration_sec`` is provided) so the ASR transcribes
    a small buffer around the speech and boundary words are not clipped.
    """
    ordered = sorted(regions, key=lambda r: r.start)
    merged: list[SpeechRegion] = []
    owners: list[tuple[int, ...]] = []
    for ordinal, r in enumerate(ordered):
        if not merged:
            merged.append(r)
            owners.append((ordinal,))
            continue
        prev = merged[-1]
        if (
            r.start - prev.end <= max_merge_gap_sec
            and (
                prev.duration < target_min_sec
                or (r.end - prev.start) <= target_max_sec
            )
        ):
            merged[-1] = SpeechRegion(prev.start, max(prev.end, r.end))
            owners[-1] += (ordinal,)
        else:
            merged.append(r)
            owners.append((ordinal,))

    lineage = []
    out: list[SpeechRegion] = []
    for r, ids in zip(merged, owners):
        if r.duration < min_sec:
            continue
        windows = split_long_segment(
            r,
            split_window_sec,
            split_overlap_sec,
            max_sec,
            hard_max_sec=hard_max_sec,
            valley_search_sec=valley_search_sec,
            cut_finder=cut_finder,
        )
        out.extend(windows)
        lineage.extend((window, ids, len(windows) > 1) for window in windows)
    if padding_sec > 0:
        audio_end = audio_duration_sec if audio_duration_sec is not None else float("inf")
        out = [
            SpeechRegion(
                max(0.0, r.start - padding_sec),
                min(r.end + padding_sec, audio_end),
                speech_start_ms=round(r.start * 1000),
                speech_end_ms=round(r.end * 1000),
            )
            for r in out
        ]
    return out, tuple(lineage)
