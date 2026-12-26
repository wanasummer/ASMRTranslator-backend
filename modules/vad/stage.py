"""VAD analysis stage: detect speech, optimize ASR slices, preserve lineage."""

import asyncio
from dataclasses import replace

from ..error import ASRError
from ..ffmpeg import get_audio_duration
from ..pipeline_logger import print_progress
from .analysis import analyze_regions, identify_regions
from .artifacts import write_analysis, write_initial_regions, write_vad_output
from .contracts import VadAnalysisError
from .factory import create_vad, resolve_vad_config
from .segments import find_energy_valley, optimize_asmr_segments

_VAD_OPTIMIZE_KEYS = (
    "min_sec", "target_min_sec", "target_max_sec", "max_sec",
    "max_merge_gap_sec", "split_window_sec", "split_overlap_sec",
)


def _vad_optimize_kwargs(vad_cfg: dict) -> dict:
    return {k: vad_cfg[k] for k in _VAD_OPTIMIZE_KEYS if k in vad_cfg}


def _make_lazy_valley_finder(audio_path: str):
    """Load 16 kHz mono PCM only if an over-long segment actually needs splitting."""
    state: dict = {"loaded": False, "samples": None}

    def _find(target_sec: float, search_start_sec: float, search_end_sec: float) -> float:
        if not state["loaded"]:
            state["loaded"] = True
            try:
                from .native import load_wav_16k_mono
                state["samples"] = load_wav_16k_mono(audio_path)
            except Exception:  # noqa: BLE001 — degrade gracefully to nominal cut
                state["samples"] = None
        samples = state["samples"]
        if not samples:
            return target_sec
        return find_energy_valley(
            samples, 16000, target_sec, search_start_sec, search_end_sec,
        )

    return _find


def run_vad_stage(audio_path: str, vad_cfg: dict, output_dir: str) -> list:
    """Detect speech regions, optimize into ASR slices, and persist vad_output/."""
    resolved = resolve_vad_config(vad_cfg)
    vad_engine = create_vad(resolved)
    if not vad_engine.available:
        reason = getattr(vad_engine, "reason", "未知原因")
        raise ASRError(f"VAD 不可用或未启用{reason}；无法生成 ASR 切片")
    print_progress("asr.vad", "正在检测人声区间", 0, 1)
    raw_regions = asyncio.run(vad_engine.detect(audio_path))
    print_progress("asr.vad", "正在检测人声区间", 1, 1)
    final_slices = optimize_asmr_segments(
        raw_regions,
        audio_duration_sec=get_audio_duration(audio_path),
        cut_finder=_make_lazy_valley_finder(audio_path),
        **_vad_optimize_kwargs(resolved),
    )
    write_vad_output(output_dir, raw_regions, final_slices, resolved)
    print(f"       [asr] VAD 检出 {len(raw_regions)} 个人声区间，"
          f"切片优化为 {len(final_slices)} 片（vad_output/ 已写入）")
    return final_slices


def run_analysis_stage(audio_path, vad_config, output_dir):
    vad_config = resolve_vad_config(vad_config)
    engine = create_vad({**vad_config, "strict": True})
    if not engine.available:
        raise VadAnalysisError("VAD_ANALYSIS_FAILED", "Initial VAD unavailable")
    print_progress("asr.vad", "正在检测人声区间", 0, 1)
    raw = asyncio.run(engine.detect(audio_path))
    print_progress("asr.vad", "正在检测人声区间", 1, 1)
    write_initial_regions(
        output_dir, identify_regions(raw, vad_config.get("max_end_silence_time", 1500)))
    extractions, analysis = analyze_regions(
        raw,
        {**vad_config, "audio_duration_sec": get_audio_duration(audio_path)},
        cut_finder=_make_lazy_valley_finder(audio_path),
    )
    write_analysis(output_dir, analysis)
    return [replace(region, asr_slice=slice_contract)
            for region, slice_contract in zip(extractions, analysis.slices)], analysis
