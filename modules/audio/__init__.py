"""Audio preprocessing, slicing, DSP, timeline rendering, and export domain."""

from .mode_builders import (
    BuilderExportSettings,
    DualBuilder,
    PhantomBuilder,
    ReplaceBuilder,
    SegmentBuilder,
    SyncBuilder,
    create_segment_builder,
)
from .preprocessing import AnalysisAudio, AudioPreprocessor, create_audio_preprocessor
from .timeline_render import (
    ArrangedClip,
    ArrangementAudioResult,
    ArrangementPlan,
    TimelineRender,
    TimelineRenderConfig,
    TimelineRenderError,
    render_initial_timeline,
)

__all__ = [
    "AnalysisAudio",
    "ArrangedClip",
    "ArrangementAudioResult",
    "ArrangementPlan",
    "AudioPreprocessor",
    "BuilderExportSettings",
    "DualBuilder",
    "PhantomBuilder",
    "ReplaceBuilder",
    "SegmentBuilder",
    "SyncBuilder",
    "TimelineRender",
    "TimelineRenderConfig",
    "TimelineRenderError",
    "create_audio_preprocessor",
    "create_segment_builder",
    "render_initial_timeline",
]
