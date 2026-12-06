"""TTS adapter system.

Usage:
    from modules.tts import create_tts, EdgeTTSAdapter

    tts = create_tts("edge-tts", voice_map={"default": "zh-CN-XiaoxiaoNeural"})
    path = await tts.synthesize("你好", "zh-CN-XiaoxiaoNeural", "output.mp3")

Extending with a new backend:
    1. Create a new adapter class inheriting TTSAdapter
    2. Add it to _BUILTIN_BACKENDS in factory.py
    Done.
"""

from ..error import TTSError
from .models import VoiceInfo, TTSConfig
from .base import TTSAdapter
from .factory import create_tts, register_backend, get_available_backends
from .provider import TTSProviderInfo, TTSProviderSpec
from .consumer import (
    check_tts_connection,
    get_default_voice_map,
    get_tts_cli_choices,
    get_tts_concurrency_cap,
    get_tts_provider,
    list_available_tts_providers,
    list_tts_provider_specs,
    prepare_text_for_adapter,
    register_tts_provider,
    resolve_tts_model_from_config,
)
from .edge_tts_adapter import EdgeTTSAdapter
from .mimo_tts_adapter import MimoTTSAdapter
from .fish_audio_adapter import FishAudioTTSAdapter
from .minimax_tts_adapter import MiniMaxTTSAdapter

__all__ = [
    "VoiceInfo",
    "TTSConfig",
    "TTSAdapter",
    "TTSError",
    "create_tts",
    "register_backend",
    "get_available_backends",
    "TTSProviderInfo",
    "TTSProviderSpec",
    "check_tts_connection",
    "get_default_voice_map",
    "get_tts_cli_choices",
    "get_tts_concurrency_cap",
    "get_tts_provider",
    "list_available_tts_providers",
    "list_tts_provider_specs",
    "prepare_text_for_adapter",
    "register_tts_provider",
    "resolve_tts_model_from_config",
    "EdgeTTSAdapter",
    "MimoTTSAdapter",
    "FishAudioTTSAdapter",
    "MiniMaxTTSAdapter",
]
