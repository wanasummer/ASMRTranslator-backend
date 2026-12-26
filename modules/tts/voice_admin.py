"""Stateless JSON TTS voice-administration protocol."""
from __future__ import annotations

import asyncio
import os
from typing import Any, Mapping, Protocol, runtime_checkable

from .factory import create_tts


@runtime_checkable
class VoiceAdminCapability(Protocol):
    """Structural contract for TTS adapters exposing voice catalog/lifecycle operations."""

    def get_available_voices(self) -> list[Any]: ...


def run_voice_admin_payload(
    payload: Mapping[str, Any],
    *,
    adapter_factory=create_tts,
) -> dict[str, Any]:
    """Execute a stateless JSON voice-administration action."""
    if not isinstance(payload, Mapping):
        raise ValueError("音色管理请求必须是 JSON 对象")
    backend = str(payload.get("backend") or "edge-tts").strip()
    action = str(payload.get("action") or "").strip()
    kwargs = dict(payload.get("kwargs") or {})
    params = dict(payload.get("params") or {})
    adapter = adapter_factory(backend, **kwargs)

    if action == "list_catalog":
        return {"success": True, "voices": [vars(v) for v in adapter.get_available_voices()]}

    if action == "list_owned":
        get_voices = getattr(adapter, "get_voices", None)
        if not callable(get_voices):
            raise ValueError(f"{backend} 不支持查询用户音色列表")
        return {"success": True, "voices": asyncio.run(get_voices())}

    if action == "delete":
        delete_voice = getattr(adapter, "delete_voice", None)
        if not callable(delete_voice):
            raise ValueError(f"{backend} 不支持删除音色")
        voice_id = str(params.get("voice_id") or "").strip()
        if not voice_id:
            raise ValueError("缺少 voice_id")
        voice_type = params.get("voice_type")
        if voice_type is not None:
            asyncio.run(delete_voice(voice_id, str(voice_type)))
        else:
            asyncio.run(delete_voice(voice_id))
        return {"success": True, "ok": True}

    if action == "design":
        design_voice = getattr(adapter, "design_voice", None)
        if not callable(design_voice):
            raise ValueError(f"{backend} 不支持音色设计")
        if backend == "fish-audio":
            title = str(params.get("title") or "").strip()
            instruction = str(params.get("instruction") or "").strip()
            preview_text = str(params.get("preview_text") or "")
            output_path = os.path.abspath(str(params.get("output_path") or "fish_voice_design.wav"))
            if not title:
                raise ValueError("请输入音色名称")
            if not instruction:
                raise ValueError("请输入音色描述")

            async def _fish_design_and_create():
                await adapter.design_voice(
                    instruction,
                    preview_text,
                    output_path,
                    language=str(params.get("language") or "zh"),
                )
                return await adapter.create_voice(
                    title,
                    [output_path],
                    description=str(params.get("description") or instruction),
                    texts=[preview_text] if preview_text else None,
                )

            model = asyncio.run(_fish_design_and_create())
            return {"success": True, **model, "trial_audio": output_path}

        prompt = str(params.get("prompt") or "")
        preview_text = str(params.get("preview_text") or "")
        if not prompt or not preview_text:
            raise ValueError("音色设计需要 prompt 和 preview_text")
        output_path = os.path.abspath(str(params.get("output_path") or "minimax_trial.mp3"))
        voice_id = asyncio.run(
            design_voice(
                prompt,
                preview_text,
                output_path,
                voice_id=params.get("voice_id") or None,
            )
        )
        return {"success": True, "voice_id": voice_id, "trial_audio": output_path}

    if action == "clone":
        if backend == "fish-audio":
            title = str(params.get("title") or "").strip()
            clone_file = str(params.get("file_path") or "")
            if not title:
                raise ValueError("请输入音色名称")
            if not clone_file or not os.path.isfile(clone_file):
                raise ValueError("请选择有效的参考音频")
            preview_text = str(params.get("preview_text") or "")
            model = asyncio.run(
                adapter.create_voice(
                    title,
                    [os.path.abspath(clone_file)],
                    description=str(params.get("description") or ""),
                    texts=[preview_text] if preview_text else None,
                )
            )
            return {"success": True, **model}

        clone_file = str(params.get("file_path") or "")
        if not clone_file or not os.path.exists(clone_file):
            raise ValueError("音色复刻需要有效的音频路径")
        prompt_file = str(params.get("prompt_file") or "")
        prompt_text = str(params.get("prompt_text") or "")
        if bool(prompt_file) != bool(prompt_text):
            raise ValueError("增强示例音频和对应文本必须同时提供")
        clone_text = str(params.get("text") or "")
        demo_path = os.path.abspath(str(params.get("output_path") or "minimax_clone_demo.mp3"))

        async def _minimax_clone():
            file_id = await adapter.upload_voice_file(os.path.abspath(clone_file), purpose="voice_clone")
            prompt_audio_id = None
            if prompt_file:
                if not os.path.exists(prompt_file):
                    raise ValueError("增强示例音频不存在")
                prompt_audio_id = await adapter.upload_voice_file(
                    os.path.abspath(prompt_file), purpose="prompt_audio"
                )
            return await adapter.clone_voice(
                file_id,
                voice_id=params.get("voice_id") or None,
                text=clone_text or None,
                model=kwargs.get("model"),
                prompt_audio_id=prompt_audio_id,
                prompt_text=prompt_text or None,
                text_validation=params.get("text_validation") or None,
                accuracy=params.get("accuracy"),
                need_noise_reduction=bool(params.get("need_noise_reduction")),
                need_volume_normalization=bool(params.get("need_volume_normalization")),
                output_path=demo_path if clone_text else None,
            )

        voice_id = asyncio.run(_minimax_clone())
        return {
            "success": True,
            "voice_id": voice_id,
            "demo_audio": demo_path if clone_text else "",
        }

    raise ValueError(f"不支持的音色管理操作: {action}")
