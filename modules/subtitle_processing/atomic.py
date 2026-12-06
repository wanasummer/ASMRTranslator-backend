"""Stateless atomic subtitle LLM operations for external clients."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from ..error import unexpected_error
from ..llm import LLMConfig, is_configured
from ..llm.contracts import RestructurePlan, TimedSourceRow
from ..tts.consumer import resolve_tts_model_from_config
from ..vtt_parser import VTTBlock
from .editor import create_subtitle_editor


class SubtitleOptimizer(Protocol):
    async def optimize_from_japanese(self, block: VTTBlock, japanese: str) -> str: ...
    async def optimize_japanese_text(self, block: VTTBlock, japanese: str) -> str: ...
    async def optimize_chinese_text(self, block: VTTBlock, chinese: str) -> str: ...
    async def summarize(self, rows: Sequence[TimedSourceRow]) -> str: ...
    async def restructure(self, rows: Sequence[TimedSourceRow], summary: str, instruction: str) -> RestructurePlan: ...


@dataclass(frozen=True)
class _TimedRow:
    index: int
    text: str
    source_text: str
    speaker: str | None
    start_ms: int
    end_ms: int


_CONFIG_ALIASES = (
    ("llmProvider", "llm_provider"),
    ("provider", "llm_provider"),
    ("llmBaseUrl", "llm_base_url"),
    ("baseUrl", "llm_base_url"),
    ("base_url", "llm_base_url"),
    ("llmApiKey", "llm_api_key"),
    ("apiKey", "llm_api_key"),
    ("api_key", "llm_api_key"),
    ("llmModel", "llm_model"),
    ("model", "llm_model"),
    ("ttsBackend", "tts_backend"),
    ("minimaxModel", "minimax_model"),
    ("fishModel", "fish_model"),
)


def _normalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(config)
    for alias, snake in _CONFIG_ALIASES:
        if (snake not in normalized or not normalized[snake]) and alias in normalized and normalized[alias]:
            normalized[snake] = normalized[alias]
    return normalized


def create_atomic_subtitle_editor(config: Mapping[str, Any]) -> SubtitleOptimizer:
    resolved = _normalize_config(config)
    tts_backend = str(resolved.get("tts_backend", "") or "")
    tts_model = resolve_tts_model_from_config(tts_backend, resolved)
    cfg = LLMConfig(
        provider=str(resolved.get("llm_provider", "") or ""),
        base_url=str(resolved.get("llm_base_url", "") or ""),
        api_key=str(resolved.get("llm_api_key", "") or ""),
        model=str(resolved.get("llm_model", "") or ""),
        tts_backend=tts_backend,
        tts_model=str(tts_model or ""),
    )
    if not is_configured(cfg):
        raise ValueError("文字大模型未配置完整（需要 provider、model 与 api_key）")
    return create_subtitle_editor(cfg)


async def _optimize_one(row: Mapping[str, Any], editor: SubtitleOptimizer, mode: str) -> dict[str, Any]:
    index = row.get("index")
    text = row.get("text")
    japanese = row.get("japanese", row.get("source_text", row.get("sourceText", "")))
    if isinstance(index, bool) or not isinstance(index, int) or not isinstance(text, str) or not isinstance(japanese, str):
        raise ValueError("字幕片段格式无效")

    block = VTTBlock(index, 0, 1, text)
    resolved_mode = mode
    if resolved_mode == "auto":
        resolved_mode = "translate" if japanese.strip() else "chinese"
    if resolved_mode == "translate":
        return {"index": index, "text": await editor.optimize_from_japanese(block, japanese), "japanese": japanese}
    if resolved_mode == "chinese":
        if not text.strip():
            raise ValueError("中文字幕为空，无法优化")
        return {"index": index, "text": await editor.optimize_chinese_text(block, text), "japanese": japanese}
    if resolved_mode == "japanese":
        return {"index": index, "text": text, "japanese": await editor.optimize_japanese_text(block, japanese)}
    raise ValueError("未知字幕优化模式")


def _parse_timed_rows(raw_items: Any) -> list[_TimedRow]:
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("没有可处理的字幕片段")
    rows: list[_TimedRow] = []
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise ValueError("字幕片段格式无效")
        index = raw.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("字幕片段标识无效")
        text = str(raw.get("text") or "")
        source_text = str(raw.get("source_text", raw.get("sourceText", raw.get("japanese", ""))) or "")
        speaker = raw.get("speaker")
        start_ms = round(float(raw.get("start_ms", raw.get("startMs", 0))))
        end_ms = round(float(raw.get("end_ms", raw.get("endMs", start_ms + 1))))
        rows.append(_TimedRow(index, text, source_text, str(speaker) if speaker is not None else None, start_ms, end_ms))
    return rows


async def _run_async(payload: Mapping[str, Any], *, editor_factory=create_atomic_subtitle_editor) -> dict[str, Any]:
    action = str(payload.get("action") or "").strip()
    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("缺少有效的 config 配置对象")
    editor = editor_factory(config)

    if action == "optimize-item":
        item = payload.get("item")
        if not isinstance(item, Mapping):
            raise ValueError("缺少待优化的字幕片段 item")
        mode = str(payload.get("mode") or "auto")
        optimized = await _optimize_one(item, editor, mode)
        return {"success": True, "item": optimized}

    if action == "optimize-items":
        items = payload.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError("缺少待优化的字幕片段列表 items")
        mode = str(payload.get("mode") or "auto")
        optimized = await asyncio.gather(*(_optimize_one(item, editor, mode) for item in items))
        return {"success": True, "items": list(optimized)}

    if action == "summarize":
        rows = _parse_timed_rows(payload.get("items"))
        try:
            summary = await editor.summarize(rows)
            return {"success": True, "summary": summary, "summaryError": None}
        except Exception as error:
            print(f"[subtitle-llm] 剧情摘要不可用，直接分析片段：{error}")
            return {"success": True, "summary": "", "summaryError": unexpected_error(error).to_payload()}

    if action == "restructure":
        rows = _parse_timed_rows(payload.get("items"))
        summary = str(payload.get("summary") or "")
        instruction = payload.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("请填写全局字幕优化要求")
        plan = await editor.restructure(rows, summary, instruction)
        return {
            "success": True,
            "operations": [
                {"kind": op.kind, "indices": list(op.indices), "text": op.text}
                for op in plan.operations
            ],
            "rejected": list(plan.rejected),
        }

    raise ValueError(f"未知 subtitle-llm 操作：{action or '空'}")


def run_subtitle_llm_payload(payload: Mapping[str, Any], *, editor_factory=create_atomic_subtitle_editor) -> dict[str, Any]:
    """Execute one stateless subtitle LLM action and return a serializable dict."""
    if not isinstance(payload, Mapping):
        raise ValueError("subtitle-llm 请求必须是 JSON 对象")
    return asyncio.run(_run_async(payload, editor_factory=editor_factory))
