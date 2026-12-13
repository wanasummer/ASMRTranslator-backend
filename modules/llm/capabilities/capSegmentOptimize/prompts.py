"""Prefix-cacheable system prompt and single-segment user message formatting."""

from __future__ import annotations

import json
from typing import Literal, Sequence

from ...contracts import TextRow
from ...formatting import _format_rows

MAX_CONTEXT_CHARS = 60_000

DEFAULT_USER_PROMPT_FALLBACK = (
    "保留当前片段，忠实自然地翻译/整理为适合中文 TTS 朗读的台词，"
    "仅清除不适合朗读的装饰符号；除非当前片段完全为空或纯无意义符号，否则不要删除。"
)


def format_full_context(blocks: Sequence[TextRow], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Format all segments as compact TSV context, truncating cleanly if over budget."""
    rendered = _format_rows(blocks)
    if len(rendered) <= max_chars:
        return rendered
    kept_lines: list[str] = []
    used = 0
    suffix = "\n…（完整上下文过长，已截断后续参考行）"
    budget = max(0, max_chars - len(suffix))
    for line in rendered.splitlines():
        cost = len(line) + (1 if kept_lines else 0)
        if used + cost > budget:
            break
        kept_lines.append(line)
        used += cost
    return "\n".join(kept_lines) + suffix


def build_segment_system(
    summary: str,
    full_context: str,
    *,
    source: Literal["asr", "subtitles"],
    user_prompt: str,
    allow_split: bool = True,
) -> str:
    """Build one byte-identical prefix-cacheable system prompt shared by every segment."""
    if source == "asr":
        role_desc = "你是面向中文语音合成（TTS）的日语 ASMR 字幕翻译与优化专家。"
        task_desc = (
            "每次用户只会传入【当前待处理的单个日语片段】（JSON 对象）。"
            "你必须先结合下方固定的整体情节分析、完整原文参考以及用户要求，判断该片段应当【保留并翻译优化】还是【删除】。"
        )
        context_title = "【完整日语原文参考（仅供上下文理解，切勿跨段翻译）】"
    else:
        role_desc = "你是面向中文语音合成（TTS）的 ASMR 字幕审核与润色专家。"
        task_desc = (
            "每次用户只会传入【当前待处理的单个字幕片段】（JSON 对象）。"
            "你必须先结合下方固定的整体情节分析、完整字幕参考以及用户要求，判断该片段应当【保留并润色】还是【删除】。"
        )
        context_title = "【完整字幕参考（仅供上下文理解，切勿跨段改写）】"

    split_rule = (
        "按语义与呼吸节奏拆分成 1 条或多条适合独立朗读的简短中文句子（`sentences` 数组可含多句）；不要为了凑字数硬拆。"
        if allow_split
        else "当前时间轴已锁定片段边界，必须将该片段整理为 1 条完整中文句子（`sentences` 数组中只放 1 个字符串，不要拆成多条）。"
    )

    summary_text = summary.strip() or "（暂无整体情节摘要，请直接结合完整字幕上下文判断）"
    prompt_text = user_prompt.strip() or DEFAULT_USER_PROMPT_FALLBACK
    context_text = full_context.strip() or "（无额外上下文）"

    return f"""{role_desc}

{task_desc}

【单片段边界与内容归属（固定规则）】
1. 只处理本次用户消息传入的那一个片段（`index` 与 `text`）。
2. 下方的“整体情节分析”和“完整字幕参考”仅用于理解人物关系、语境与语气，严禁把相邻片段的内容提前翻译、合并或补全进当前片段。
3. 不改变说话人身份、事件关系和核心原意，不扩写剧情，不凭空编造未说出的内容。

【基础 TTS 可读性规范（固定规则）】
1. 去除时间戳、说话人前缀、HTML/Markdown 标记、装饰符号（如 ♡、★）、Emoji 与不可见控制符。
2. 使用自然口语化的中文标点（逗号、句号、问号、叹号、必要省略号），不要堆叠波浪号、星号或括号。
3. {split_rule}

【输出格式（严格 JSON，固定规则）】
只输出一个合法 JSON 对象，不要 Markdown 代码块，不要任何解释文字：
- 当决定保留并输出台词时：
  {{"action": "keep", "sentences": ["处理后的第一句。", "第二句。"]}}
  `sentences` 必须是非空字符串数组，且每句非空。
- 当决定删除该片段时（删除后该片段不会生成任何字幕，也不会生成配音，保留原声区间）：
  {{"action": "delete", "reason": "简短说明删除原因"}}

【整体情节分析】
{summary_text}

{context_title}
{context_text}

【用户翻译与优化要求（请严格遵循以下规则判断每个片段应保留润色还是删除）】
{prompt_text}"""


def format_segment_user(block: TextRow, transcripts: dict[str, str] | None = None,
                        script_line: str = "") -> str:
    """Format exactly one segment as a compact JSON object."""
    payload: dict[str, object] = {
        "index": block.index,
        "text": (block.text or "").strip(),
    }
    speaker = getattr(block, "speaker", None)
    if isinstance(speaker, str) and speaker.strip():
        payload["speaker"] = speaker.strip()
    if transcripts:
        payload["asr"] = transcripts
        payload["scriptLine"] = script_line or None
    return json.dumps(payload, ensure_ascii=False)
