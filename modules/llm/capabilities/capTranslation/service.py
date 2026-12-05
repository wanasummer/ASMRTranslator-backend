"""Single-fragment Japanese-to-Chinese translation for studio editing."""
from ...contracts import TextRow
from ...tts_style import build_polish_system
from ..base import BatchedCapability


class TranslationCapability(BatchedCapability):
    async def optimize_from_japanese(self, block: TextRow, japanese: str) -> str:
        """Regenerate exactly one Chinese row from edited Japanese, every call fresh."""
        if not japanese.strip():
            raise ValueError("当前片段没有日语原文，请先补入日语字幕")
        system = build_polish_system("", self.cfg.tts_backend, self.cfg.tts_model)
        system += "\n本次只处理一条日语原文。重新翻译成中文并优化。覆盖前面的批量输出格式：只输出优化后的纯中文文本，不要序号、制表符、代码块、解释，不要拆分或沿用旧译文。"
        return await self._optimize_single_text(system, japanese, "日语翻译成中文")
