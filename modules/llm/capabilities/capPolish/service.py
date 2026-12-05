"""Same-language single-fragment subtitle editing."""
from ...contracts import TextRow
from ...tts_style import build_polish_system
from ..base import BatchedCapability


class PolishCapability(BatchedCapability):
    async def optimize_chinese_text(self, block: TextRow, chinese: str) -> str:
        if not chinese.strip():
            raise ValueError("中文字幕为空，无法优化")
        system = build_polish_system("", self.cfg.tts_backend, self.cfg.tts_model)
        system += "\n本次只处理一条中文字幕。覆盖前面的批量输出格式：只输出优化后的中文纯文本，不要序号、制表符、代码块或解释，不要翻译成其他语言。"
        return await self._optimize_single_text(system, chinese, "优化中文文本")

    async def optimize_japanese_text(self, block: TextRow, japanese: str) -> str:
        """Polish Japanese in Japanese, without translating or adding TTS tags."""
        if not japanese.strip():
            raise ValueError("日语草稿为空，无法优化")
        system = ("你是日语字幕编辑。修复当前日语字幕的明显识别错误、断句和机械重复，"
                  "清除装饰符号、格式标记和不可见字符，使用自然日语标点。保留有意重复、"
                  "语气、专名、数字和原意，不扩写，不翻译成中文，不添加情绪标签。"
                  "只输出优化后的日语纯文本，不要序号、制表符、代码块或解释。")
        return await self._optimize_single_text(system, japanese, "优化日文文本")
