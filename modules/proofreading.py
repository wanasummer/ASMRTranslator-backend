"""Resolve optional script and ASR inputs before modifying a previous run."""
from dataclasses import dataclass

from .asr.references import ReferenceEngine, parse_references
from .llm import LLMConfig, is_configured
from .script_document import import_script, load_script


@dataclass(frozen=True)
class ProofreadingConfig:
    engines: tuple[ReferenceEngine, ...]
    lines: tuple[str, ...]


def resolve_proofreading(output_dir: str, subtitle: str | None, primary: str,
                         asr_kwargs: dict | None, references: list[dict] | None,
                         llm_kwargs: dict | None, *, script_id: str | None,
                         script_path: str | None) -> ProofreadingConfig | None:
    engines = parse_references([] if references is None else references, primary)
    if not (script_id or script_path or engines):
        return None
    settings = asr_kwargs or {}
    if subtitle or settings.get("output_language", settings.get("language", "ja")) != "ja":
        raise ValueError("校对仅适用于无字幕的日语 ASR 任务")
    cfg = LLMConfig(**(llm_kwargs or {}))
    if not cfg.translate_enabled or not is_configured(cfg):
        raise ValueError("校对需要配置并开启大模型自动翻译")
    if script_id and script_path:
        raise ValueError("请只指定一种台本来源")
    if script_path:
        script_id = import_script(script_path, output_dir)["id"]
    return ProofreadingConfig(engines, load_script(output_dir, script_id) if script_id else ())
