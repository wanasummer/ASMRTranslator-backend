"""Read text and Word scripts directly into immutable line tuples."""
from __future__ import annotations

import io
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from .text_decoder import decode_text

MAX_BYTES = 16 * 1024 * 1024


class ScriptError(ValueError):
    pass


def _word(data: bytes) -> str:
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            with archive.open("word/document.xml") as source:
                xml = source.read(MAX_BYTES + 1)
        if len(xml) > MAX_BYTES or b"<!DOCTYPE" in xml.replace(b"\0", b""):
            raise ScriptError("Word 正文过大或包含不支持的 XML 声明")
        tree = ElementTree.fromstring(xml)
    except (BadZipFile, KeyError, RuntimeError, ElementTree.ParseError, OSError) as error:
        raise ScriptError("无法读取 Word 正文，请检查文件或另存为未加密的 DOCX") from error
    parts = []
    for node in tree.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "p" and parts:
            parts.append("\n")
        elif tag == "t":
            parts.append(node.text or "")
        elif tag in ("br", "cr"):
            parts.append("\n")
        elif tag == "tab":
            parts.append("\t")
    return "".join(parts)


def extract_lines(data: bytes, suffix: str) -> tuple[str, ...]:
    if suffix == ".docx":
        text = _word(data)
    elif suffix in (".txt", ".md", ".text"):
        text = decode_text(data).text
    else:
        raise ScriptError("请选择 TXT、Markdown 或 Word (.docx) 台本，旧版 DOC 请先另存为 DOCX")
    # Some Word scripts put a whole conversation into one paragraph.
    lines = tuple(chunk.strip() for line in text.splitlines() if line.strip()
                  for chunk in (re.split(r"(?<=[。！？!?])", line) if len(line) > 300 else (line,))
                  if chunk.strip())
    if any(len(line) > 4096 for line in lines):
        raise ScriptError("台本有过长的连续文本，请按台词换行后重新导入")
    if not lines:
        raise ScriptError("台本没有可读取的文字，请检查正文是否为空或仅含图片")
    return lines


def read_script_file(path: str) -> tuple[str, ...]:
    """Read and validate a TXT, Markdown, or DOCX script directly from disk."""
    source = Path(path)
    with source.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ScriptError("台本文件不能超过 16 MiB")
    return extract_lines(data, source.suffix.lower())
