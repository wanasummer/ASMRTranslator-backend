"""Read text and Word scripts into immutable, project-local documents."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from .storage import initialize_project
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


def import_script(path: str, output_dir: str) -> dict:
    source = Path(path)
    with source.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ScriptError("台本文件不能超过 16 MiB")
    suffix = source.suffix.lower()
    digest = hashlib.sha256(suffix.encode() + b"\0" + data).hexdigest()
    store = initialize_project(output_dir)
    key = f"scripts/{digest}"
    store.put("", key + "/source" + suffix, data, "application/octet-stream")
    lines = extract_lines(data, suffix)
    text = "\n".join(lines)
    store.put("", key + "/text", text.encode(), "text/plain")
    return {"id": digest, "name": source.name, "lineCount": len(lines), "preview": text[:360]}


def load_script(output_dir: str, script_id: str) -> tuple[str, ...]:
    if not re.fullmatch("[0-9a-f]{64}", script_id):
        raise ScriptError("台本编号无效")
    data = initialize_project(output_dir).get("", f"scripts/{script_id}/text")
    if not data:
        raise ScriptError("项目中找不到台本，请重新导入")
    return tuple(data.decode().splitlines())
