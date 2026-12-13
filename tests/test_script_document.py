from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from modules.script_document import ScriptError, extract_lines, import_script, load_script
from modules.storage import initialize_project


def docx(xml):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("word/document.xml", xml.encode())
    return data.getvalue()


class ScriptTests(unittest.TestCase):
    def test_docx_runs_breaks_and_table_paragraphs(self):
        raw = docx('<w:document xmlns:w="urn:word"><w:p><w:r><w:t>今日</w:t></w:r>'
                   '<w:r><w:t>は</w:t><w:br/><w:t>晴れ。</w:t></w:r></w:p>'
                   '<w:tbl><w:tr><w:tc><w:p><w:t>はい</w:t></w:p></w:tc></w:tr></w:tbl></w:document>')
        self.assertEqual(extract_lines(raw, ".docx"), ("今日は", "晴れ。", "はい"))

    def test_invalid_scripts(self):
        for data, ext in [(b"x", ".docx"), (b" ", ".txt"), (b"x", ".doc"),
                          (docx("<!DOCTYPE r><r/>"), ".docx")]:
            with self.assertRaises(ScriptError):
                extract_lines(data, ext)

    def test_import_persists_bytes_and_version_even_if_source_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "台本.txt"
            raw = "またね\r\n\n先生".encode("utf-16")
            source.write_bytes(raw)
            out = Path(tmp) / "generated"
            old = import_script(str(source), str(out))
            source.write_text("変更", encoding="utf-8")
            new = import_script(str(source), str(out))
            self.assertNotEqual(new["id"], old["id"])
            self.assertEqual(old["lineCount"], 2)
            self.assertEqual(load_script(out / "assets" / "音声", old["id"]), ("またね", "先生"))
            store = initialize_project(out)
            self.assertEqual(store.get("", f"scripts/{old['id']}/source.txt"), raw)
            with self.assertRaises(ScriptError):
                load_script(out, "../invalid")
