from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from modules.script_document import ScriptError, extract_lines, read_script_file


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

    def test_read_script_file_decodes_utf16_without_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "台本.txt"
            source.write_bytes("またね\r\n\n先生".encode("utf-16"))
            self.assertEqual(read_script_file(str(source)), ("またね", "先生"))
            docx_path = Path(tmp) / "台本.docx"
            docx_path.write_bytes(docx('<w:document xmlns:w="urn:word"><w:p><w:t>先輩。</w:t></w:p></w:document>'))
            self.assertEqual(read_script_file(str(docx_path)), ("先輩。",))
