import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from app.core.config import AppConfig
from app.parsers import extract_snapshot
from app.parsers.registry import GRAMMARS, grammar_for_path, grammar_inventory, parser_for_path
from app.repositories.ingest import ingest_directory


class ContentExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = AppConfig(data_dir=self.root / "data", max_file_bytes=2 * 1024 * 1024)
        self.source = self.root / "project"
        self.source.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def _ingest(self):
        return ingest_directory(self.source, self.config)

    def test_extracts_python_symbols_and_preserves_markdown_fences(self):
        (self.source / "README.md").write_text(
            "# راهنما\n\n```python\ndef example():\n    return 'سلام'\n```\n", encoding="utf-8"
        )
        (self.source / "src").mkdir()
        (self.source / "src" / "main.py").write_text(
            '"""نمونهٔ فارسی."""\nclass App(Base):\n    """کلاس."""\n    def run(self, value):\n        return helper(value)\n\ndef helper(value):\n    return value\n',
            encoding="utf-8",
        )
        result = extract_snapshot(self._ingest().snapshot_path, self.config)
        documents = [json.loads(line) for line in (result.output_path / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
        symbols = [json.loads(line) for line in (result.output_path / "symbols.jsonl").read_text(encoding="utf-8").splitlines()]
        relations = [json.loads(line) for line in (result.output_path / "relations.jsonl").read_text(encoding="utf-8").splitlines()]
        readme = next(item for item in documents if item["path"] == "README.md")
        self.assertIn("```python", readme["raw_text"])
        self.assertIn("def example()", readme["search_text"])
        names = {item["qualified_name"] for item in symbols}
        self.assertIn("App", names)
        self.assertIn("App.run", names)
        run_method = next(item for item in symbols if item["qualified_name"] == "App.run")
        self.assertEqual(run_method["kind"], "method")
        self.assertTrue(any(item["kind"] == "calls" and item["target"] == "helper" for item in relations))
        self.assertTrue(any(
            item["kind"] == "inherits" and item["source"] == "App" and item["target"] == "Base"
            for item in relations
        ))
        self.assertEqual(result.summary["documents"], 2)

    def test_tree_sitter_languages_use_installed_grammars_or_report_fallback(self):
        (self.source / "example.js").write_text(
            "export class Greeter {\n  // Method docs\n  greet(name) { return name.trim(); }\n}\nexport function greet(name) { return name.trim(); }\n",
            encoding="utf-8",
        )
        (self.source / "example.tsx").write_text("export function View() { return <div />; }\n", encoding="utf-8")
        (self.source / "example.rs").write_text("pub fn greet() { println!(\"hi\"); }\n", encoding="utf-8")
        (self.source / "unknown.xyz").write_text("متن فایل ناشناخته", encoding="utf-8")
        result = extract_snapshot(self._ingest().snapshot_path, self.config)
        coverage = json.loads((result.output_path / "coverage.json").read_text(encoding="utf-8"))
        files = {item["path"]: item for item in json.loads((result.output_path / "repo_map.json").read_text(encoding="utf-8"))["files"]}
        available = {item["language"] for item in coverage["grammars"] if item["status"] == "available"}
        for filename in ("example.js", "example.tsx", "example.rs"):
            language = {"example.js": "javascript", "example.tsx": "tsx", "example.rs": "rust"}[filename]
            if language in available:
                self.assertEqual(files[filename]["parser"], f"tree_sitter:{language}")
            else:
                self.assertEqual(files[filename]["status"], "fallback_text")
        self.assertGreaterEqual(len(coverage["grammars"]), 20)
        self.assertEqual(grammar_for_path("module.tsx").language, "tsx")
        self.assertEqual(files["unknown.xyz"]["parser"], "raw_text")
        self.assertEqual(files["unknown.xyz"]["status"], "fallback_text")
        review = json.loads((result.output_path / "review.json").read_text(encoding="utf-8"))["items"]
        self.assertTrue(any(item["path"] == "unknown.xyz" and item["reason"] == "grammar_not_configured" for item in review))
        symbols = [json.loads(line) for line in (result.output_path / "symbols.jsonl").read_text(encoding="utf-8").splitlines()]
        if "javascript" in available:
            js_symbols = [item for item in symbols if item["path"] == "example.js"]
            self.assertIn("Greeter.greet", {item["qualified_name"] for item in js_symbols})
            method = next(item for item in js_symbols if item["qualified_name"] == "Greeter.greet")
            self.assertEqual(method["docstring"], "// Method docs")

    def test_every_available_grammar_builds_a_parser(self):
        for spec in GRAMMARS:
            with self.subTest(language=spec.language):
                grammar, parser, error = parser_for_path(f"sample{spec.suffixes[0]}")
                self.assertEqual(grammar.language, spec.language)
                if parser is not None:
                    self.assertIsNone(error)
                    self.assertIsNotNone(parser.parse(b""))
                else:
                    self.assertIn(error, {"grammar_not_installed", "grammar_load_error"})

    def test_invalid_python_remains_searchable_and_is_reported(self):
        (self.source / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
        result = extract_snapshot(self._ingest().snapshot_path, self.config)
        review = json.loads((result.output_path / "review.json").read_text(encoding="utf-8"))["items"]
        documents = [json.loads(line) for line in (result.output_path / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(review[0]["reason"], "python_syntax_error")
        self.assertIn("def broken(:", documents[0]["raw_text"])
        self.assertEqual(documents[0]["status"], "syntax_error")

    def test_docx_is_ingested_and_extracted_with_stdlib_xml(self):
        docx = self.source / "brief.docx"
        with zipfile.ZipFile(docx, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>سلام از سند</w:t></w:r></w:p></w:body></w:document>',
            )
        ingested = self._ingest()
        entry = next(item for item in ingested.manifest["files"] if item["path"] == "brief.docx")
        self.assertEqual(entry["status"], "accepted")
        result = extract_snapshot(ingested.snapshot_path, self.config)
        document = json.loads((result.output_path / "documents.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(document["format"], "docx")
        self.assertIn("سلام از سند", document["raw_text"])

    def test_docx_errors_and_pdf_page_citations_are_isolated_in_review_report(self):
        (self.source / "bad.docx").write_bytes(b"PK\x03\x04not-a-real-docx")
        with zipfile.ZipFile(self.source / "unsafe.docx", "w") as archive:
            archive.writestr(
                "word/document.xml",
                '<!DOCTYPE w:document [<!ENTITY x "unsafe">]><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>&x;</w:t></w:r></w:p></w:body></w:document>',
            )
        try:
            from pypdf import PdfWriter
        except ImportError:
            self.skipTest("pypdf is unavailable")
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        with (self.source / "scan.pdf").open("wb") as handle:
            writer.write(handle)
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        text_writer = PdfWriter()
        text_page = text_writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
        font_ref = text_writer._add_object(font)
        text_page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 72 720 Td (Hello PDF) Tj ET")
        text_page[NameObject("/Contents")] = text_writer._add_object(stream)
        with (self.source / "text.pdf").open("wb") as handle:
            text_writer.write(handle)
        result = extract_snapshot(self._ingest().snapshot_path, self.config)
        review = json.loads((result.output_path / "review.json").read_text(encoding="utf-8"))["items"]
        reasons = {item["path"]: item["reason"] for item in review}
        self.assertEqual(reasons["bad.docx"], "docx_parse_error")
        self.assertEqual(reasons["unsafe.docx"], "docx_xml_unsafe_entities")
        self.assertEqual(reasons["scan.pdf"], "empty_or_scanned_pdf")
        documents = [json.loads(line) for line in (result.output_path / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
        pdf_doc = next(item for item in documents if item["path"] == "text.pdf")
        self.assertEqual(pdf_doc["page_start"], 1)
        self.assertIn("Hello PDF", pdf_doc["raw_text"])

    def test_output_is_versioned_and_reused_for_same_snapshot(self):
        (self.source / "one.txt").write_text("متن", encoding="utf-8")
        snapshot = self._ingest().snapshot_path
        first = extract_snapshot(snapshot, self.config)
        second = extract_snapshot(snapshot, self.config)
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        self.assertEqual(first.output_path, second.output_path)

    def test_tampered_snapshot_file_is_reviewed_and_not_parsed(self):
        (self.source / "module.py").write_text("def original(): pass\n", encoding="utf-8")
        snapshot = self._ingest().snapshot_path
        (snapshot / "source" / "module.py").write_text("def changed(): pass\n", encoding="utf-8")
        result = extract_snapshot(snapshot, self.config)
        review = json.loads((result.output_path / "review.json").read_text(encoding="utf-8"))["items"]
        self.assertEqual(review[0]["reason"], "snapshot_hash_mismatch")
        self.assertEqual(result.summary["symbols"], 0)


if __name__ == "__main__":
    unittest.main()
