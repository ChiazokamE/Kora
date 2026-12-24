import io
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from main import app
from services.document_chunking import ChunkingFailed, ChunkingNotConfigured


def make_pdf(text: str = "", password: str | None = None) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    if text:
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    if password:
        writer.encrypt(password)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        patcher = patch("controllers.ingest.chunk_document", side_effect=lambda text: [text])
        self.chunk_document = patcher.start()
        self.addCleanup(patcher.stop)

    def upload(self, filename: str, content: bytes):
        return self.client.post("/ingest", files={"file": (filename, content)})

    def test_extract_markdown(self):
        response = self.upload("notes.MD", "# Hello\nWorld".encode())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"filename": "notes.MD", "text": "# Hello\nWorld", "chunks": ["# Hello\nWorld"]},
        )

    def test_extract_pdf(self):
        response = self.upload("notes.pdf", make_pdf("Hello PDF"))
        self.assertEqual(response.status_code, 200)
        self.assertIn("Hello PDF", response.json()["text"])

    def test_extract_docx_paragraphs_and_tables_in_order(self):
        document = Document()
        document.add_paragraph("Before table")
        document.add_table(rows=1, cols=2).rows[0].cells[0].text = "Table content"
        document.add_paragraph("After table")
        output = io.BytesIO()
        document.save(output)
        response = self.upload("notes.docx", output.getvalue())
        self.assertEqual(response.status_code, 200)
        text = response.json()["text"]
        self.assertLess(text.index("Before table"), text.index("Table content"))
        self.assertLess(text.index("Table content"), text.index("After table"))

    def test_extract_multiple_files(self):
        response = self.client.post(
            "/ingest",
            files=[
                ("file", ("first.md", b"First")),
                ("file", ("second.pdf", make_pdf("Second"))),
            ],
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["errors"], [])
        self.assertEqual([result["filename"] for result in body["results"]], ["first.md", "second.pdf"])
        self.assertEqual(body["results"][0]["text"], "First")
        self.assertEqual(body["results"][0]["chunks"], ["First"])
        self.assertIn("Second", body["results"][1]["text"])
        self.assertEqual(self.chunk_document.call_count, 2)

    def test_partial_batch_reports_each_error(self):
        response = self.client.post(
            "/ingest",
            files=[
                ("file", ("valid.md", b"Valid")),
                ("file", ("legacy.doc", b"unsupported")),
                ("file", ("broken.md", b"\xff")),
                ("file", ("last.md", b"Last")),
            ],
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            body["results"],
            [
                {"filename": "valid.md", "text": "Valid", "chunks": ["Valid"]},
                {"filename": "last.md", "text": "Last", "chunks": ["Last"]},
            ],
        )
        self.assertEqual(
            body["errors"],
            [
                {"index": 1, "filename": "legacy.doc", "status_code": 415,
                 "detail": "Supported formats are Markdown, PDF, and DOCX"},
                {"index": 2, "filename": "broken.md", "status_code": 422,
                 "detail": "Could not read the document"},
            ],
        )

    def test_batch_with_only_invalid_files(self):
        response = self.client.post(
            "/ingest",
            files=[("file", ("bad.txt", b"bad")), ("file", ("empty.md", b""))],
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])
        self.assertEqual([error["status_code"] for error in response.json()["errors"]], [415, 422])

    def test_reject_unsupported_format(self):
        self.assertEqual(self.upload("notes.doc", b"legacy").status_code, 415)

    def test_reject_invalid_documents(self):
        output = io.BytesIO()
        with ZipFile(output, "w") as archive:
            archive.writestr("not-a-document", "test")
        cases = [
            ("notes.md", b"\xff"),
            ("notes.pdf", b"not a pdf"),
            ("notes.docx", b"not a docx"),
            ("notes.docx", output.getvalue()),
        ]
        for filename, content in cases:
            with self.subTest(filename=filename, content=content):
                self.assertEqual(self.upload(filename, content).status_code, 422)

    def test_reject_no_extractable_text(self):
        self.assertEqual(self.upload("blank.pdf", make_pdf()).status_code, 422)
        self.assertEqual(self.upload("blank.md", b" \n").status_code, 422)

    def test_reject_encrypted_pdf(self):
        self.assertEqual(self.upload("locked.pdf", make_pdf(password="secret")).status_code, 422)

    def test_file_is_required(self):
        self.assertEqual(self.client.post("/ingest").status_code, 422)

    def test_missing_groq_configuration(self):
        self.chunk_document.side_effect = ChunkingNotConfigured
        response = self.upload("notes.md", b"Valid")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "GROQ_API_KEY is not configured")

    def test_chunking_failure_is_reported_per_file(self):
        self.chunk_document.side_effect = [ChunkingFailed(), ["Second"]]
        response = self.client.post(
            "/ingest",
            files=[("file", ("first.md", b"First")), ("file", ("second.md", b"Second"))],
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["errors"], [
            {"index": 0, "filename": "first.md", "status_code": 502,
             "detail": "Groq chunking failed"},
        ])
        self.assertEqual(response.json()["results"][0]["chunks"], ["Second"])


if __name__ == "__main__":
    unittest.main()
