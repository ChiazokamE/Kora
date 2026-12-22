from pathlib import Path
from typing import BinaryIO
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PyPdfError


class UnsupportedDocument(Exception):
    pass


class InvalidDocument(Exception):
    pass


def extract_document(filename: str, file: BinaryIO) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in {".md", ".markdown", ".pdf", ".docx"}:
        raise UnsupportedDocument("Supported formats are Markdown, PDF, and DOCX")

    if extension in {".md", ".markdown"}:
        try:
            text = file.read().decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidDocument("Could not read the document") from exc
    elif extension == ".pdf":
        try:
            pdf = PdfReader(file)
            if pdf.is_encrypted:
                raise InvalidDocument("Encrypted PDFs are not supported")
            text = "\n\n".join(page.extract_text() for page in pdf.pages)
        except PyPdfError as exc:
            raise InvalidDocument("Could not read the document") from exc
    else:
        try:
            document = Document(file)
            parts = []
            for block in document.iter_inner_content():
                if isinstance(block, Paragraph):
                    parts.append(block.text)
                elif isinstance(block, Table):
                    parts.extend(
                        "\t".join(cell.text for cell in row.cells) for row in block.rows
                    )
            text = "\n".join(parts)
        except (BadZipFile, PackageNotFoundError, KeyError, SyntaxError) as exc:
            raise InvalidDocument("Could not read the document") from exc

    if not text.strip():
        raise InvalidDocument("Document contains no extractable text")
    return text
