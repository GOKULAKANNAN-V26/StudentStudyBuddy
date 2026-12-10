from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

from docx import Document as WordDocument
from docx.opc.exceptions import PackageNotFoundError
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_FILE_TYPES = ("pdf", "txt", "md", "docx")


def uploaded_document_id(filename: str, content: bytes) -> str:
    safe_name = Path(filename).name
    return sha256(safe_name.casefold().encode("utf-8") + b"\0" + content).hexdigest()


def parse_uploaded_file(filename: str, content: bytes) -> list[Document]:
    """Extract text and source metadata from one supported study file."""
    safe_name = Path(filename).name
    extension = Path(safe_name).suffix.casefold()
    if extension not in {f".{file_type}" for file_type in SUPPORTED_FILE_TYPES}:
        supported = ", ".join(f".{file_type}" for file_type in SUPPORTED_FILE_TYPES)
        raise ValueError(f"Unsupported file type. Upload one of: {supported}.")
    if not content:
        raise ValueError("The uploaded file is empty.")

    document_id = uploaded_document_id(safe_name, content)
    metadata = {
        "source": safe_name,
        "document_id": document_id,
        "file_type": extension.lstrip(".").upper(),
    }

    if extension == ".pdf":
        try:
            pages = PdfReader(BytesIO(content)).pages
            documents = [
                Document(
                    page_content=text,
                    metadata={**metadata, "page": page_number},
                )
                for page_number, page in enumerate(pages, start=1)
                if (text := page.extract_text() or "").strip()
            ]
        except PdfReadError as error:
            raise ValueError(f"Could not read {safe_name} as a valid PDF.") from error
    elif extension in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as error:
            raise ValueError(f"{safe_name} must be encoded as UTF-8.") from error
        documents = [Document(page_content=text, metadata=metadata)] if text else []
    else:
        try:
            word_document = WordDocument(BytesIO(content))
        except (BadZipFile, PackageNotFoundError) as error:
            raise ValueError(f"Could not read {safe_name} as a valid DOCX file.") from error
        parts = [paragraph.text.strip() for paragraph in word_document.paragraphs]
        parts.extend(
            " | ".join(cell.text.strip() for cell in row.cells)
            for table in word_document.tables
            for row in table.rows
        )
        text = "\n".join(part for part in parts if part)
        documents = [Document(page_content=text, metadata=metadata)] if text else []

    if not documents:
        raise ValueError(
            f"No extractable text was found in {safe_name}. "
            "Scanned PDFs need OCR before they can be used."
        )
    return documents
