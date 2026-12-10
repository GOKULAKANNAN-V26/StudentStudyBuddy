from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile

from docx import Document as WordDocument
from docx.opc.exceptions import PackageNotFoundError
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .upload_validation import UploadLimits, get_upload_limits, validate_file_content

SUPPORTED_FILE_TYPES = ("pdf", "txt", "md", "docx")


def uploaded_document_id(filename: str, content: bytes) -> str:
    safe_name = Path(filename).name
    return sha256(safe_name.casefold().encode("utf-8") + b"\0" + content).hexdigest()


def parse_uploaded_file(
    filename: str,
    content: bytes,
    *,
    limits: UploadLimits | None = None,
    deadline: float | None = None,
) -> list[Document]:
    """Extract text and source metadata from one supported study file."""
    if deadline is not None and monotonic() > deadline:
        raise TimeoutError(f"Processing {filename} exceeded its time limit.")
    safe_name = Path(filename).name
    extension = Path(safe_name).suffix.casefold()
    selected_limits = limits or get_upload_limits()
    validate_file_content(safe_name, content, limits=selected_limits)

    document_id = uploaded_document_id(safe_name, content)
    metadata = {
        "source": safe_name,
        "document_id": document_id,
        "file_type": extension.lstrip(".").upper(),
    }

    if extension == ".pdf":
        try:
            pages = PdfReader(BytesIO(content)).pages
            if len(pages) > selected_limits.max_pdf_pages:
                raise ValueError(
                    f"{safe_name} exceeds the "
                    f"{selected_limits.max_pdf_pages}-page PDF limit."
                )
            documents = []
            extracted_bytes = 0
            for page_number, page in enumerate(pages, start=1):
                if deadline is not None and monotonic() > deadline:
                    raise TimeoutError(
                        f"Processing {safe_name} exceeded its time limit."
                    )
                text = page.extract_text() or ""
                extracted_bytes += len(text.encode("utf-8"))
                if extracted_bytes > selected_limits.max_extracted_text_bytes:
                    raise ValueError(
                        f"{safe_name} exceeds the extracted-text size limit."
                    )
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={**metadata, "page": page_number},
                        )
                    )
        except PdfReadError as error:
            raise ValueError(f"Could not read {safe_name} as a valid PDF.") from error
    elif extension in {".txt", ".md"}:
        text = content.decode("utf-8-sig").strip()
        if len(text.encode("utf-8")) > selected_limits.max_extracted_text_bytes:
            raise ValueError(f"{safe_name} exceeds the extracted-text size limit.")
        documents = [Document(page_content=text, metadata=metadata)] if text else []
    else:
        try:
            word_document = WordDocument(BytesIO(content))
        except (BadZipFile, PackageNotFoundError) as error:
            raise ValueError(f"Could not read {safe_name} as a valid DOCX file.") from error
        parts = []
        extracted_bytes = 0
        for paragraph in word_document.paragraphs:
            if deadline is not None and monotonic() > deadline:
                raise TimeoutError(f"Processing {safe_name} exceeded its time limit.")
            text = paragraph.text.strip()
            extracted_bytes += len(text.encode("utf-8"))
            if extracted_bytes > selected_limits.max_extracted_text_bytes:
                raise ValueError(
                    f"{safe_name} exceeds the extracted-text size limit."
                )
            if text:
                parts.append(text)
        for table in word_document.tables:
            for row in table.rows:
                if deadline is not None and monotonic() > deadline:
                    raise TimeoutError(
                        f"Processing {safe_name} exceeded its time limit."
                    )
                text = " | ".join(cell.text.strip() for cell in row.cells)
                extracted_bytes += len(text.encode("utf-8"))
                if extracted_bytes > selected_limits.max_extracted_text_bytes:
                    raise ValueError(
                        f"{safe_name} exceeds the extracted-text size limit."
                    )
                if text:
                    parts.append(text)
        text = "\n".join(part for part in parts if part)
        documents = [Document(page_content=text, metadata=metadata)] if text else []

    if not documents:
        raise ValueError(
            f"No extractable text was found in {safe_name}. "
            "Scanned PDFs need OCR before they can be used."
        )
    if deadline is not None and monotonic() > deadline:
        raise TimeoutError(f"Processing {safe_name} exceeded its time limit.")
    return documents
