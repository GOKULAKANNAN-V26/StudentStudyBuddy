from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_pdf_text(pdf_path: str | Path) -> str:
    """Extract text from one PDF path."""
    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    reader = PdfReader(str(path))

    text_parts = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(text_parts)


def reader_multiple_pdfs(pdfs_paths: list[str | Path]) -> list[Document]:
    """Read explicitly supplied PDF paths into page-level documents."""
    docs: list[Document] = []

    for path in pdfs_paths:
        pdf_path = Path(path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        for page_number, page in enumerate(PdfReader(str(pdf_path)).pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": pdf_path.name, "page": page_number},
                    )
                )
    return docs