import os
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, Iterable


_MIB = 1024 * 1024


@dataclass(frozen=True)
class UploadLimits:
    max_file_bytes: int = 25 * _MIB
    max_batch_bytes: int = 50 * _MIB
    max_files_per_batch: int = 10
    max_extracted_text_bytes: int = 20 * _MIB
    max_pdf_pages: int = 500
    max_docx_uncompressed_bytes: int = 50 * _MIB
    max_processing_seconds: int = 15 * 60


def _positive_setting(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def get_upload_limits() -> UploadLimits:
    """Read upload policy from environment so .env values are honored at runtime."""
    return UploadLimits(
        max_file_bytes=_positive_setting("STUDY_MAX_FILE_MB", 25) * _MIB,
        max_batch_bytes=_positive_setting("STUDY_MAX_BATCH_MB", 50) * _MIB,
        max_files_per_batch=_positive_setting("STUDY_MAX_FILES_PER_BATCH", 10),
        max_extracted_text_bytes=(
            _positive_setting("STUDY_MAX_EXTRACTED_TEXT_MB", 20) * _MIB
        ),
        max_pdf_pages=_positive_setting("STUDY_MAX_PDF_PAGES", 500),
        max_docx_uncompressed_bytes=(
            _positive_setting("STUDY_MAX_DOCX_UNCOMPRESSED_MB", 50) * _MIB
        ),
        max_processing_seconds=_positive_setting(
            "STUDY_MAX_PROCESSING_SECONDS",
            15 * 60,
        ),
    )


def validate_filename_and_size(
    filename: str,
    size: int,
    *,
    limits: UploadLimits | None = None,
) -> None:
    selected_limits = limits or get_upload_limits()
    safe_filename = Path(filename).name
    if not safe_filename:
        raise ValueError("A filename is required.")
    extension = Path(safe_filename).suffix.casefold()
    if extension not in {".pdf", ".txt", ".md", ".docx"}:
        raise ValueError("Unsupported file type. Upload PDF, DOCX, TXT, or MD.")
    if size < 1:
        raise ValueError(f"{safe_filename} is empty.")
    if size > selected_limits.max_file_bytes:
        limit_mb = ceil(selected_limits.max_file_bytes / _MIB)
        raise ValueError(
            f"{safe_filename} exceeds the {limit_mb} MB per-file upload limit."
        )


def validate_upload_batch(
    uploaded_files: Iterable[Any],
    *,
    limits: UploadLimits | None = None,
) -> int:
    selected_limits = limits or get_upload_limits()
    files = list(uploaded_files)
    if len(files) > selected_limits.max_files_per_batch:
        raise ValueError(
            "Upload at most "
            f"{selected_limits.max_files_per_batch} files in one batch."
        )
    total_bytes = 0
    for uploaded_file in files:
        filename = str(getattr(uploaded_file, "name", ""))
        size = getattr(uploaded_file, "size", None)
        if size is None:
            getvalue = getattr(uploaded_file, "getvalue", None)
            if not callable(getvalue):
                raise ValueError("Could not determine an uploaded file's size.")
            size = len(getvalue())
        validate_filename_and_size(filename, int(size), limits=selected_limits)
        total_bytes += int(size)
    if total_bytes > selected_limits.max_batch_bytes:
        limit_mb = ceil(selected_limits.max_batch_bytes / _MIB)
        raise ValueError(
            f"The combined upload exceeds the {limit_mb} MB batch limit."
        )
    return total_bytes


def validate_file_content(
    filename: str,
    content: bytes,
    *,
    limits: UploadLimits | None = None,
) -> None:
    selected_limits = limits or get_upload_limits()
    validate_filename_and_size(filename, len(content), limits=selected_limits)
    extension = Path(filename).suffix.casefold()
    if extension == ".pdf":
        if b"%PDF-" not in content[:1024]:
            raise ValueError(f"{filename} does not contain a valid PDF signature.")
    elif extension == ".docx":
        from io import BytesIO
        from zipfile import BadZipFile, ZipFile

        if not content.startswith(b"PK"):
            raise ValueError(f"{filename} does not contain a valid DOCX package.")
        try:
            with ZipFile(BytesIO(content)) as archive:
                entries = archive.infolist()
                uncompressed_size = sum(entry.file_size for entry in entries)
                required_entries = {item.filename for item in entries}
        except BadZipFile as error:
            raise ValueError(f"{filename} is not a valid DOCX package.") from error
        if uncompressed_size > selected_limits.max_docx_uncompressed_bytes:
            limit_mb = ceil(selected_limits.max_docx_uncompressed_bytes / _MIB)
            raise ValueError(
                f"{filename} expands beyond the {limit_mb} MB DOCX processing limit."
            )
        if not {
            "[Content_Types].xml",
            "word/document.xml",
        }.issubset(required_entries):
            raise ValueError(f"{filename} is missing required DOCX content.")
    else:
        try:
            decoded = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"{filename} must be encoded as UTF-8.") from error
        if "\0" in decoded:
            raise ValueError(f"{filename} contains unsupported binary text.")


def max_upload_size_megabytes() -> int:
    return ceil(get_upload_limits().max_file_bytes / _MIB)
