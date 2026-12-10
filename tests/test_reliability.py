import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

from docx import Document as WordDocument
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from pypdf import PdfWriter

import ai_rag.study_library as study_library
from ai_rag.study_library import (
    VectorIndexCorruptionError,
    index_chunks,
    load_study_vector_store,
    save_vector_store,
)
from ai_rag.upload_validation import (
    UploadLimits,
    get_upload_limits,
    validate_file_content,
    validate_upload_batch,
)
from ai_rag.uploads import parse_uploaded_file
from ai_rag.vector_index_lock import vector_index_lock
from ai_rag.workspace_service import database_connection


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class FakeUploadedFile:
    def __init__(self, name: str, size: int) -> None:
        self.name = name
        self.size = size

    def getvalue(self) -> bytes:
        raise AssertionError("Batch validation should use metadata before reading.")


class SafeVectorIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.index_path = Path(self.temporary_directory.name) / "vector_store.json"
        self.embeddings = FakeEmbeddings()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _store_with_document(self, document_id: str, text: str) -> InMemoryVectorStore:
        store = InMemoryVectorStore(self.embeddings)
        store.add_documents(
            [
                Document(
                    page_content=text,
                    metadata={"source": f"{document_id}.txt", "document_id": document_id},
                )
            ],
            ids=[document_id],
        )
        return store

    def test_existing_langchain_json_format_loads_without_conversion(self) -> None:
        original = self._store_with_document("legacy", "Existing JSON format.")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        original.dump(str(self.index_path))

        loaded = load_study_vector_store(
            self.index_path,
            "RETRIEVAL_QUERY",
            embeddings=self.embeddings,
        )

        self.assertIsNotNone(loaded)
        self.assertEqual(list(loaded.store), ["legacy"])
        self.assertEqual(loaded.store["legacy"]["metadata"]["source"], "legacy.txt")

    def test_temporary_write_failure_preserves_current_index(self) -> None:
        original = self._store_with_document("one", "Original indexed passage.")
        save_vector_store(original, self.index_path)
        changed = self._store_with_document("two", "New indexed passage.")

        with patch.object(
            InMemoryVectorStore,
            "dump",
            side_effect=OSError("simulated temporary write failure"),
        ):
            with self.assertRaisesRegex(OSError, "temporary write"):
                save_vector_store(changed, self.index_path)

        loaded = load_study_vector_store(
            self.index_path,
            "RETRIEVAL_QUERY",
            embeddings=self.embeddings,
        )
        self.assertEqual(set(loaded.store), {"one"})

    def test_invalid_temporary_json_preserves_current_index(self) -> None:
        original = self._store_with_document("one", "Original indexed passage.")
        save_vector_store(original, self.index_path)
        changed = self._store_with_document("two", "New indexed passage.")

        def write_invalid_json(_, temporary_path: str) -> None:
            Path(temporary_path).write_text("{invalid", encoding="utf-8")

        with patch.object(InMemoryVectorStore, "dump", write_invalid_json):
            with self.assertRaises(VectorIndexCorruptionError):
                save_vector_store(changed, self.index_path)

        loaded = load_study_vector_store(
            self.index_path,
            "RETRIEVAL_QUERY",
            embeddings=self.embeddings,
        )
        self.assertEqual(set(loaded.store), {"one"})
        self.assertFalse(list(self.index_path.parent.glob("*.tmp")))

    def test_atomic_replace_failure_keeps_primary_and_backup_valid(self) -> None:
        original = self._store_with_document("one", "Original indexed passage.")
        save_vector_store(original, self.index_path)
        changed = self._store_with_document("two", "New indexed passage.")
        replace = os.replace

        def fail_primary_replace(source, destination) -> None:
            if Path(destination) == self.index_path:
                raise OSError("simulated atomic replace failure")
            replace(source, destination)

        with patch.object(study_library.os, "replace", side_effect=fail_primary_replace):
            with self.assertRaisesRegex(OSError, "atomic replace"):
                save_vector_store(changed, self.index_path)

        for path in (self.index_path, self.index_path.with_suffix(".json.bak")):
            loaded = InMemoryVectorStore.load(str(path), self.embeddings)
            self.assertEqual(set(loaded.store), {"one"})

    def test_corrupt_primary_recovers_last_valid_backup(self) -> None:
        original = self._store_with_document("one", "Original indexed passage.")
        save_vector_store(original, self.index_path)
        updated = InMemoryVectorStore.load(str(self.index_path), self.embeddings)
        updated.add_documents(
            [
                Document(
                    page_content="Second indexed passage.",
                    metadata={"source": "two.txt", "document_id": "two"},
                )
            ],
            ids=["two"],
        )
        save_vector_store(updated, self.index_path)
        self.index_path.write_text("{corrupt", encoding="utf-8")

        recovered = load_study_vector_store(
            self.index_path,
            "RETRIEVAL_QUERY",
            embeddings=self.embeddings,
        )

        self.assertEqual(set(recovered.store), {"one"})
        restored = InMemoryVectorStore.load(str(self.index_path), self.embeddings)
        self.assertEqual(set(restored.store), {"one"})

    def test_corrupt_index_without_valid_backup_fails_explicitly(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text("{corrupt", encoding="utf-8")

        with self.assertRaises(VectorIndexCorruptionError):
            load_study_vector_store(
                self.index_path,
                "RETRIEVAL_QUERY",
                embeddings=self.embeddings,
            )

    def test_sequential_additions_retain_existing_documents(self) -> None:
        store = InMemoryVectorStore(self.embeddings)
        first = Document(
            page_content="First indexed passage.",
            metadata={"source": "first.txt", "document_id": "first"},
        )
        second = Document(
            page_content="Second indexed passage.",
            metadata={"source": "second.txt", "document_id": "second"},
        )

        self.assertEqual(index_chunks([first], store, self.index_path), 1)
        self.assertEqual(index_chunks([second], store, self.index_path), 1)
        self.assertEqual(index_chunks([first], store, self.index_path), 0)

        loaded = load_study_vector_store(
            self.index_path,
            "RETRIEVAL_QUERY",
            embeddings=self.embeddings,
        )
        sources = {
            item["metadata"]["source"] for item in loaded.store.values()
        }
        self.assertEqual(sources, {"first.txt", "second.txt"})
        self.assertEqual(len(loaded.store), 2)

    def test_workspace_lock_releases_after_exception(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with vector_index_lock(self.index_path):
                raise RuntimeError("test failure")

        with vector_index_lock(self.index_path):
            pass

    def test_workspace_locks_are_isolated(self) -> None:
        first_path = self.index_path.parent / "first" / "vector_store.json"
        second_path = self.index_path.parent / "second" / "vector_store.json"
        entered = Event()
        release = Event()

        def hold_first_workspace() -> None:
            with vector_index_lock(first_path):
                entered.set()
                release.wait(timeout=5)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(hold_first_workspace)
            self.assertTrue(entered.wait(timeout=5))
            with vector_index_lock(second_path):
                pass
            release.set()
            future.result(timeout=5)

    def test_workspace_lock_serializes_other_processes(self) -> None:
        started = self.index_path.parent / "child-started"
        acquired = self.index_path.parent / "child-acquired"
        script = (
            "import sys\n"
            "from pathlib import Path\n"
            "from ai_rag.vector_index_lock import vector_index_lock\n"
            "index_path = Path(sys.argv[1])\n"
            "Path(sys.argv[2]).write_text('started', encoding='utf-8')\n"
            "with vector_index_lock(index_path):\n"
            "    Path(sys.argv[3]).write_text('acquired', encoding='utf-8')\n"
        )
        process = None
        try:
            with vector_index_lock(self.index_path):
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        script,
                        str(self.index_path),
                        str(started),
                        str(acquired),
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                deadline = time.monotonic() + 10
                while not started.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(started.exists())
                time.sleep(0.15)
                self.assertFalse(acquired.exists())

            stdout, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, f"{stdout}\n{stderr}")
            self.assertTrue(acquired.exists())
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                process.communicate(timeout=5)


class UploadValidationTests(unittest.TestCase):
    def test_batch_uses_metadata_to_reject_before_reading_contents(self) -> None:
        limits = UploadLimits(max_file_bytes=4, max_batch_bytes=6)
        with self.assertRaisesRegex(ValueError, "per-file"):
            validate_upload_batch(
                [FakeUploadedFile("large.txt", 5)],
                limits=limits,
            )

    def test_batch_limits_file_count_and_combined_size(self) -> None:
        limits = UploadLimits(
            max_file_bytes=4,
            max_batch_bytes=6,
            max_files_per_batch=2,
        )
        self.assertEqual(
            validate_upload_batch(
                [FakeUploadedFile("one.txt", 3), FakeUploadedFile("two.md", 3)],
                limits=limits,
            ),
            6,
        )
        with self.assertRaisesRegex(ValueError, "combined upload"):
            validate_upload_batch(
                [FakeUploadedFile("one.txt", 4), FakeUploadedFile("two.md", 3)],
                limits=limits,
            )
        with self.assertRaisesRegex(ValueError, "at most 2 files"):
            validate_upload_batch(
                [
                    FakeUploadedFile("one.txt", 1),
                    FakeUploadedFile("two.md", 1),
                    FakeUploadedFile("three.txt", 1),
                ],
                limits=limits,
            )

    def test_supported_extensions_and_content_signatures_are_checked(self) -> None:
        limits = UploadLimits()
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            validate_file_content("notes.exe", b"payload", limits=limits)
        with self.assertRaisesRegex(ValueError, "PDF signature"):
            validate_file_content("notes.pdf", b"not a pdf", limits=limits)
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            validate_file_content("notes.txt", b"\xff", limits=limits)
        with self.assertRaisesRegex(ValueError, "binary text"):
            validate_file_content("notes.md", b"binary\0text", limits=limits)

    def test_extracted_text_limit_is_enforced(self) -> None:
        limits = UploadLimits(max_file_bytes=10, max_extracted_text_bytes=3)
        with self.assertRaisesRegex(ValueError, "extracted-text"):
            parse_uploaded_file("notes.txt", b"four", limits=limits)

    def test_pdf_page_limit_is_checked_before_text_extraction(self) -> None:
        buffer = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.add_blank_page(width=72, height=72)
        writer.write(buffer)
        limits = UploadLimits(max_pdf_pages=1)

        with self.assertRaisesRegex(ValueError, "1-page PDF limit"):
            parse_uploaded_file("many-pages.pdf", buffer.getvalue(), limits=limits)

    def test_docx_decompressed_size_limit_is_enforced(self) -> None:
        buffer = BytesIO()
        document = WordDocument()
        document.add_paragraph("long text " * 200)
        document.save(buffer)
        limits = UploadLimits(
            max_file_bytes=1024 * 1024,
            max_docx_uncompressed_bytes=100,
        )

        with self.assertRaisesRegex(ValueError, "DOCX processing limit"):
            validate_file_content("large.docx", buffer.getvalue(), limits=limits)

    def test_expired_processing_deadline_is_reported(self) -> None:
        with self.assertRaisesRegex(TimeoutError, "time limit"):
            parse_uploaded_file(
                "notes.txt",
                b"valid text",
                deadline=time.monotonic() - 1,
            )

    def test_upload_environment_settings_are_validated(self) -> None:
        with patch.dict(os.environ, {"STUDY_MAX_FILE_MB": "0"}):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                get_upload_limits()


class WorkspaceMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "metadata.sqlite3"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_v1_database_migrates_additively_and_preserves_documents(self) -> None:
        connection = sqlite3.connect(str(self.database_path))
        connection.executescript(
            """
            CREATE TABLE users (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE workspaces (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                kind TEXT NOT NULL CHECK (kind IN ('personal')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (owner_id, kind)
            );
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                content_hash TEXT NOT NULL,
                rag_document_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL CHECK (file_size >= 0),
                storage_path TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
                chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
                error TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                indexed_at TEXT,
                UNIQUE (workspace_id, content_hash),
                UNIQUE (workspace_id, rag_document_id),
                UNIQUE (id, workspace_id)
            );
            INSERT INTO users (id) VALUES ('owner');
            INSERT INTO workspaces (id, owner_id, name, kind)
                VALUES ('workspace', 'owner', 'Personal Study Space', 'personal');
            INSERT INTO documents (
                id, workspace_id, content_hash, rag_document_id, filename,
                file_type, file_size, storage_path, status, chunk_count
            ) VALUES (
                'document', 'workspace', 'hash', 'rag-id', 'notes.txt',
                'TXT', 12, 'workspace/hash', 'ready', 2
            );
            PRAGMA user_version = 1;
            """
        )
        connection.commit()
        connection.close()

        with database_connection(self.database_path) as migrated:
            row = migrated.execute(
                "SELECT id, filename, status, chunk_count FROM documents"
            ).fetchone()
            columns = {
                item["name"]
                for item in migrated.execute("PRAGMA table_info(documents)")
            }
            version = migrated.execute("PRAGMA user_version").fetchone()[0]

        self.assertEqual(
            dict(row),
            {
                "id": "document",
                "filename": "notes.txt",
                "status": "ready",
                "chunk_count": 2,
            },
        )
        self.assertTrue(
            {
                "processing_token",
                "processing_started_at",
                "lease_expires_at",
                "deletion_state",
                "deletion_step",
                "deletion_error",
            }.issubset(columns)
        )
        self.assertEqual(version, 2)

    def test_database_from_newer_schema_is_not_downgraded(self) -> None:
        connection = sqlite3.connect(str(self.database_path))
        connection.execute("PRAGMA user_version = 99")
        connection.commit()
        connection.close()

        with self.assertRaisesRegex(RuntimeError, "newer application version"):
            with database_connection(self.database_path):
                pass


if __name__ == "__main__":
    unittest.main()
