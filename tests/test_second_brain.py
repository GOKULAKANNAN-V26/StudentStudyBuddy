import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from ai_rag.collection_service import (
    create_collection,
    delete_collection,
    move_document,
)
from ai_rag.conversation_service import (
    append_message,
    create_conversation,
    delete_conversation,
    list_messages,
    list_conversations,
    rename_conversation,
)
from ai_rag.document_registry import (
    document_storage_path,
    list_documents,
    mark_expired_processing_documents,
    reserve_document,
    renew_processing_lease,
    update_document_status,
)
from ai_rag.knowledge_service import (
    answer_in_workspace,
    delete_workspace_document,
    ingest_document,
    reconcile_workspace_documents,
    search_knowledge,
    update_document_deletion,
)
from ai_rag.memory_service import (
    create_memory,
    delete_memory,
    list_memories,
    suggest_memory,
)
from ai_rag.workspace_service import (
    database_connection,
    get_personal_workspace,
)


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), float(text.count(" ")), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), float(text.count(" ")), 1.0]


class SecondBrainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.database_path = self.root / "metadata.sqlite3"
        self.storage_root = self.root / "files"
        self.index_root = self.root / "indexes"
        self.workspace = get_personal_workspace(database_path=self.database_path)
        self.workspace_id = self.workspace["id"]
        self.owner_id = self.workspace["owner_id"]
        self.load_store_patch = patch(
            "ai_rag.knowledge_service.load_study_vector_store",
            side_effect=self._load_fake_store,
        )
        self.embedding_patch = patch(
            "ai_rag.knowledge_service.create_embeddings",
            return_value=FakeEmbeddings(),
        )
        self.index_path_patch = patch(
            "ai_rag.knowledge_service.study_index_path",
            side_effect=lambda workspace_id: (
                self.index_root / workspace_id / "vector_store.json"
            ),
        )
        self.load_store_patch.start()
        self.embedding_patch.start()
        self.index_path_patch.start()
        self.addCleanup(self.load_store_patch.stop)
        self.addCleanup(self.embedding_patch.stop)
        self.addCleanup(self.index_path_patch.stop)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _load_fake_store(self, index_path: Path, _task_type: str):
        _ = _task_type
        if not index_path.is_file():
            return None
        return InMemoryVectorStore.load(str(index_path), FakeEmbeddings())

    def _ingest(self, filename: str, content: bytes):
        return ingest_document(
            self.workspace_id,
            self.owner_id,
            filename,
            content,
            database_path=self.database_path,
            storage_root=self.storage_root,
        )

    def test_personal_workspace_survives_reopen_and_owners_are_isolated(self) -> None:
        reopened = get_personal_workspace(database_path=self.database_path)
        another_owner = get_personal_workspace(
            owner_id="another-local-user",
            database_path=self.database_path,
        )

        self.assertEqual(reopened["id"], self.workspace_id)
        self.assertNotEqual(another_owner["id"], self.workspace_id)
        with self.assertRaises(PermissionError):
            list_documents(
                self.workspace_id,
                another_owner["owner_id"],
                database_path=self.database_path,
            )

    def test_duplicate_upload_is_skipped_and_original_is_persisted(self) -> None:
        record, processed = self._ingest("biology.txt", b"Cell structure notes.")
        stored_path = document_storage_path(
            self.workspace_id,
            self.owner_id,
            record["id"],
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        duplicate, duplicate_processed = self._ingest(
            "renamed-biology.txt",
            b"Cell structure notes.",
        )

        self.assertTrue(processed)
        self.assertFalse(duplicate_processed)
        self.assertEqual(duplicate["id"], record["id"])
        self.assertEqual(stored_path.read_bytes(), b"Cell structure notes.")
        self.assertEqual(len(list_documents(
            self.workspace_id,
            self.owner_id,
            database_path=self.database_path,
        )), 1)

    def test_invalid_upload_is_rejected_before_document_reservation(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            self._ingest("notes.exe", b"not a study document")

        self.assertEqual(
            list_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            ),
            [],
        )

    def test_new_chat_and_reopened_workspace_reuse_index(self) -> None:
        record, _ = self._ingest(
            "climate.txt",
            b"Greenhouse gases trap heat in the atmosphere.",
        )
        conversation = create_conversation(
            self.workspace_id,
            self.owner_id,
            database_path=self.database_path,
        )
        reopened = get_personal_workspace(database_path=self.database_path)

        sources = search_knowledge(
            reopened["id"],
            reopened["owner_id"],
            "greenhouse gases",
            database_path=self.database_path,
        )

        self.assertTrue(sources)
        self.assertEqual(sources[0].metadata["document_id"], record["rag_document_id"])
        self.assertEqual(
            list_messages(
                self.workspace_id,
                self.owner_id,
                conversation["id"],
                database_path=self.database_path,
            ),
            [],
        )

    def test_collection_scope_and_document_deletion_preserve_other_sources(self) -> None:
        first, _ = self._ingest("biology.txt", b"Cells contain a nucleus.")
        second, _ = self._ingest("physics.txt", b"Gravity attracts objects with mass.")
        stored_first_path = document_storage_path(
            self.workspace_id,
            self.owner_id,
            first["id"],
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        collection = create_collection(
            self.workspace_id,
            self.owner_id,
            "Biology",
            database_path=self.database_path,
        )
        move_document(
            self.workspace_id,
            self.owner_id,
            first["id"],
            collection["id"],
            database_path=self.database_path,
        )

        scoped_sources = search_knowledge(
            self.workspace_id,
            self.owner_id,
            "objects with mass",
            collection_id=collection["id"],
            database_path=self.database_path,
        )
        delete_workspace_document(
            self.workspace_id,
            self.owner_id,
            first["id"],
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        remaining_sources = search_knowledge(
            self.workspace_id,
            self.owner_id,
            "gravity",
            database_path=self.database_path,
        )

        self.assertTrue(scoped_sources)
        self.assertTrue(
            all(source.metadata["document_id"] == first["rag_document_id"]
                for source in scoped_sources)
        )
        self.assertFalse(stored_first_path.exists())
        self.assertTrue(remaining_sources)
        self.assertEqual(remaining_sources[0].metadata["source"], "physics.txt")
        delete_collection(
            self.workspace_id,
            self.owner_id,
            collection["id"],
            database_path=self.database_path,
        )
        self.assertEqual(
            len(list_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            )),
            1,
        )
        self.assertNotEqual(first["id"], second["id"])

    def test_failed_document_can_be_retried_without_duplicate_record(self) -> None:
        record, should_process = reserve_document(
            self.workspace_id,
            self.owner_id,
            "notes.txt",
            b"Retry me",
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        update_document_status(
            self.workspace_id,
            self.owner_id,
            record["id"],
            "failed",
            error="Temporary embedding error",
            database_path=self.database_path,
        )

        retried, should_retry = reserve_document(
            self.workspace_id,
            self.owner_id,
            "notes.txt",
            b"Retry me",
            database_path=self.database_path,
            storage_root=self.storage_root,
        )

        self.assertTrue(should_process)
        self.assertTrue(should_retry)
        self.assertEqual(retried["id"], record["id"])
        self.assertEqual(retried["status"], "processing")

    def test_expired_processing_lease_is_recovered_and_retryable(self) -> None:
        record, should_process = reserve_document(
            self.workspace_id,
            self.owner_id,
            "lease.txt",
            b"Lease recovery notes",
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        self.assertTrue(should_process)
        lease_token = record["processing_token"]
        self.assertFalse(
            mark_expired_processing_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
                now=record["lease_expires_at"] - 1,
            )
        )
        self.assertTrue(
            renew_processing_lease(
                self.workspace_id,
                self.owner_id,
                record["id"],
                lease_token,
                database_path=self.database_path,
            )
        )
        with database_connection(self.database_path) as connection:
            lease_expiry = connection.execute(
                "SELECT lease_expires_at FROM documents WHERE id = ?",
                (record["id"],),
            ).fetchone()["lease_expires_at"]
        self.assertEqual(
            mark_expired_processing_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
                now=lease_expiry + 1,
            ),
            1,
        )

        retried, processed = self._ingest("lease.txt", b"Lease recovery notes")

        self.assertTrue(processed)
        self.assertEqual(retried["status"], "ready")
        self.assertNotEqual(retried["processing_token"], lease_token)

    def test_concurrent_document_ingestions_keep_both_index_updates(self) -> None:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    self._ingest,
                    "biology.txt",
                    b"Cells contain a nucleus.",
                ),
                executor.submit(
                    self._ingest,
                    "physics.txt",
                    b"Gravity attracts objects with mass.",
                ),
            ]
            records = [future.result(timeout=15)[0] for future in futures]

        index_path = self.index_root / self.workspace_id / "vector_store.json"
        indexed = InMemoryVectorStore.load(str(index_path), FakeEmbeddings())
        indexed_documents = {
            item["metadata"]["source"] for item in indexed.store.values()
        }
        self.assertEqual(indexed_documents, {"biology.txt", "physics.txt"})
        self.assertEqual(len(records), 2)

    def test_concurrent_ingestion_and_deletion_preserve_surviving_document(self) -> None:
        first, _ = self._ingest("first.txt", b"First document content.")

        with ThreadPoolExecutor(max_workers=2) as executor:
            delete_future = executor.submit(
                delete_workspace_document,
                self.workspace_id,
                self.owner_id,
                first["id"],
                database_path=self.database_path,
                storage_root=self.storage_root,
            )
            ingest_future = executor.submit(
                self._ingest,
                "second.txt",
                b"Second document content.",
            )
            delete_future.result(timeout=15)
            second, _ = ingest_future.result(timeout=15)

        sources = search_knowledge(
            self.workspace_id,
            self.owner_id,
            "Second document content",
            database_path=self.database_path,
        )
        self.assertTrue(sources)
        self.assertEqual(sources[0].metadata["source"], "second.txt")
        self.assertEqual(
            [item["id"] for item in list_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            )],
            [second["id"]],
        )

    def test_failed_vector_deletion_is_hidden_and_reconciled(self) -> None:
        document, _ = self._ingest("recover.txt", b"Delete recovery content.")
        stored_path = document_storage_path(
            self.workspace_id,
            self.owner_id,
            document["id"],
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        with patch(
            "ai_rag.study_library.save_vector_store",
            side_effect=OSError("simulated index write failure"),
        ):
            with self.assertRaisesRegex(OSError, "simulated"):
                delete_workspace_document(
                    self.workspace_id,
                    self.owner_id,
                    document["id"],
                    database_path=self.database_path,
                    storage_root=self.storage_root,
                )

        pending = list_documents(
            self.workspace_id,
            self.owner_id,
            database_path=self.database_path,
        )[0]
        self.assertEqual(pending["deletion_state"], "deleting")
        self.assertTrue(stored_path.is_file())
        self.assertEqual(
            search_knowledge(
                self.workspace_id,
                self.owner_id,
                "Delete recovery content",
                database_path=self.database_path,
            ),
            [],
        )

        self.assertEqual(
            reconcile_workspace_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
                storage_root=self.storage_root,
            ),
            [],
        )
        self.assertFalse(stored_path.exists())
        self.assertEqual(
            list_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            ),
            [],
        )

    def test_failed_deletion_metadata_update_is_reconciled(self) -> None:
        document, _ = self._ingest("db-recovery.txt", b"Database step recovery.")
        def fail_vector_step(*args, **kwargs):
            if kwargs.get("step") == "vectors_removed":
                raise sqlite3.OperationalError("simulated SQLite failure")
            return update_document_deletion(*args, **kwargs)

        with patch(
            "ai_rag.knowledge_service.update_document_deletion",
            side_effect=fail_vector_step,
        ):
            with self.assertRaisesRegex(sqlite3.OperationalError, "simulated"):
                delete_workspace_document(
                    self.workspace_id,
                    self.owner_id,
                    document["id"],
                    database_path=self.database_path,
                    storage_root=self.storage_root,
                )

        result = delete_workspace_document(
            self.workspace_id,
            self.owner_id,
            document["id"],
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        self.assertEqual(result["id"], document["id"])
        repeated = delete_workspace_document(
            self.workspace_id,
            self.owner_id,
            document["id"],
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        self.assertTrue(repeated["already_deleted"])

    def test_failed_original_file_deletion_is_recoverable(self) -> None:
        document, _ = self._ingest("file-recovery.txt", b"Original file recovery.")
        stored_path = document_storage_path(
            self.workspace_id,
            self.owner_id,
            document["id"],
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        with patch(
            "ai_rag.knowledge_service.delete_document_original",
            side_effect=OSError("simulated file deletion failure"),
        ):
            with self.assertRaisesRegex(OSError, "simulated"):
                delete_workspace_document(
                    self.workspace_id,
                    self.owner_id,
                    document["id"],
                    database_path=self.database_path,
                    storage_root=self.storage_root,
                )
        self.assertTrue(stored_path.is_file())

        recovered = reconcile_workspace_documents(
            self.workspace_id,
            self.owner_id,
            database_path=self.database_path,
            storage_root=self.storage_root,
        )
        self.assertEqual(recovered, [])
        self.assertFalse(stored_path.exists())

    def test_memory_suggestion_requires_explicit_save_and_is_persistent(self) -> None:
        class FakeModel:
            def invoke(self, _messages):
                _ = _messages
                return SimpleNamespace(
                    content="The learner prefers examples before equations."
                )

        with patch("ai_rag.memory_service.init_chat_model", return_value=FakeModel()):
            suggestion = suggest_memory(
                [{"role": "user", "content": "Show me examples before equations."}]
            )

        self.assertEqual(
            list_memories(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            ),
            [],
        )
        memory = create_memory(
            self.workspace_id,
            self.owner_id,
            "learning_preference",
            suggestion or "",
            database_path=self.database_path,
        )
        self.assertEqual(
            list_memories(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            )[0]["id"],
            memory["id"],
        )
        delete_memory(
            self.workspace_id,
            self.owner_id,
            memory["id"],
            database_path=self.database_path,
        )

    def test_workspace_answer_wraps_memories_without_replacing_rag_call(self) -> None:
        vector_store = InMemoryVectorStore(FakeEmbeddings())
        expected_answer = object()
        history = [{"role": "user", "content": "What is my study goal?"}]
        memories = [
            {
                "category": "learning_preference",
                "content": "The learner prefers short examples.",
            }
        ]
        with (
            patch(
                "ai_rag.knowledge_service._query_store",
                return_value=vector_store,
            ),
            patch(
                "ai_rag.knowledge_service.relevant_memories",
                return_value=memories,
            ),
            patch(
                "ai_rag.knowledge_service.answer_question",
                return_value=expected_answer,
            ) as answer_question,
        ):
            result = answer_in_workspace(
                self.workspace_id,
                self.owner_id,
                "What is my study goal?",
                "College Student",
                history=history,
                database_path=self.database_path,
            )

        self.assertIs(result, expected_answer)
        call = answer_question.call_args
        self.assertIs(call.args[1], vector_store)
        contextual_history = call.kwargs["history"]
        self.assertIn("Approved workspace memories", contextual_history[-2]["content"])
        self.assertIn("short examples", contextual_history[-2]["content"])
        self.assertEqual(contextual_history[-1]["role"], "assistant")

    def test_deleting_conversation_keeps_documents_and_memories(self) -> None:
        document, _ = self._ingest("notes.md", b"Important study notes.")
        memory = create_memory(
            self.workspace_id,
            self.owner_id,
            "project_context",
            "Preparing for exams.",
            database_path=self.database_path,
        )
        conversation = create_conversation(
            self.workspace_id,
            self.owner_id,
            database_path=self.database_path,
        )
        append_message(
            self.workspace_id,
            self.owner_id,
            conversation["id"],
            "user",
            "Summarize my notes.",
            database_path=self.database_path,
        )
        rename_conversation(
            self.workspace_id,
            self.owner_id,
            conversation["id"],
            "Study notes",
            database_path=self.database_path,
        )

        delete_conversation(
            self.workspace_id,
            self.owner_id,
            conversation["id"],
            database_path=self.database_path,
        )

        self.assertEqual(
            len(list_documents(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            )),
            1,
        )
        self.assertEqual(
            list_memories(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            )[0]["id"],
            memory["id"],
        )
        self.assertEqual(document["status"], "ready")
        self.assertEqual(
            list_conversations(
                self.workspace_id,
                self.owner_id,
                database_path=self.database_path,
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
