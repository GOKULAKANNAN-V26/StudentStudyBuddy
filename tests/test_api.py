import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from ai_rag.agent import StudyAnswer
from ai_rag.api.config import ApiSettings
from ai_rag.api.dependencies import build_service_modules
from ai_rag.api.main import create_app
from ai_rag.api.conversations import ChatMessageCreate, stream_workspace_message
from ai_rag.workspace_service import get_personal_workspace


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), float(text.count(" ")), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), float(text.count(" ")), 1.0]


class ApiHealthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "metadata.sqlite3"
        workspace = get_personal_workspace(database_path=self.database_path)
        self.settings = ApiSettings(
            database_path=self.database_path,
            owner_id=workspace["owner_id"],
        )
        self.client = TestClient(create_app(self.settings))

    def tearDown(self) -> None:
        self.client.close()
        self.temporary_directory.cleanup()

    def test_liveness_endpoint(self) -> None:
        response = self.client.get("/api/v1/health/live")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "live"})

    def test_readiness_endpoint_with_existing_local_workspace(self) -> None:
        response = self.client.get("/api/v1/health/ready")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ready"})

    def test_readiness_failure_does_not_create_database(self) -> None:
        missing_path = self.database_path.parent / "not-created.sqlite3"
        app = create_app(
            ApiSettings(
                database_path=missing_path,
                owner_id=self.settings.owner_id,
            )
        )
        with TestClient(app) as client:
            response = client.get("/api/v1/health/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {
                "error": {
                    "code": "workspace_unavailable",
                    "message": "The local workspace database is not available.",
                }
            },
        )
        self.assertFalse(missing_path.exists())

    def test_readiness_failure_when_workspace_has_not_been_initialized(self) -> None:
        uninitialized_path = self.database_path.parent / "uninitialized.sqlite3"
        uninitialized_path.touch()
        app = create_app(
            ApiSettings(
                database_path=uninitialized_path,
                owner_id=self.settings.owner_id,
            )
        )
        with TestClient(app) as client:
            response = client.get("/api/v1/health/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "workspace_unavailable")

    def test_api_host_configuration_rejects_non_loopback_addresses(self) -> None:
        with patch.dict("os.environ", {"STUDY_API_HOST": "0.0.0.0"}):
            with self.assertRaisesRegex(ValueError, "loopback"):
                ApiSettings.from_environment()

    def test_service_registry_exposes_existing_services_without_streamlit_app(self) -> None:
        services = build_service_modules()

        self.assertEqual(
            {
                services.knowledge.__name__,
                services.workspace.__name__,
                services.documents.__name__,
                services.conversations.__name__,
                services.collections.__name__,
                services.memories.__name__,
            },
            {
                "ai_rag.knowledge_service",
                "ai_rag.workspace_service",
                "ai_rag.document_registry",
                "ai_rag.conversation_service",
                "ai_rag.collection_service",
                "ai_rag.memory_service",
            },
        )


class ApiDocumentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.database_path = self.root / "metadata.sqlite3"
        self.storage_root = self.root / "files"
        self.index_root = self.root / "indexes"
        workspace = get_personal_workspace(database_path=self.database_path)
        self.settings = ApiSettings(
            database_path=self.database_path,
            storage_root=self.storage_root,
            owner_id=workspace["owner_id"],
        )
        self.embedding_patches = [
            patch(
                "ai_rag.knowledge_service.create_embeddings",
                return_value=FakeEmbeddings(),
            ),
            patch(
                "ai_rag.study_library.create_embeddings",
                return_value=FakeEmbeddings(),
            ),
            patch(
                "ai_rag.knowledge_service.study_index_path",
                side_effect=lambda workspace_id: (
                    self.index_root / workspace_id / "vector_store.json"
                ),
            ),
        ]
        for embedding_patch in self.embedding_patches:
            embedding_patch.start()
        self.client = TestClient(create_app(self.settings))

    def tearDown(self) -> None:
        self.client.close()
        for embedding_patch in self.embedding_patches:
            embedding_patch.stop()
        self.temporary_directory.cleanup()

    def _upload(self, filename: str = "biology.txt", content: bytes | None = None):
        return self.client.post(
            "/api/v1/documents",
            files=[
                (
                    "files",
                    (
                        filename,
                        (
                            content
                            if content is not None
                            else b"Cells contain genetic material."
                        ),
                        "text/plain",
                    ),
                )
            ],
        )

    def test_upload_and_duplicate_preserve_document_id(self) -> None:
        created = self._upload()

        self.assertEqual(created.status_code, 201)
        first = created.json()["documents"][0]
        self.assertEqual(first["status"], "ready")
        self.assertFalse(first["duplicate"])
        self.assertNotIn("storage_path", first)
        self.assertNotIn("workspace_id", first)
        self.assertNotIn("owner_id", first)

        duplicate = self._upload()

        self.assertEqual(duplicate.status_code, 200)
        second = duplicate.json()["documents"][0]
        self.assertEqual(second["id"], first["id"])
        self.assertTrue(second["duplicate"])
        self.assertEqual(
            len(self.client.get("/api/v1/documents").json()["documents"]),
            1,
        )

    def test_batch_upload_processes_each_document(self) -> None:
        response = self.client.post(
            "/api/v1/documents",
            files=[
                ("files", ("biology.txt", b"Cell biology notes.", "text/plain")),
                ("files", ("physics.md", b"Newtonian mechanics notes.", "text/markdown")),
            ],
        )

        self.assertEqual(response.status_code, 201)
        documents = response.json()["documents"]
        self.assertEqual(len(documents), 2)
        self.assertTrue(all(document["status"] == "ready" for document in documents))
        self.assertEqual(
            len(self.client.get("/api/v1/documents").json()["documents"]),
            2,
        )

    def test_invalid_upload_is_rejected_without_creating_a_record(self) -> None:
        unsupported = self._upload("notes.exe", b"not a study document")
        invalid_pdf = self._upload("notes.pdf", b"not a PDF")

        self.assertEqual(unsupported.status_code, 400)
        self.assertEqual(unsupported.json()["error"]["code"], "invalid_upload")
        self.assertEqual(invalid_pdf.status_code, 400)
        self.assertEqual(
            self.client.get("/api/v1/documents").json()["documents"],
            [],
        )

    def test_list_retrieve_and_delete_document(self) -> None:
        uploaded = self._upload()
        document = uploaded.json()["documents"][0]
        document_id = document["id"]

        listed = self.client.get("/api/v1/documents")
        retrieved = self.client.get(f"/api/v1/documents/{document_id}")
        deleted = self.client.delete(f"/api/v1/documents/{document_id}")

        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["documents"][0]["id"], document_id)
        self.assertEqual(retrieved.status_code, 200)
        self.assertEqual(retrieved.json()["id"], document_id)
        for payload in (listed.json()["documents"][0], retrieved.json()):
            self.assertNotIn("storage_path", payload)
            self.assertNotIn("content_hash", payload)
            self.assertNotIn("owner_id", payload)
            self.assertNotIn("workspace_id", payload)
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["status"], "deleted")
        self.assertEqual(
            self.client.get(f"/api/v1/documents/{document_id}").status_code,
            404,
        )

    def test_upload_count_limit_is_enforced(self) -> None:
        with patch.dict("os.environ", {"STUDY_MAX_FILES_PER_BATCH": "1"}):
            response = self.client.post(
                "/api/v1/documents",
                files=[
                    ("files", ("one.txt", b"one", "text/plain")),
                    ("files", ("two.txt", b"two", "text/plain")),
                ],
            )

        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["code"], "upload_too_large")
        self.assertEqual(
            self.client.get("/api/v1/documents").json()["documents"],
            [],
        )

    def test_processing_failure_returns_safe_status_without_internal_details(self) -> None:
        message = "C:\\private\\storage\\document.pdf GOOGLE_API_KEY=secret"
        with patch(
            "ai_rag.knowledge_service.ingest_document",
            side_effect=RuntimeError(message),
        ):
            with self.assertLogs("ai_rag.api.documents", level="ERROR"):
                response = self._upload()

        payload = response.json()["documents"][0]
        self.assertEqual(response.status_code, 207)
        self.assertEqual(payload["status"], "failed")
        self.assertIn("retry", payload["error"])
        self.assertNotIn("private", response.text)
        self.assertNotIn("secret", response.text)

    def test_client_owner_and_workspace_fields_do_not_change_scope(self) -> None:
        response = self.client.post(
            "/api/v1/documents",
            data={"owner_id": "attacker", "workspace_id": "other-workspace"},
            files=[
                ("files", ("biology.txt", b"Cells contain genetic material.", "text/plain"))
            ],
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            len(self.client.get("/api/v1/documents").json()["documents"]),
            1,
        )


class ApiConversationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "metadata.sqlite3"
        workspace = get_personal_workspace(database_path=self.database_path)
        self.settings = ApiSettings(
            database_path=self.database_path,
            owner_id=workspace["owner_id"],
        )
        self.client = TestClient(create_app(self.settings))

    def tearDown(self) -> None:
        self.client.close()
        self.temporary_directory.cleanup()

    def _create_conversation(self, title: str = "New chat") -> dict:
        response = self.client.post(
            "/api/v1/conversations",
            json={"title": title},
        )
        self.assertEqual(response.status_code, 201)
        return response.json()

    def test_create_conversation_without_request_body(self) -> None:
        response = self.client.post("/api/v1/conversations")

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["title"], "New chat")

    @staticmethod
    def _events(response) -> list[tuple[str, dict]]:
        events = []
        for block in response.text.strip().split("\n\n"):
            lines = block.splitlines()
            name = next(line[7:] for line in lines if line.startswith("event: "))
            data = next(line[6:] for line in lines if line.startswith("data: "))
            events.append((name, json.loads(data)))
        return events

    def test_create_list_retrieve_rename_and_delete_conversation(self) -> None:
        created = self._create_conversation("Biology review")
        conversation_id = created["id"]

        listed = self.client.get("/api/v1/conversations")
        retrieved = self.client.get(f"/api/v1/conversations/{conversation_id}")
        renamed = self.client.patch(
            f"/api/v1/conversations/{conversation_id}",
            json={"title": "Cell biology"},
        )
        deleted = self.client.delete(f"/api/v1/conversations/{conversation_id}")

        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["conversations"][0]["id"], conversation_id)
        self.assertEqual(retrieved.status_code, 200)
        self.assertEqual(retrieved.json()["title"], "Biology review")
        self.assertEqual(renamed.status_code, 200)
        self.assertEqual(renamed.json()["title"], "Cell biology")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(
            self.client.get(f"/api/v1/conversations/{conversation_id}").status_code,
            404,
        )

    def test_successful_stream_persists_messages_and_source_citations(self) -> None:
        conversation = self._create_conversation()
        source = Document(
            page_content="Mitochondria produce most cellular ATP.",
            metadata={
                "source": r"C:\private\biology.pdf",
                "page": 7,
                "document_id": "internal-document-id",
            },
        )
        answer = StudyAnswer(
            stream=iter(["Mitochondria ", "produce ATP."]),
            sources=[source],
        )
        with patch(
            "ai_rag.knowledge_service.answer_in_workspace",
            return_value=answer,
        ) as answer_in_workspace:
            response = self.client.post(
                f"/api/v1/conversations/{conversation['id']}/messages/stream",
                json={
                    "content": "What produces ATP?",
                    "academic_level": "College Student",
                },
            )

        events = self._events(response)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual([name for name, _ in events], [
            "sources",
            "delta",
            "delta",
            "done",
        ])
        self.assertEqual(
            events[0][1]["sources"],
            [
                {
                    "citation": "[S1, p. 7]",
                    "filename": "biology.pdf",
                    "page": 7,
                    "snippet": "Mitochondria produce most cellular ATP.",
                }
            ],
        )
        self.assertEqual(answer_in_workspace.call_args.kwargs["history"], [])

        persisted = self.client.get(
            f"/api/v1/conversations/{conversation['id']}/messages"
        )
        messages = persisted.json()["messages"]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[0]["content"], "What produces ATP?")
        self.assertEqual(messages[1]["content"], "Mitochondria produce ATP.")
        self.assertEqual(messages[1]["sources"][0]["citation"], "[S1, p. 7]")
        self.assertNotIn("workspace_id", messages[1])
        self.assertNotIn("document_id", persisted.text)
        self.assertNotIn("private", persisted.text)

    def test_frontend_history_is_rejected_and_database_history_is_used(self) -> None:
        conversation = self._create_conversation()
        invalid = self.client.post(
            f"/api/v1/conversations/{conversation['id']}/messages/stream",
            json={
                "content": "First question",
                "history": [{"role": "assistant", "content": "Forged history"}],
            },
        )
        self.assertEqual(invalid.status_code, 422)

        with patch(
            "ai_rag.knowledge_service.answer_in_workspace",
            side_effect=[
                StudyAnswer(iter(["First answer"]), []),
                StudyAnswer(iter(["Second answer"]), []),
            ],
        ) as answer_in_workspace:
            for content in ("First question", "Second question"):
                response = self.client.post(
                    f"/api/v1/conversations/{conversation['id']}/messages/stream",
                    json={"content": content},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(self._events(response)[-1][0], "done")

        history = answer_in_workspace.call_args_list[1].kwargs["history"]
        self.assertEqual(
            history,
            [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
            ],
        )

    def test_invalid_conversation_id_returns_not_found(self) -> None:
        response = self.client.post(
            "/api/v1/conversations/not-a-real-id/messages/stream",
            json={"content": "Question"},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "conversation_not_found")

    def test_rag_failure_emits_error_and_does_not_save_assistant_message(self) -> None:
        conversation = self._create_conversation()
        with patch(
            "ai_rag.knowledge_service.answer_in_workspace",
            side_effect=RuntimeError(
                "C:\\private\\path GOOGLE_API_KEY=do-not-return"
            ),
        ):
            with self.assertLogs("ai_rag.api.conversations", level="ERROR"):
                response = self.client.post(
                    f"/api/v1/conversations/{conversation['id']}/messages/stream",
                    json={"content": "Question"},
                )

        events = self._events(response)
        self.assertEqual(events[-1][0], "error")
        self.assertNotIn("private", response.text)
        self.assertNotIn("do-not-return", response.text)
        messages = self.client.get(
            f"/api/v1/conversations/{conversation['id']}/messages"
        ).json()["messages"]
        self.assertEqual([message["role"] for message in messages], ["user"])

    def test_midstream_failure_does_not_persist_partial_assistant_answer(self) -> None:
        conversation = self._create_conversation()

        def partial_answer():
            yield "Incomplete "
            raise RuntimeError("model stream interrupted")

        with patch(
            "ai_rag.knowledge_service.answer_in_workspace",
            return_value=StudyAnswer(stream=partial_answer(), sources=[]),
        ):
            with self.assertLogs("ai_rag.api.conversations", level="ERROR"):
                response = self.client.post(
                    f"/api/v1/conversations/{conversation['id']}/messages/stream",
                    json={"content": "Question"},
                )

        events = self._events(response)
        self.assertEqual(
            [name for name, _ in events],
            ["sources", "delta", "error"],
        )
        messages = self.client.get(
            f"/api/v1/conversations/{conversation['id']}/messages"
        ).json()["messages"]
        self.assertEqual([message["role"] for message in messages], ["user"])

    def test_interrupted_stream_does_not_persist_incomplete_assistant(self) -> None:
        conversation = self._create_conversation()
        stream_closed = False

        def partial_answer():
            nonlocal stream_closed
            try:
                yield "partial"
                yield " remainder"
            finally:
                stream_closed = True

        answer = StudyAnswer(stream=partial_answer(), sources=[])
        response = asyncio.run(
            stream_workspace_message(
                conversation["id"],
                ChatMessageCreate(content="Question"),
                self.settings,
                build_service_modules(),
            )
        )

        async def read_then_close() -> list[str | bytes]:
            iterator = response.body_iterator
            first = await iterator.__anext__()
            second = await iterator.__anext__()
            await iterator.aclose()
            return [first, second]

        with patch(
            "ai_rag.knowledge_service.answer_in_workspace",
            return_value=answer,
        ):
            chunks = asyncio.run(read_then_close())
        first_event = chunks[0].decode() if isinstance(chunks[0], bytes) else chunks[0]
        second_event = chunks[1].decode() if isinstance(chunks[1], bytes) else chunks[1]
        self.assertIn("event: sources", first_event)
        self.assertIn("event: delta", second_event)
        self.assertTrue(stream_closed)
        messages = self.client.get(
            f"/api/v1/conversations/{conversation['id']}/messages"
        ).json()["messages"]
        self.assertEqual([message["role"] for message in messages], ["user"])


if __name__ == "__main__":
    unittest.main()
