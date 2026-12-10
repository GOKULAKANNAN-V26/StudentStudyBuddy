import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document as WordDocument
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from pypdf import PdfWriter

from ai_rag.agent import answer_question
from ai_rag.prompt import persona_instructions
from ai_rag.study_library import (
    index_chunks,
    remove_document_chunks,
    study_index_path,
)
from ai_rag.uploads import parse_uploaded_file, uploaded_document_id


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class StudyLibraryTests(unittest.TestCase):
    def test_text_upload_has_stable_source_metadata(self) -> None:
        documents = parse_uploaded_file("biology-notes.txt", b"Cell structure")

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].page_content, "Cell structure")
        self.assertEqual(documents[0].metadata["source"], "biology-notes.txt")
        self.assertEqual(len(documents[0].metadata["document_id"]), 64)
        self.assertEqual(
            documents[0].metadata["document_id"],
            uploaded_document_id("biology-notes.txt", b"Cell structure"),
        )

    def test_docx_upload_extracts_paragraphs_and_tables(self) -> None:
        buffer = BytesIO()
        word_document = WordDocument()
        word_document.add_paragraph("Research summary")
        table = word_document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Method"
        table.cell(0, 1).text = "Observation"
        word_document.save(buffer)

        documents = parse_uploaded_file("paper.docx", buffer.getvalue())

        self.assertIn("Research summary", documents[0].page_content)
        self.assertIn("Method | Observation", documents[0].page_content)

    def test_scanned_or_empty_pdf_is_reported(self) -> None:
        buffer = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.write(buffer)

        with self.assertRaisesRegex(ValueError, "No extractable text"):
            parse_uploaded_file("scan.pdf", buffer.getvalue())

    def test_indexing_persists_chunks_and_skips_retries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "library" / "vector_store.json"
            vector_store = InMemoryVectorStore(FakeEmbeddings())
            chunks = [
                Document(
                    page_content="Photosynthesis converts light energy.",
                    metadata={"source": "biology.txt", "document_id": "doc-1"},
                )
            ]

            self.assertEqual(index_chunks(chunks, vector_store, index_path), 1)
            self.assertEqual(index_chunks(chunks, vector_store, index_path), 0)
            self.assertTrue(index_path.is_file())

            loaded_store = InMemoryVectorStore.load(
                str(index_path),
                FakeEmbeddings(),
            )
            self.assertEqual(len(loaded_store.store), 1)

    def test_session_index_paths_are_isolated_and_validated(self) -> None:
        first_path = study_index_path("a" * 32)
        second_path = study_index_path("b" * 32)

        self.assertNotEqual(first_path, second_path)
        with self.assertRaises(ValueError):
            study_index_path("not-a-session-id")

    def test_individual_document_removal_deletes_only_its_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "library" / "vector_store.json"
            vector_store = InMemoryVectorStore(FakeEmbeddings())
            documents = [
                Document(
                    page_content="First uploaded document passage.",
                    metadata={"source": "first.txt", "document_id": "first"},
                ),
                Document(
                    page_content="Second uploaded document passage.",
                    metadata={"source": "second.txt", "document_id": "second"},
                ),
            ]
            index_chunks(documents, vector_store, index_path)

            removed_count = remove_document_chunks(
                vector_store,
                "first",
                index_path,
            )

            self.assertEqual(removed_count, 1)
            self.assertEqual(len(vector_store.store), 1)
            remaining = list(vector_store.store.values())[0]["metadata"]
            self.assertEqual(remaining["source"], "second.txt")

    def test_answer_stream_returns_grounding_metadata_and_tokens(self) -> None:
        vector_store = InMemoryVectorStore(FakeEmbeddings())
        vector_store.add_documents(
            [
                Document(
                    page_content="Mitochondria release energy in cells.",
                    metadata={
                        "source": "biology-notes.pdf",
                        "page": 2,
                        "document_id": "biology",
                    },
                )
            ],
            ids=["biology-chunk"],
        )
        vector_store.add_documents(
            [
                Document(
                    page_content="Cellular respiration uses oxygen and glucose.",
                    metadata={
                        "source": "lecture-notes.docx",
                        "page": None,
                        "document_id": "lecture",
                    },
                )
            ],
            ids=["lecture-chunk"],
        )

        class FakeModel:
            def stream(self, messages):
                self.messages = messages
                return iter(
                    [
                        SimpleNamespace(content="Mitochondria "),
                        SimpleNamespace(content="release energy."),
                    ]
                )

        fake_model = FakeModel()
        with patch("ai_rag.agent.init_chat_model", return_value=fake_model):
            response = answer_question(
                "What do mitochondria do?",
                vector_store,
                "High School Student",
            )

        self.assertEqual("".join(response.stream), "Mitochondria release energy.")
        prompt = fake_model.messages[-1].content
        self.assertIn("[S1, p. 2]", prompt)
        self.assertIn("[S2]", prompt)
        self.assertIn("Mitochondria release energy in cells.", prompt)
        source_details = {
            (document.metadata["source"], document.metadata["page"])
            for document in response.sources
        }
        self.assertIn(("biology-notes.pdf", 2), source_details)
        self.assertIn(("lecture-notes.docx", None), source_details)

    def test_persona_prompt_changes_with_academic_level(self) -> None:
        school_prompt = persona_instructions("High School Student")
        research_prompt = persona_instructions("Research Fellow")

        self.assertIn("plain language", school_prompt)
        self.assertIn("technical language", research_prompt)
        self.assertIn("Preserve extracted numbers", school_prompt)
        self.assertIn("check the arithmetic", research_prompt)


if __name__ == "__main__":
    unittest.main()
