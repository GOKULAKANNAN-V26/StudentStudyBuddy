# StudentStudyBuddy

StudentStudyBuddy is a persistent personal study workspace. It supports a
knowledge library, collections, saved memories, and conversation history while
reusing the existing Gemini RAG pipeline for document ingestion and answers.

The original session-based Streamlit interface remains available at
`src/ai_rag/ui.py`. The Second Brain interface is an additional entry point.

## Run locally

Install the project dependencies and add a Gemini API key to the project `.env`:

```powershell
uv sync
```

```text
GOOGLE_API_KEY=your-key
```

Launch the interface:

```powershell
uv run streamlit run src/ai_rag/second_brain_app.py --server.address 127.0.0.1
```

Run the local FastAPI service separately:

```powershell
uv run python -m ai_rag.api
```

The API listens on `127.0.0.1:8000` by default. `STUDY_API_PORT` can select
another port, and `STUDY_API_HOST` is restricted to loopback addresses. Health
checks are available at `GET /api/v1/health/live` and
`GET /api/v1/health/ready`. The API also provides document listing, multipart
upload, retrieval, and deletion at `GET`/`POST /api/v1/documents` and
`GET`/`DELETE /api/v1/documents/{document_id}`. Upload files using the repeated
`files` form field; supported formats are PDF, DOCX, TXT, and Markdown. The
document API uses the configured local owner's existing personal workspace,
applies the existing upload limits and content validation, and reports
per-document processing status. Responses omit filesystem paths and internal
storage metadata. Readiness checks the existing personal workspace database
read-only; it does not create a database or initialize a workspace. The API has
no authentication and must remain local-only.

Conversation endpoints are available at `GET`/`POST /api/v1/conversations`,
`GET`/`PATCH`/`DELETE /api/v1/conversations/{conversation_id}`, and
`GET /api/v1/conversations/{conversation_id}/messages`. Stream a chat turn with
`POST /api/v1/conversations/{conversation_id}/messages/stream`, sending
`content` and an optional `academic_level`. The API reads history from SQLite
and rejects client-supplied conversation history. Streaming uses server-sent
events named `sources`, `delta`, `done`, and `error`; source events include
filenames, available page numbers, citations, and excerpts. User messages are
saved before generation; assistant messages are saved only after the answer
stream completes. Event payloads use `sources: {sources: [...]}`,
`delta: {text: ...}`, `done: {conversation_id, message_id}`, and
`error: {code, message}`.

Choose **School Student**, **College Student**, **Working Professional**, or
**Research Fellow** in the sidebar to adapt the explanation. The Knowledge
Library and chat composer accept study files. New documents are saved to the workspace,
then processed by the existing parser, chunker, Gemini embeddings, and vector
indexer. Duplicate file content is detected before re-indexing. Responses stream
into chat and include **Sources & Citations** with filenames, PDF pages when
available, and supporting excerpts. Inline source markers (for example,
`[S1, p. 2]`) map to those excerpts. Answers are instructed to preserve source
numbers and units, distinguish extracted facts from calculations and
interpretations, avoid unsupported details, and reduce repeated values.

## Study-library behavior

- The personal workspace and metadata are stored in
  `.ai_rag/second_brain/metadata.sqlite3`; original uploads are stored under
  `.ai_rag/second_brain/files/`.
- The existing vector index format and storage path are retained. The persistent
  workspace ID is mapped to `.ai_rag/study_sessions/<workspace-id>/`.
- Schema version 2 is applied additively to existing SQLite metadata: it adds
  processing-lease and deletion-progress fields without replacing existing
  records. A database created by a newer app version is rejected rather than
  downgraded.
- Legacy session indexes are not automatically merged or migrated. The initial
  workspace starts empty; old indexes are left untouched.
- Collections filter the existing vector index by indexed document metadata;
  they do not create a second embedding or retrieval pipeline.
- Conversations, messages, memories, and learning preferences persist in SQLite.
  AI memory suggestions are not saved unless the user approves them.
- Document deletion removes only that document's chunks, metadata, and stored
  original. Deletion is recorded before cleanup and incomplete deletions are
  retried during app startup. Deleting a conversation does not remove documents
  or memories.
- Vector-index writes retain the LangChain JSON format. Updates are validated
  through a same-directory temporary file and atomic replacement; the previous
  valid index is retained as `vector_store.json.bak`. If the primary index is
  missing or corrupt, the app attempts recovery from that backup and reports an
  error if neither copy is valid.
- Index changes use an in-process lock and an OS file lock, coordinating local
  threads and processes on a local filesystem. This is not a distributed lock
  and is not sufficient for multiple application hosts or filesystems with
  unreliable locking semantics.
- Upload processing defaults to 25 MB per file, 50 MB per batch, 10 files per
  batch, 20 MB extracted text, 500 PDF pages, 50 MB expanded DOCX content, and
  15 minutes of cooperative processing time. Override these limits with
  `STUDY_MAX_FILE_MB`, `STUDY_MAX_BATCH_MB`, `STUDY_MAX_FILES_PER_BATCH`,
  `STUDY_MAX_EXTRACTED_TEXT_MB`, `STUDY_MAX_PDF_PAGES`,
  `STUDY_MAX_DOCX_UNCOMPRESSED_MB`, and `STUDY_MAX_PROCESSING_SECONDS`.
  Streamlit buffers uploaded files before application validation, so these
  checks bound application processing but do not prevent Streamlit's initial
  upload buffering.
- In-progress documents use a 15-minute processing lease, renewed during
  embedding batches. Expired processing records are marked failed and can be
  retried; interrupted deletions are reconciled on the next app run.
- Questions and retrieved excerpts are sent to Gemini for answer generation.
  Gemini free-tier limits and data-use terms apply. Avoid uploading sensitive
  material unless permitted by your institution and provider terms.
- The initial app uses a local personal owner identity and has no authentication.
  The Streamlit server is bound to localhost. Do not expose it as a multi-user
  service until authentication and distinct owner IDs are configured.
- Text-based PDFs are supported. Scanned/image-only PDFs require OCR before
  upload.

The Gemini embedding model is `gemini-embedding-001`; chat uses
`gemini-3.8-flash`.
