# StudentStudyBuddy

StudentStudyBuddy is a session-isolated study assistant. Each browser session
starts with an empty library and can upload any number of PDF, TXT, Markdown,
and DOCX files. Uploaded material is parsed, chunked, embedded, and indexed
automatically. Users can remove individual documents or clear the whole library.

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
uv run streamlit run src/ai_rag/ui.py
```

Choose **School Student**, **College Student**, **Working Professional**, or
**Research Fellow** in the sidebar to adapt the explanation. The sidebar and
chat composer both accept study files; selecting a file starts processing
immediately. Responses stream into the chat and include **Sources & Citations**
with the retrieved filename, PDF page when available, and supporting excerpt.
Inline source markers (for example, `[S1, p. 2]`) map to those excerpts. Answers
are instructed to preserve source numbers and units, distinguish extracted facts
from calculations and interpretations, avoid unsupported details, and reduce
repeated values. Chat responses can be copied, regenerated, and rated with
feedback controls.

## Study-library behavior

- Session indexes are isolated under `.ai_rag/study_sessions/`.
- The app does not load or index any preconfigured documents.
- Uploaded text and vectors are persisted locally; deleting a document removes
  its chunks from that session's index.
- Completed embedding batches are saved as they finish; failed uploads are
  rolled back when an embedding error is returned and can be retried.
- Questions and retrieved excerpts are sent to Gemini for answer generation.
  Gemini free-tier limits and data-use terms apply. Avoid uploading sensitive
  material unless permitted by your institution and provider terms.
- Text-based PDFs are supported. Scanned/image-only PDFs require OCR before
  upload.

The Gemini embedding model is `gemini-embedding-001`; chat uses
`gemini-3.8-flash`.
