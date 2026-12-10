import os
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai.chat_models import (
    GoogleGenerativeAIError,
    GoogleRateLimitError,
)

from ai_rag.filereader import PROJECT_ROOT
from ai_rag.indexing import create_embeddings
from ai_rag.study_library import (
    clear_study_index,
    chunk_study_documents,
    index_chunks,
    load_study_vector_store,
    remove_document_chunks,
    remove_study_document,
    study_index_path,
)
from ai_rag.uploads import (
    SUPPORTED_FILE_TYPES,
    parse_uploaded_file,
    uploaded_document_id,
)
from ai_rag.upload_validation import (
    get_upload_limits,
    max_upload_size_megabytes,
    validate_upload_batch,
)

load_dotenv(PROJECT_ROOT / ".env")

ACADEMIC_LEVELS = (
    "College Student",
    "School Student",
    "Working Professional",
    "Research Fellow",
)
STARTER_PROMPTS = (
    ("Summarize my documents", ":material/summarize:"),
    ("Explain difficult concepts", ":material/lightbulb:"),
    ("Generate MCQs from my notes", ":material/quiz:"),
    ("Create important exam questions", ":material/assignment:"),
)


def _initialize_session_state() -> None:
    defaults = {
        "study_session_id": uuid4().hex,
        "upload_widget_version": 0,
        "messages": [],
        "active_documents": [],
        "processed_upload_ids": set(),
        "attempted_upload_ids": set(),
        "upload_errors": {},
        "chat_upload_errors": [],
        "message_feedback": {},
        "pending_regenerate_id": None,
        "queued_chat_prompt": None,
        "confirm_clear_library": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _new_uploads(files: list[Any]) -> list[tuple[str, bytes, str]]:
    validate_upload_batch(files)
    pending = []
    seen_upload_ids = set()
    for uploaded_file in files:
        content = uploaded_file.getvalue()
        document_id = uploaded_document_id(uploaded_file.name, content)
        if (
            document_id not in seen_upload_ids
            and document_id not in st.session_state.processed_upload_ids
            and document_id not in st.session_state.attempted_upload_ids
        ):
            pending.append((uploaded_file.name, content, document_id))
            seen_upload_ids.add(document_id)
    return pending


def _process_upload_batch(
    uploads: list[tuple[str, bytes, str]],
    index_path: Path,
    *,
    retain_failures: bool,
) -> tuple[int, list[str]]:
    if not uploads:
        return 0, []

    document_embeddings = create_embeddings("RETRIEVAL_DOCUMENT")
    document_store = load_study_vector_store(
        index_path,
        "RETRIEVAL_DOCUMENT",
        embeddings=document_embeddings,
    )
    if document_store is None:
        document_store = InMemoryVectorStore(document_embeddings)
    errors = []
    successful_count = 0
    limits = get_upload_limits()
    with st.status("Preparing your study materials...", expanded=True) as status:
        for filename, content, document_id in uploads:
            deadline = monotonic() + limits.max_processing_seconds
            st.session_state.attempted_upload_ids.add(document_id)
            progress = None
            file_error = None
            try:
                documents = parse_uploaded_file(
                    filename,
                    content,
                    limits=limits,
                    deadline=deadline,
                )
                chunks = chunk_study_documents(documents)
                progress = st.progress(0, text=f"Indexing {filename}")

                def report_progress(current: int, total: int) -> None:
                    progress.progress(
                        current / total,
                        text=f"Indexing {filename}: {current}/{total} chunks",
                    )

                try:
                    index_chunks(
                        chunks,
                        document_store,
                        index_path,
                        progress_callback=report_progress,
                        deadline=deadline,
                    )
                except GoogleGenerativeAIError:
                    remove_document_chunks(document_store, document_id, index_path)
                    raise

                st.session_state.active_documents.append(
                    {
                        "document_id": document_id,
                        "filename": Path(filename).name,
                        "file_type": Path(filename).suffix.lstrip(".").upper(),
                        "file_size": len(content),
                        "chunk_count": len(chunks),
                        "status": "Ready",
                    }
                )
                st.session_state.processed_upload_ids.add(document_id)
                st.session_state.upload_errors.pop(document_id, None)
                successful_count += 1
            except ValueError as error:
                file_error = f"{filename}: {error}"
            except GoogleRateLimitError as error:
                file_error = (
                    f"{filename}: Gemini's embedding quota was reached. "
                    f"Wait for it to reset, then retry. {error}"
                )
            except GoogleGenerativeAIError as error:
                file_error = f"{filename}: Gemini could not embed this file. {error}"
            finally:
                if progress is not None:
                    progress.empty()

            if file_error:
                errors.append(file_error)
            if file_error and retain_failures:
                st.session_state.upload_errors[document_id] = {
                    "filename": filename,
                    "message": file_error[len(filename) + 2 :],
                }
            elif file_error and not retain_failures:
                st.session_state.attempted_upload_ids.discard(document_id)

        if errors:
            status.update(
                label="Some materials need attention",
                state="error",
                expanded=True,
            )
        else:
            status.update(
                label=f"Ready — processed {successful_count} file(s)",
                state="complete",
                expanded=False,
            )
    return successful_count, errors


def _format_file_size(size_in_bytes: int) -> str:
    if size_in_bytes < 1024 * 1024:
        return f"{max(1, size_in_bytes // 1024)} KB"
    return f"{size_in_bytes / (1024 * 1024):.1f} MB"


def _citation_records(documents: list[Document]) -> list[dict[str, Any]]:
    return [
        {
            "filename": str(document.metadata.get("source", "Unknown file")),
            "page": document.metadata.get("page"),
            "snippet": document.page_content,
        }
        for document in documents
    ]


def _show_sources(sources: list[dict[str, Any]]) -> None:
    with st.expander("Sources & Citations", expanded=False):
        if not sources:
            st.caption("No supporting passages were retrieved.")
            return
        for index, source in enumerate(sources, start=1):
            page = source.get("page")
            citation = f"[S{index}, p. {page}]" if page is not None else f"[S{index}]"
            st.text(f"{citation} · {source['filename']}")
            st.text(str(source["snippet"]))
            if index < len(sources):
                st.divider()


def _render_message_actions(message: dict[str, Any], index: int) -> None:
    message_id = str(message.get("id", index))
    copy_column, regenerate_column, positive_column, negative_column, _ = st.columns(
        [1.2, 1.6, 0.8, 0.8, 6]
    )
    with copy_column:
        with st.popover("Copy", icon=":material/content_copy:", width="stretch"):
            st.caption("Use the copy control on the response below.")
            st.code(message["content"], language="text", wrap_lines=True)
    with regenerate_column:
        if message.get("prompt") and st.button(
            "Again",
            key=f"regenerate-{message_id}",
            icon=":material/refresh:",
            help="Generate another answer to this question",
        ):
            st.session_state.pending_regenerate_id = message_id
            st.rerun()
    with positive_column:
        if st.button(
            "↑",
            key=f"feedback-up-{message_id}",
            help="This answer was helpful",
        ):
            st.session_state.message_feedback[message_id] = "positive"
            st.toast("Thanks for the feedback.")
    with negative_column:
        if st.button(
            "↓",
            key=f"feedback-down-{message_id}",
            help="This answer needs improvement",
        ):
            st.session_state.message_feedback[message_id] = "negative"
            st.toast("Thanks — we’ll use this to improve the experience.")


def _generate_response(
    prompt: str,
    history: list[dict[str, Any]],
    query_store: InMemoryVectorStore | None,
    academic_level: str,
    *,
    message_id: str | None = None,
) -> dict[str, Any]:
    response_id = message_id or uuid4().hex
    sources: list[dict[str, Any]] = []
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            answer = "Add GOOGLE_API_KEY to your .env file before asking questions."
            st.error(answer)
        elif query_store is None or not query_store.store:
            answer = (
                "Upload study materials in Your Study Space so I can answer "
                "from your sources."
            )
            st.markdown(answer)
        else:
            try:
                from ai_rag.agent import answer_question

                with st.spinner("StudentStudyBuddy is thinking..."):
                    response = answer_question(
                        prompt,
                        query_store,
                        academic_level,
                        history=[
                            {"role": item["role"], "content": item["content"]}
                            for item in history
                            if item.get("role") in {"user", "assistant"}
                        ],
                    )
                    answer = st.write_stream(response.stream)
                if not isinstance(answer, str):
                    raise TypeError("The streamed answer was not text.")
                sources = _citation_records(response.sources)
            except GoogleRateLimitError as error:
                answer = (
                    "Gemini's rate limit has been reached. Wait for the quota to "
                    f"reset, then try again. Details: {error}"
                )
                st.error(answer)
            except GoogleGenerativeAIError as error:
                answer = f"Gemini request failed: {error}"
                st.error(answer)

        _show_sources(sources)
        result = {
            "id": response_id,
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "prompt": prompt,
        }
        _render_message_actions(result, len(st.session_state.messages))
    return result


def _clear_library(index_path: Path) -> None:
    clear_study_index(index_path)
    st.session_state.active_documents = []
    st.session_state.processed_upload_ids = set()
    st.session_state.attempted_upload_ids = set()
    st.session_state.upload_errors = {}
    st.session_state.chat_upload_errors = []
    st.session_state.messages = []
    st.session_state.message_feedback = {}
    st.session_state.upload_widget_version += 1
    st.session_state.confirm_clear_library = False
    st.session_state.pending_regenerate_id = None
    st.session_state.queued_chat_prompt = None


def _render_empty_state(has_documents: bool) -> str | None:
    _, center_column, _ = st.columns([1, 4, 1])
    with center_column:
        st.markdown(
            """
            <div class="welcome-hero">
              <div class="welcome-icon">
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M12 7v14m0-14C9.5 5.2 6.7 4.5 3 5.3v13.2c3.7-.8 6.5-.1 9 1.5m0-13c2.5-1.8 5.3-2.5 9-1.7v13.2c-3.7-.8-6.5-.1-9 1.5"/>
                </svg>
              </div>
              <h1>Your Personal AI Study Companion</h1>
              <p>Upload your study materials, ask questions, and learn smarter.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not has_documents:
            st.caption("Add a document from the sidebar or attach one below.")

    selected_prompt = None
    for start in range(0, len(STARTER_PROMPTS), 2):
        first_column, second_column = st.columns(2)
        for column, prompt_index in zip(
            (first_column, second_column),
            range(start, min(start + 2, len(STARTER_PROMPTS))),
        ):
            prompt_text, prompt_icon = STARTER_PROMPTS[prompt_index]
            with column:
                if st.button(
                    prompt_text,
                    key=f"starter-prompt-{prompt_index}",
                    icon=prompt_icon,
                    use_container_width=True,
                ):
                    selected_prompt = prompt_text
    return selected_prompt


def _chat_submission_parts(submission: Any) -> tuple[str, list[Any]]:
    if isinstance(submission, str):
        return submission.strip(), []
    if isinstance(submission, dict):
        return str(submission.get("text", "")).strip(), list(
            submission.get("files", [])
        )
    if submission is None:
        return "", []
    return str(getattr(submission, "text", "")).strip(), list(
        getattr(submission, "files", [])
    )


st.set_page_config(
    page_title="StudentStudyBuddy",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, .stApp, input, textarea {
        font-family: "Inter", sans-serif;
    }
    :root {
        --surface: #ffffff;
        --sidebar: #f8fafc;
        --ink: #172033;
        --muted: #64748b;
        --accent: #635bff;
        --line: #e5e7eb;
        --hover: #f1f5f9;
    }
    .stApp {
        background: var(--surface);
        color: var(--ink);
    }
    .block-container {
        max-width: 820px;
        padding: 2rem 1.5rem 6rem;
    }
    header[data-testid="stHeader"] {
        background: transparent;
        height: 2.8rem;
    }
    #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"],
    button[aria-label="Main menu"] {
        display: none !important;
    }
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--line);
        min-width: 300px !important;
        width: 300px !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding: 0.9rem 0.8rem 1rem;
    }
    .brand {
        align-items: center;
        display: flex;
        gap: 0.7rem;
        margin: 0.2rem 0 1.45rem;
    }
    .brand-mark {
        align-items: center;
        background: #eeedff;
        border: 1px solid #e2e0ff;
        border-radius: 11px;
        display: flex;
        height: 37px;
        justify-content: center;
        width: 37px;
    }
    .brand-mark svg {
        fill: none;
        height: 21px;
        stroke: var(--accent);
        stroke-linecap: round;
        stroke-linejoin: round;
        stroke-width: 1.7;
        width: 21px;
    }
    .brand-name {
        color: var(--ink);
        font-size: 0.98rem;
        font-weight: 650;
        letter-spacing: -0.025em;
    }
    .brand-caption {
        color: var(--muted);
        font-size: 0.68rem;
        margin-top: 0.1rem;
    }
    .section-label {
        color: #788399;
        font-size: 0.69rem;
        font-weight: 650;
        letter-spacing: 0.09em;
        margin: 1.1rem 0 0.45rem;
        text-transform: uppercase;
    }
    .file-type-badge {
        background: #f0efff;
        border: 1px solid #e3e1ff;
        border-radius: 999px;
        color: #554ce0;
        display: inline-block;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        padding: 0.16rem 0.46rem;
        vertical-align: middle;
    }
    .welcome-hero {
        padding: 5rem 0 2.25rem;
        text-align: center;
    }
    .welcome-icon {
        align-items: center;
        background: #f1f0ff;
        border: 1px solid #e9e7ff;
        border-radius: 16px;
        display: flex;
        height: 54px;
        justify-content: center;
        margin: 0 auto 1.3rem;
        width: 54px;
    }
    .welcome-icon svg {
        fill: none;
        height: 27px;
        stroke: var(--accent);
        stroke-linecap: round;
        stroke-linejoin: round;
        stroke-width: 1.7;
        width: 27px;
    }
    .welcome-hero h1 {
        color: var(--ink);
        font-size: clamp(1.7rem, 4vw, 2.25rem);
        font-weight: 650;
        letter-spacing: -0.045em;
        margin-bottom: 0.6rem;
    }
    .welcome-hero p {
        color: var(--muted);
        font-size: 0.97rem;
    }
    [data-testid="stText"] {
        overflow-wrap: anywhere;
        white-space: pre-wrap;
    }
    [data-testid="stChatMessage"] {
        background: transparent;
        border: 0;
        padding: 0.45rem 0;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        justify-content: flex-end;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"])
        [data-testid="stChatMessageContent"] {
        background: #f4f3ff;
        border: 1px solid #eeedff;
        border-radius: 18px 18px 5px 18px;
        max-width: min(82%, 620px);
        padding: 0.8rem 1rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
        [data-testid="stChatMessageContent"] {
        color: var(--ink);
        line-height: 1.72;
        max-width: 100%;
    }
    .stButton > button {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 13px;
        color: #344054;
        min-height: 2.65rem;
        transition: background 160ms ease, border-color 160ms ease,
            box-shadow 160ms ease, transform 160ms ease;
    }
    .stButton > button:hover {
        background: var(--hover);
        border-color: #cbd5e1;
        box-shadow: 0 3px 10px rgba(23, 32, 51, 0.05);
        color: var(--ink);
        transform: translateY(-1px);
    }
    [data-testid="stChatInput"] {
        background: var(--surface);
        border: 1px solid #dfe3ea;
        border-radius: 17px;
        box-shadow: 0 8px 26px rgba(23, 32, 51, 0.08);
        transition: border-color 160ms ease, box-shadow 160ms ease;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #9a94ff;
        box-shadow: 0 0 0 3px rgba(99, 91, 255, 0.12),
            0 8px 26px rgba(23, 32, 51, 0.08);
    }
    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    [data-testid="stChatInput"] textarea {
        line-height: 1.5;
    }
    @media (max-width: 768px) {
        .block-container {
            padding: 1rem 0.8rem 5.5rem;
        }
        .welcome-hero {
            padding: 3rem 0 1.6rem;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"])
            [data-testid="stChatMessageContent"] {
            max-width: 92%;
        }
        [data-testid="stSidebar"] {
            min-width: min(86vw, 340px);
            width: min(86vw, 340px) !important;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

_initialize_session_state()
index_path = study_index_path(st.session_state.study_session_id)
api_key_configured = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <span class="brand-mark">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M12 7v14m0-14C9.5 5.2 6.7 4.5 3 5.3v13.2c3.7-.8 6.5-.1 9 1.5m0-13c2.5-1.8 5.3-2.5 9-1.7v13.2c-3.7-.8-6.5-.1-9 1.5"/>
            </svg>
          </span>
          <span><span class="brand-name">StudentStudyBuddy</span><br>
          <span class="brand-caption">Your AI study workspace</span></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Your Study Space")
    st.markdown('<div class="section-label">Study profile</div>', unsafe_allow_html=True)
    academic_level = st.selectbox(
        "Academic Level",
        ACADEMIC_LEVELS,
        index=0,
        label_visibility="collapsed",
    )

    st.markdown(
        '<div class="section-label">Upload study materials</div>',
        unsafe_allow_html=True,
    )
    selected_files = st.file_uploader(
        "Drop your files here or Browse",
        type=list(SUPPORTED_FILE_TYPES),
        accept_multiple_files=True,
        max_upload_size=max_upload_size_megabytes(),
        key=f"study-upload-{st.session_state.upload_widget_version}",
        help=(
            "PDF, DOCX, TXT, MD · "
            f"Maximum {max_upload_size_megabytes()} MB per file"
        ),
    )
    try:
        pending_sidebar_uploads = _new_uploads(selected_files or [])
    except ValueError as error:
        pending_sidebar_uploads = []
        st.error(str(error))
    if pending_sidebar_uploads and not api_key_configured:
        st.error("Set GOOGLE_API_KEY in .env to process study materials.")
    elif pending_sidebar_uploads:
        successful, errors = _process_upload_batch(
            pending_sidebar_uploads,
            index_path,
            retain_failures=True,
        )
        if successful and not errors:
            st.session_state.upload_widget_version += 1
            st.rerun()

    if st.session_state.active_documents:
        st.markdown(
            '<div class="section-label">Your documents</div>',
            unsafe_allow_html=True,
        )
        for document in st.session_state.active_documents:
            with st.container(border=True):
                with st.popover(
                    document["filename"],
                    icon=":material/description:",
                    use_container_width=True,
                    key=f"details-{document['document_id']}",
                ):
                    st.markdown("#### Document details")
                    st.text(document["filename"])
                    st.caption(
                        f"{document['file_type']} · "
                        f"{_format_file_size(document['file_size'])}"
                    )
                    st.caption(
                        f"Status: {document['status']} · "
                        f"{document['chunk_count']} indexed chunks"
                    )
                    if st.button(
                        "Remove document",
                        key=f"remove-{document['document_id']}",
                        icon=":material/delete_outline:",
                        use_container_width=True,
                    ):
                        remove_study_document(index_path, document["document_id"])
                        st.session_state.active_documents = [
                            item
                            for item in st.session_state.active_documents
                            if item["document_id"] != document["document_id"]
                        ]
                        st.session_state.processed_upload_ids.discard(
                            document["document_id"]
                        )
                        st.session_state.attempted_upload_ids.discard(
                            document["document_id"]
                        )
                        st.rerun()
                st.markdown(
                    f'<span class="file-type-badge">{document["file_type"]}</span> '
                    f'<span>{_format_file_size(document["file_size"])} · '
                    f'{document["status"]}</span>',
                    unsafe_allow_html=True,
                )

    for document_id, failure in list(st.session_state.upload_errors.items()):
        st.error("This file could not be processed.")
        st.text(f"{failure['filename']}: {failure['message']}")
        if st.button(
            "Retry",
            key=f"retry-{document_id}",
            icon=":material/replay:",
        ):
            st.session_state.attempted_upload_ids.discard(document_id)
            del st.session_state.upload_errors[document_id]
            st.rerun()

    if st.session_state.active_documents:
        if st.button("Clear all materials", use_container_width=True):
            st.session_state.confirm_clear_library = True
        if st.session_state.confirm_clear_library:
            st.caption("Remove every document from this study space?")
            confirm_column, cancel_column = st.columns(2)
            with confirm_column:
                if st.button("Confirm clear", key="confirm-clear-library"):
                    _clear_library(index_path)
                    st.rerun()
            with cancel_column:
                if st.button("Cancel", key="cancel-clear-library"):
                    st.session_state.confirm_clear_library = False
                    st.rerun()

    st.divider()
    new_chat_column, settings_column = st.columns([1.2, 1])
    with new_chat_column:
        if st.button(
            "New Chat",
            icon=":material/add:",
            use_container_width=True,
        ):
            st.session_state.messages = []
            st.session_state.pending_regenerate_id = None
            st.session_state.message_feedback = {}
            st.rerun()
    with settings_column:
        with st.popover(
            "Settings",
            icon=":material/settings:",
            use_container_width=True,
        ):
            st.markdown("#### Study settings")
            st.caption(f"Response level: {academic_level}")
            st.caption("Chat model: Gemini Flash")
            st.caption("Your materials are isolated to this browser session.")
            st.caption("AI can make mistakes. Verify important information.")

    with st.popover(
        "Guest profile",
        icon=":material/account_circle:",
        use_container_width=True,
    ):
        st.markdown("#### Guest session")
        st.caption("No account or authentication is configured for this app.")
        st.caption(f"Study profile: {academic_level}")
        st.caption(f"Documents in this session: {len(st.session_state.active_documents)}")

query_store = load_study_vector_store(index_path, "RETRIEVAL_QUERY")
has_documents = bool(query_store and query_store.store)
pending_regenerate_id = st.session_state.pending_regenerate_id

if not st.session_state.messages:
    selected_prompt = _render_empty_state(bool(st.session_state.active_documents))
else:
    selected_prompt = None
    for index, message in enumerate(st.session_state.messages):
        if (
            pending_regenerate_id
            and message.get("id") == pending_regenerate_id
        ):
            continue
        if message["role"] == "user":
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                st.markdown(message["content"])
                _show_sources(message.get("sources", []))
                _render_message_actions(message, index)

chat_submission = st.chat_input(
    "Ask anything about your study materials...",
    accept_file="multiple",
    file_type=list(SUPPORTED_FILE_TYPES),
    max_upload_size=200,
)
st.caption("AI can make mistakes. Verify important information.")
typed_prompt, attached_files = _chat_submission_parts(chat_submission)

if attached_files:
    try:
        pending_chat_uploads = _new_uploads(attached_files)
    except ValueError as error:
        pending_chat_uploads = []
        st.error(str(error))
    if pending_chat_uploads and not api_key_configured:
        st.error("Set GOOGLE_API_KEY in .env to process attached study materials.")
    elif pending_chat_uploads:
        successful, errors = _process_upload_batch(
            pending_chat_uploads,
            index_path,
            retain_failures=False,
        )
        if errors:
            if successful:
                st.session_state.chat_upload_errors = errors
            else:
                for error in errors:
                    st.error(error)
        if successful:
            st.session_state.queued_chat_prompt = typed_prompt or None
            st.session_state.upload_widget_version += 1
            st.rerun()

queued_prompt = st.session_state.queued_chat_prompt
for upload_error in st.session_state.chat_upload_errors:
    st.error(upload_error)
st.session_state.chat_upload_errors = []
if queued_prompt is not None:
    st.session_state.queued_chat_prompt = None
prompt = selected_prompt or queued_prompt or typed_prompt

if attached_files and not prompt:
    st.rerun()

if pending_regenerate_id:
    regenerate_index = next(
        (
            index
            for index, message in enumerate(st.session_state.messages)
            if message.get("id") == pending_regenerate_id
        ),
        None,
    )
    if regenerate_index is not None:
        original_message = st.session_state.messages[regenerate_index]
        original_prompt = original_message.get("prompt")
        if original_prompt:
            previous_history = st.session_state.messages[: regenerate_index - 1]
            regenerated = _generate_response(
                original_prompt,
                previous_history,
                query_store,
                academic_level,
                message_id=pending_regenerate_id,
            )
            st.session_state.messages[regenerate_index] = regenerated
            st.session_state.pending_regenerate_id = None
            st.rerun()
    else:
        st.session_state.pending_regenerate_id = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)
    response = _generate_response(
        prompt,
        st.session_state.messages[:-1],
        query_store,
        academic_level,
    )
    st.session_state.messages.append(response)
