import os
import sqlite3
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai.chat_models import (
    GoogleGenerativeAIError,
    GoogleRateLimitError,
)

from ai_rag.collection_service import (
    collections_for_document,
    create_collection,
    delete_collection,
    documents_in_collection,
    list_collections,
    move_document,
    rename_collection,
)
from ai_rag.conversation_service import (
    append_message,
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    list_messages,
    rename_conversation,
    replace_assistant_message,
    set_message_feedback,
)
from ai_rag.document_registry import (
    document_storage_path,
    list_documents,
)
from ai_rag.filereader import PROJECT_ROOT
from ai_rag.knowledge_service import (
    answer_in_workspace,
    delete_workspace_document,
    ingest_document,
    reconcile_workspace_documents,
    search_knowledge,
)
from ai_rag.memory_service import (
    MEMORY_CATEGORIES,
    create_memory,
    delete_memory,
    get_preference,
    list_memories,
    set_preference,
    suggest_memory,
    update_memory,
)
from ai_rag.uploads import SUPPORTED_FILE_TYPES
from ai_rag.upload_validation import (
    max_upload_size_megabytes,
    validate_upload_batch,
)
from ai_rag.workspace_service import (
    get_personal_workspace,
)

ACADEMIC_LEVELS = (
    "School Student",
    "College Student",
    "Working Professional",
    "Research Fellow",
)
PAGES = (
    "Home",
    "AI Chat",
    "Knowledge Library",
    "Collections",
    "Search Knowledge",
    "Saved Memories",
    "Chat History",
    "Settings",
)
_CATEGORY_LABELS = {
    "saved_knowledge": "Saved knowledge",
    "learning_preference": "Learning preference",
    "project_context": "Project context",
    "conversation_summary": "Conversation summary",
}

load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="StudentStudyBuddy Second Brain",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, .stApp, input, textarea { font-family: "Inter", sans-serif; }
    :root {
        --ink: #172033; --muted: #64748b; --accent: #635bff;
        --line: #e5e7eb; --surface: #fff; --sidebar: #f8fafc;
    }
    .stApp { background: var(--surface); color: var(--ink); }
    .block-container { max-width: 1040px; padding: 2rem 1.5rem 5rem; }
    [data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--line); }
    [data-testid="stAppDeployButton"], button[aria-label="Main menu"],
    #MainMenu, footer, [data-testid="stDecoration"] { display: none !important; }
    h1, h2, h3 { letter-spacing: -0.035em; }
    [data-testid="stChatMessage"] { background: transparent; border: 0; }
    [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; }
    .stButton > button { border-radius: 11px; }
    @media (max-width: 768px) {
        .block-container { padding: 1rem 0.8rem 4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_size(size: int) -> str:
    if size < 1024 * 1024:
        return f"{max(1, size // 1024)} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _citation_records(documents: list[Document]) -> list[dict[str, Any]]:
    return [
        {
            "filename": str(document.metadata.get("source") or "Unknown file"),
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


def _init_workspace_state(workspace_id: str, owner_id: str) -> None:
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"
    if "upload_widget_version" not in st.session_state:
        st.session_state.upload_widget_version = 0
    if "academic_level" not in st.session_state:
        saved_level = get_preference(
            workspace_id,
            owner_id,
            "academic_level",
            default="College Student",
        )
        st.session_state.academic_level = (
            saved_level if saved_level in ACADEMIC_LEVELS else "College Student"
        )
    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = None


def _ensure_active_conversation(workspace_id: str, owner_id: str) -> str:
    conversations = list_conversations(workspace_id, owner_id, limit=1)
    conversation_id = st.session_state.active_conversation_id
    if conversation_id:
        try:
            get_conversation(workspace_id, owner_id, conversation_id)
            return conversation_id
        except LookupError:
            pass
    if conversations:
        conversation_id = conversations[0]["id"]
    else:
        conversation = create_conversation(workspace_id, owner_id)
        conversation_id = conversation["id"]
    st.session_state.active_conversation_id = conversation_id
    return conversation_id


def _render_sidebar(workspace: dict[str, str]) -> str:
    workspace_id = workspace["id"]
    owner_id = workspace["owner_id"]
    _init_workspace_state(workspace_id, owner_id)

    with st.sidebar:
        st.markdown("## StudentStudyBuddy")
        st.caption(workspace["name"])
        if st.button("New chat", icon=":material/add:", use_container_width=True):
            conversation = create_conversation(workspace_id, owner_id)
            st.session_state.active_conversation_id = conversation["id"]
            st.session_state.active_page = "AI Chat"
            st.rerun()

        page = st.radio("Navigate", PAGES, key="active_page", label_visibility="collapsed")
        st.divider()
        academic_level = st.selectbox(
            "Academic level",
            ACADEMIC_LEVELS,
            key="academic_level",
        )
        set_preference(workspace_id, owner_id, "academic_level", academic_level)
        document_count = len(list_documents(workspace_id, owner_id))
        st.caption(f"{document_count} documents in your workspace")
    return page


def _process_uploads(
    workspace_id: str,
    owner_id: str,
    uploaded_files: list[Any],
) -> tuple[int, list[str]]:
    if not uploaded_files:
        return 0, []
    try:
        validate_upload_batch(uploaded_files)
    except ValueError as error:
        st.error(str(error))
        return 0, [str(error)]
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        st.error("Set GOOGLE_API_KEY in .env to process study materials.")
        return 0, ["Gemini API key is not configured."]

    success_count = 0
    errors = []
    with st.status("Preparing your study materials...", expanded=True) as status:
        for uploaded_file in uploaded_files:
            progress = st.progress(0, text=f"Indexing {uploaded_file.name}")

            def report_progress(current: int, total: int) -> None:
                progress.progress(
                    current / total,
                    text=f"Indexing {uploaded_file.name}: {current}/{total} chunks",
                )

            try:
                record, processed = ingest_document(
                    workspace_id,
                    owner_id,
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    progress_callback=report_progress,
                )
                if processed:
                    success_count += 1
                    st.write(
                        f"Indexed {record['filename']} "
                        f"({record['chunk_count']} chunks)"
                    )
                else:
                    st.info(f"{record['filename']} is already in this workspace.")
            except (
                ValueError,
                RuntimeError,
                OSError,
                sqlite3.Error,
                GoogleGenerativeAIError,
            ) as error:
                errors.append(f"{uploaded_file.name}: {error}")
                st.error(errors[-1])
            finally:
                progress.empty()

        if errors:
            status.update(
                label="Some files need attention",
                state="error",
                expanded=True,
            )
        else:
            status.update(
                label=f"Workspace updated — indexed {success_count} new file(s)",
                state="complete",
                expanded=False,
            )
    return success_count, errors


def _render_library(workspace_id: str, owner_id: str) -> None:
    st.title("Knowledge Library")
    st.write("Your documents are stored in this workspace and remain available across chats.")
    for error in st.session_state.pop("last_upload_errors", []):
        st.error(error)
    uploaded_files = st.file_uploader(
        "Drop study materials here or browse",
        type=list(SUPPORTED_FILE_TYPES),
        accept_multiple_files=True,
        max_upload_size=max_upload_size_megabytes(),
        key=f"workspace-upload-{st.session_state.upload_widget_version}",
        help=(
            "PDF, DOCX, TXT, MD · "
            f"Maximum {max_upload_size_megabytes()} MB per file"
        ),
    )
    if uploaded_files:
        _, errors = _process_uploads(workspace_id, owner_id, uploaded_files)
        st.session_state.last_upload_errors = errors
        st.session_state.upload_widget_version += 1
        st.rerun()

    search = st.text_input("Search by filename", key="library-search")
    documents = list_documents(workspace_id, owner_id, search=search)
    collections = list_collections(workspace_id, owner_id)
    collection_names = {}
    for collection in collections:
        for document in documents_in_collection(
            workspace_id,
            owner_id,
            collection["id"],
        ):
            collection_names.setdefault(document["id"], []).append(collection["name"])

    if not documents:
        st.info("No documents match this search. Upload a study file to get started.")

    for document in documents:
        with st.container(border=True):
            title_column, status_column = st.columns([4, 1])
            with title_column:
                st.markdown(f"**{document['filename']}**")
                st.caption(
                    f"{document['file_type']} · {_format_size(document['file_size'])}"
                    f" · Added {document['created_at']}"
                )
                st.caption(
                    f"{'Deleting' if document['deletion_state'] else document['status'].title()} · "
                    f"{document['chunk_count']} chunks"
                )
                if document["deletion_error"]:
                    st.error(document["deletion_error"])
                if collection_names.get(document["id"]):
                    st.caption(
                        "Collections: " + ", ".join(collection_names[document["id"]])
                    )
                if document["error"]:
                    st.error(document["error"])
            with status_column:
                if document["status"] == "failed" and st.button(
                    "Retry",
                    key=f"retry-{document['id']}",
                ):
                    stored_path = document_storage_path(
                        workspace_id,
                        owner_id,
                        document["id"],
                    )
                    try:
                        _process_uploads(
                            workspace_id,
                            owner_id,
                            [
                                _StoredUpload(
                                    document["filename"],
                                    stored_path.read_bytes(),
                                )
                            ],
                        )
                    except OSError as error:
                        st.error(f"Could not read the stored upload: {error}")
                    st.rerun()
                if st.button(
                    "Remove",
                    key=f"delete-document-{document['id']}",
                    icon=":material/delete_outline:",
                ):
                    st.session_state.confirm_delete_document = document["id"]
            if st.session_state.get("confirm_delete_document") == document["id"]:
                st.warning(f"Remove {document['filename']} from this workspace?")
                confirm_column, cancel_column = st.columns(2)
                with confirm_column:
                    if st.button(
                        "Confirm removal",
                        key=f"confirm-delete-{document['id']}",
                    ):
                        delete_workspace_document(
                            workspace_id,
                            owner_id,
                            document["id"],
                        )
                        st.session_state.confirm_delete_document = None
                        st.rerun()
                with cancel_column:
                    if st.button(
                        "Cancel",
                        key=f"cancel-delete-{document['id']}",
                    ):
                        st.session_state.confirm_delete_document = None
                        st.rerun()

    if documents and st.button("Clear workspace library"):
        st.session_state.confirm_clear_library = True
    if st.session_state.get("confirm_clear_library"):
        st.warning(
            "This removes the indexed documents and their stored files. "
            "Conversations and memories are kept."
        )
        confirm_column, cancel_column = st.columns(2)
        with confirm_column:
            if st.button("Confirm clear library"):
                for document in list_documents(workspace_id, owner_id):
                    delete_workspace_document(
                        workspace_id,
                        owner_id,
                        document["id"],
                    )
                st.session_state.confirm_clear_library = False
                st.rerun()
        with cancel_column:
            if st.button("Cancel clear"):
                st.session_state.confirm_clear_library = False
                st.rerun()


class _StoredUpload:
    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


def _render_collections(workspace_id: str, owner_id: str) -> None:
    st.title("Collections")
    with st.form("create-collection", clear_on_submit=True):
        name = st.text_input("Collection name", placeholder="e.g. Biology exam")
        create = st.form_submit_button("Create collection")
    if create:
        try:
            create_collection(workspace_id, owner_id, name)
            st.success("Collection created.")
        except ValueError as error:
            st.error(str(error))

    collections = list_collections(workspace_id, owner_id)
    documents = list_documents(workspace_id, owner_id)
    for collection in collections:
        with st.expander(
            f"{collection['name']} · {collection['document_count']} documents"
        ):
            with st.form(f"rename-collection-{collection['id']}"):
                renamed = st.text_input(
                    "Rename collection",
                    value=collection["name"],
                    key=f"rename-name-{collection['id']}",
                )
                rename = st.form_submit_button("Save name")
            if rename:
                try:
                    rename_collection(
                        workspace_id,
                        owner_id,
                        collection["id"],
                        renamed,
                    )
                    st.success("Collection renamed.")
                except ValueError as error:
                    st.error(str(error))

            if st.button(
                "Delete collection",
                key=f"delete-collection-{collection['id']}",
            ):
                delete_collection(workspace_id, owner_id, collection["id"])
                st.rerun()

    if not documents:
        st.info("Upload documents in Knowledge Library before organizing them.")
        return

    st.subheader("Assign documents")
    collection_options = {"No collection": None}
    collection_options.update(
        {collection["name"]: collection["id"] for collection in collections}
    )
    for document in documents:
        assigned = collections_for_document(
            workspace_id,
            owner_id,
            document["id"],
        )
        current_id = assigned[0]["id"] if assigned else None
        option_names = list(collection_options)
        current_name = next(
            (
                option_name
                for option_name, option_id in collection_options.items()
                if option_id == current_id
            ),
            "No collection",
        )
        left, middle, right = st.columns([2, 2, 1])
        left.write(document["filename"])
        with middle:
            selected_name = st.selectbox(
                f"Collection for {document['filename']}",
                option_names,
                index=option_names.index(current_name),
                key=f"document-collection-{document['id']}",
                label_visibility="collapsed",
            )
        with right:
            if st.button(
                "Move",
                key=f"move-document-{document['id']}",
            ):
                move_document(
                    workspace_id,
                    owner_id,
                    document["id"],
                    collection_options[selected_name],
                )
                st.toast("Document organization updated.")


def _render_search(workspace_id: str, owner_id: str) -> None:
    st.title("Search Knowledge")
    collections = list_collections(workspace_id, owner_id)
    documents = [
        item
        for item in list_documents(workspace_id, owner_id)
        if item["status"] == "ready" and item["deletion_state"] is None
    ]
    scope_names = ["All knowledge", "One collection", "One document"]
    scope = st.selectbox("Search scope", scope_names)
    collection_id = None
    document_id = None
    if scope == "One collection":
        if not collections:
            st.info("Create a collection first.")
            return
        collection_names = {item["id"]: item["name"] for item in collections}
        collection_id = st.selectbox(
            "Collection",
            list(collection_names),
            format_func=collection_names.__getitem__,
        )
    elif scope == "One document":
        if not documents:
            st.info("Upload and index a document first.")
            return
        document_names = {item["id"]: item["filename"] for item in documents}
        selected_document = st.selectbox(
            "Document",
            list(document_names),
            format_func=document_names.__getitem__,
        )
        document_id = selected_document

    query = st.text_input("Search your study materials", placeholder="Enter a question or topic")
    if query.strip():
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            st.error("Set GOOGLE_API_KEY in .env to search your indexed materials.")
            return
        sources = search_knowledge(
            workspace_id,
            owner_id,
            query,
            collection_id=collection_id,
            document_id=document_id,
        )
        if not sources:
            st.info("No matching passages were found in this scope.")
        for source in sources:
            page = source.metadata.get("page")
            location = f" · Page {page}" if page is not None else ""
            with st.expander(f"{source.metadata.get('source', 'Unknown file')}{location}"):
                st.write(source.page_content)


def _render_memory_suggestion(
    workspace_id: str,
    owner_id: str,
    conversation_id: str,
) -> None:
    suggestion_key = "pending_memory_suggestion"
    suggestion = st.session_state.get(suggestion_key)
    if not suggestion or suggestion.get("conversation_id") != conversation_id:
        return
    st.info("Review this AI-suggested memory. It is not saved until you approve it.")
    with st.form("approve-memory-suggestion"):
        category = st.selectbox(
            "Memory category",
            MEMORY_CATEGORIES,
            format_func=lambda value: _CATEGORY_LABELS[value],
        )
        content = st.text_area("Suggested memory", value=suggestion["content"])
        approve = st.form_submit_button("Approve and save")
    if approve:
        create_memory(
            workspace_id,
            owner_id,
            category,
            content,
            source={
                "type": "conversation_suggestion",
                "conversation_id": conversation_id,
            },
        )
        st.session_state.pop(suggestion_key, None)
        st.success("Memory saved.")
    if st.button("Dismiss suggestion"):
        st.session_state.pop(suggestion_key, None)
        st.rerun()


def _render_assistant_actions(
    workspace_id: str,
    owner_id: str,
    conversation_id: str,
    message: dict[str, Any],
    messages: list[dict[str, Any]],
) -> None:
    copy_column, save_column, suggest_column, positive_column, negative_column, again_column = st.columns(
        [1.1, 1.4, 1.7, 0.6, 0.6, 0.8]
    )
    with copy_column:
        with st.popover("Copy", icon=":material/content_copy:"):
            st.code(message["content"], language="text", wrap_lines=True)
    with save_column:
        if st.button(
            "Save memory",
            key=f"save-memory-{message['id']}",
            icon=":material/bookmark_add:",
        ):
            create_memory(
                workspace_id,
                owner_id,
                "saved_knowledge",
                message["content"],
                source={
                    "type": "assistant_answer",
                    "conversation_id": conversation_id,
                    "citations": message.get("sources", []),
                },
            )
            st.toast("Answer saved to Memories.")
    with suggest_column:
        if st.button(
            "Suggest memory",
            key=f"suggest-memory-{message['id']}",
            icon=":material/auto_awesome:",
        ):
            try:
                suggestion = suggest_memory(
                    [
                        {"role": item["role"], "content": item["content"]}
                        for item in messages
                    ]
                )
                if suggestion:
                    st.session_state.pending_memory_suggestion = {
                        "conversation_id": conversation_id,
                        "content": suggestion,
                    }
                    st.rerun()
                else:
                    st.info("No durable memory suggestion for this conversation.")
            except GoogleGenerativeAIError as error:
                st.error(f"Gemini could not suggest a memory: {error}")
    with positive_column:
        if st.button("↑", key=f"feedback-up-{message['id']}", help="Helpful"):
            set_message_feedback(
                workspace_id,
                owner_id,
                message["id"],
                "positive",
            )
            st.toast("Thanks for the feedback.")
    with negative_column:
        if st.button("↓", key=f"feedback-down-{message['id']}", help="Needs improvement"):
            set_message_feedback(
                workspace_id,
                owner_id,
                message["id"],
                "negative",
            )
            st.toast("Thanks for the feedback.")
    with again_column:
        if message.get("prompt") and st.button(
            "Again",
            key=f"regenerate-{message['id']}",
            help="Regenerate this answer",
        ):
            st.session_state.regenerate_message_id = message["id"]
            st.rerun()


def _render_chat(
    workspace_id: str,
    owner_id: str,
    academic_level: str,
) -> None:
    conversation_id = _ensure_active_conversation(workspace_id, owner_id)
    conversation = get_conversation(workspace_id, owner_id, conversation_id)
    st.title(conversation["title"])
    messages = list_messages(workspace_id, owner_id, conversation_id)

    collections = list_collections(workspace_id, owner_id)
    documents = [
        document
        for document in list_documents(workspace_id, owner_id)
        if document["status"] == "ready"
        and document["deletion_state"] is None
    ]
    scope = st.selectbox(
        "Answer from",
        ["All knowledge", "A collection", "One document"],
        key=f"chat-scope-{conversation_id}",
    )
    collection_id = None
    document_id = None
    scope_ready = True
    if scope == "A collection":
        if collections:
            collection_names = {item["id"]: item["name"] for item in collections}
            selected_collection = st.selectbox(
                "Collection",
                list(collection_names),
                format_func=collection_names.__getitem__,
                key=f"chat-collection-{conversation_id}",
            )
            collection_id = selected_collection
        else:
            st.caption("Create a collection to use this scope.")
            scope_ready = False
    elif scope == "One document":
        if documents:
            document_names = {
                item["id"]: item["filename"] for item in documents
            }
            selected_document = st.selectbox(
                "Document",
                list(document_names),
                format_func=document_names.__getitem__,
                key=f"chat-document-{conversation_id}",
            )
            document_id = selected_document
        else:
            st.caption("Upload and index a document to use this scope.")
            scope_ready = False

    for message_index, message in enumerate(messages):
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                st.markdown(message["content"])
                _show_sources(message["sources"])
                _render_assistant_actions(
                    workspace_id,
                    owner_id,
                    conversation_id,
                    message,
                    messages[: message_index + 1],
                )

    _render_memory_suggestion(workspace_id, owner_id, conversation_id)

    pending_regeneration = st.session_state.get("regenerate_message_id")
    if pending_regeneration:
        _regenerate_message(
            workspace_id,
            owner_id,
            pending_regeneration,
            messages,
            academic_level,
            collection_id,
            document_id,
        )
        return

    submission = st.chat_input(
        "Ask anything about your study materials...",
        accept_file="multiple",
        file_type=list(SUPPORTED_FILE_TYPES),
        max_upload_size=max_upload_size_megabytes(),
        disabled=not scope_ready,
    )
    if submission is None:
        return
    prompt, attachments = _submission_parts(submission)
    if attachments:
        _process_uploads(workspace_id, owner_id, attachments)
    if not prompt:
        if attachments:
            st.rerun()
        return

    append_message(
        workspace_id,
        owner_id,
        conversation_id,
        "user",
        prompt,
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    response_text = ""
    sources: list[dict[str, Any]] = []
    with st.chat_message("assistant"):
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            response_text = "Add GOOGLE_API_KEY to your .env file before asking questions."
            st.error(response_text)
        else:
            try:
                with st.spinner("StudentStudyBuddy is thinking..."):
                    response = answer_in_workspace(
                        workspace_id,
                        owner_id,
                        prompt,
                        academic_level,
                        history=[
                            {"role": item["role"], "content": item["content"]}
                            for item in messages
                        ],
                        collection_id=collection_id,
                        document_id=document_id,
                    )
                    streamed = st.write_stream(response.stream)
                if not isinstance(streamed, str):
                    raise TypeError("The streamed answer was not text.")
                response_text = streamed
                sources = _citation_records(response.sources)
                _show_sources(sources)
            except GoogleRateLimitError as error:
                response_text = f"Gemini's rate limit was reached. {error}"
                st.error(response_text)
            except GoogleGenerativeAIError as error:
                response_text = f"Gemini request failed: {error}"
                st.error(response_text)

    append_message(
        workspace_id,
        owner_id,
        conversation_id,
        "assistant",
        response_text,
        sources=sources,
        prompt=prompt,
    )
    st.rerun()


def _regenerate_message(
    workspace_id: str,
    owner_id: str,
    message_id: str,
    messages: list[dict[str, Any]],
    academic_level: str,
    collection_id: str | None,
    document_id: str | None,
) -> None:
    index = next(
        (position for position, item in enumerate(messages) if item["id"] == message_id),
        None,
    )
    if index is None or not messages[index].get("prompt"):
        st.session_state.pop("regenerate_message_id", None)
        return
    message = messages[index]
    user_message_index = index - 1
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in messages[:user_message_index]
    ]
    prompt = str(message["prompt"])
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        st.error("Add GOOGLE_API_KEY to your .env file before regenerating answers.")
        st.session_state.pop("regenerate_message_id", None)
        return
    with st.chat_message("assistant"):
        try:
            response = answer_in_workspace(
                workspace_id,
                owner_id,
                prompt,
                academic_level,
                history=history,
                collection_id=collection_id,
                document_id=document_id,
            )
            streamed = st.write_stream(response.stream)
            if not isinstance(streamed, str):
                raise TypeError("The streamed answer was not text.")
            sources = _citation_records(response.sources)
            _show_sources(sources)
        except GoogleRateLimitError as error:
            st.error(f"Gemini's rate limit was reached. {error}")
            st.session_state.pop("regenerate_message_id", None)
            return
        except GoogleGenerativeAIError as error:
            st.error(f"Gemini request failed: {error}")
            st.session_state.pop("regenerate_message_id", None)
            return
    replace_assistant_message(
        workspace_id,
        owner_id,
        message_id,
        streamed,
        sources=sources,
        prompt=prompt,
    )
    st.session_state.pop("regenerate_message_id", None)
    st.rerun()


def _submission_parts(submission: Any) -> tuple[str, list[Any]]:
    if isinstance(submission, str):
        return submission.strip(), []
    if isinstance(submission, dict):
        return str(submission.get("text", "")).strip(), list(
            submission.get("files", [])
        )
    return str(getattr(submission, "text", "")).strip(), list(
        getattr(submission, "files", [])
    )


def _render_memories(workspace_id: str, owner_id: str) -> None:
    st.title("Saved Memories")
    with st.form("create-memory", clear_on_submit=True):
        category = st.selectbox(
            "Category",
            MEMORY_CATEGORIES,
            format_func=lambda value: _CATEGORY_LABELS[value],
        )
        content = st.text_area("Memory")
        save = st.form_submit_button("Save memory")
    if save:
        try:
            create_memory(workspace_id, owner_id, category, content)
            st.success("Memory saved.")
        except ValueError as error:
            st.error(str(error))

    for memory in list_memories(workspace_id, owner_id):
        with st.expander(
            f"{_CATEGORY_LABELS[memory['category']]} · {memory['created_at']}"
        ):
            with st.form(f"edit-memory-{memory['id']}"):
                edited_category = st.selectbox(
                    "Category",
                    MEMORY_CATEGORIES,
                    index=MEMORY_CATEGORIES.index(memory["category"]),
                    format_func=lambda value: _CATEGORY_LABELS[value],
                    key=f"memory-category-{memory['id']}",
                )
                edited_content = st.text_area(
                    "Content",
                    value=memory["content"],
                    key=f"memory-content-{memory['id']}",
                )
                save_changes = st.form_submit_button("Save changes")
            if save_changes:
                update_memory(
                    workspace_id,
                    owner_id,
                    memory["id"],
                    category=edited_category,
                    content=edited_content,
                    source=memory["source"],
                )
                st.success("Memory updated.")
            if memory["source"]:
                st.caption("Source information")
                st.json(memory["source"])
            if st.button("Delete memory", key=f"delete-memory-{memory['id']}"):
                delete_memory(workspace_id, owner_id, memory["id"])
                st.rerun()


def _render_history(workspace_id: str, owner_id: str) -> None:
    st.title("Chat History")
    search = st.text_input("Search conversations")
    conversations = list_conversations(
        workspace_id,
        owner_id,
        search=search,
    )
    if not conversations:
        st.info("No conversations found.")
        return

    for conversation in conversations:
        with st.container(border=True):
            st.markdown(f"**{conversation['title']}**")
            st.caption(f"Updated {conversation['updated_at']}")
            open_column, rename_column, delete_column = st.columns([1, 2, 1])
            with open_column:
                if st.button(
                    "Continue",
                    key=f"continue-{conversation['id']}",
                ):
                    st.session_state.active_conversation_id = conversation["id"]
                    st.session_state.active_page = "AI Chat"
                    st.rerun()
            with rename_column:
                with st.popover("Rename"):
                    with st.form(f"rename-chat-{conversation['id']}"):
                        title = st.text_input(
                            "Conversation title",
                            value=conversation["title"],
                            key=f"chat-title-{conversation['id']}",
                        )
                        rename = st.form_submit_button("Save")
                    if rename:
                        try:
                            rename_conversation(
                                workspace_id,
                                owner_id,
                                conversation["id"],
                                title,
                            )
                            st.success("Conversation renamed.")
                        except ValueError as error:
                            st.error(str(error))
            with delete_column:
                if st.button(
                    "Delete",
                    key=f"delete-chat-{conversation['id']}",
                ):
                    st.session_state.confirm_delete_conversation = conversation["id"]
            if st.session_state.get("confirm_delete_conversation") == conversation["id"]:
                st.warning("Delete this conversation? Documents and memories remain.")
                confirm_column, cancel_column = st.columns(2)
                with confirm_column:
                    if st.button(
                        "Confirm delete",
                        key=f"confirm-chat-delete-{conversation['id']}",
                    ):
                        delete_conversation(
                            workspace_id,
                            owner_id,
                            conversation["id"],
                        )
                        if st.session_state.active_conversation_id == conversation["id"]:
                            st.session_state.active_conversation_id = None
                        st.session_state.confirm_delete_conversation = None
                        st.rerun()
                with cancel_column:
                    if st.button(
                        "Cancel",
                        key=f"cancel-chat-delete-{conversation['id']}",
                    ):
                        st.session_state.confirm_delete_conversation = None
                        st.rerun()


def _render_home(workspace_id: str, owner_id: str, workspace: dict[str, str]) -> None:
    st.title("Your Second Brain")
    st.write(
        "A persistent workspace for study materials, conversations, and memories."
    )
    documents = list_documents(workspace_id, owner_id)
    conversations = list_conversations(workspace_id, owner_id)
    memories = list_memories(workspace_id, owner_id)
    first, second, third = st.columns(3)
    first.metric("Documents", len(documents))
    second.metric("Conversations", len(conversations))
    third.metric("Saved memories", len(memories))
    if not documents:
        st.info("Your personal knowledge library is empty. Upload materials to begin.")
    st.caption(
        f"{workspace['name']} · persistent workspace · owner: {workspace['owner_id']}"
    )


def _render_settings(workspace_id: str, owner_id: str, workspace: dict[str, str]) -> None:
    st.title("Settings")
    st.subheader("Learning profile")
    current_level = get_preference(
        workspace_id,
        owner_id,
        "academic_level",
        default="College Student",
    )
    if current_level not in ACADEMIC_LEVELS:
        current_level = "College Student"
    level = st.selectbox(
        "Academic level",
        ACADEMIC_LEVELS,
        index=ACADEMIC_LEVELS.index(current_level),
        key="settings-academic-level",
    )
    if st.button("Save learning profile"):
        set_preference(workspace_id, owner_id, "academic_level", level)
        st.session_state.academic_level = level
        st.success("Learning profile saved.")
    st.divider()
    st.subheader("Workspace")
    st.write(f"Name: {workspace['name']}")
    st.caption(
        "This app is running as a local personal workspace. Multi-user access "
        "requires an authentication provider to supply a distinct owner ID."
    )


workspace = get_personal_workspace()
workspace_id = workspace["id"]
owner_id = workspace["owner_id"]
recovery_issues = reconcile_workspace_documents(workspace_id, owner_id)
_init_workspace_state(workspace_id, owner_id)
active_page = _render_sidebar(workspace)
for recovery_issue in recovery_issues:
    st.error(f"Document recovery is pending: {recovery_issue}")

if active_page == "Home":
    _render_home(workspace_id, owner_id, workspace)
elif active_page == "AI Chat":
    _render_chat(
        workspace_id,
        owner_id,
        st.session_state.academic_level,
    )
elif active_page == "Knowledge Library":
    _render_library(workspace_id, owner_id)
elif active_page == "Collections":
    _render_collections(workspace_id, owner_id)
elif active_page == "Search Knowledge":
    _render_search(workspace_id, owner_id)
elif active_page == "Saved Memories":
    _render_memories(workspace_id, owner_id)
elif active_page == "Chat History":
    _render_history(workspace_id, owner_id)
else:
    _render_settings(workspace_id, owner_id, workspace)
