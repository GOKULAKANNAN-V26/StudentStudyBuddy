import json
import logging
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .config import ApiSettings
from .dependencies import (
    ServiceModules,
    get_api_settings,
    get_local_workspace_id,
    get_service_modules,
)
from .errors import ApiError

logger = logging.getLogger(__name__)
router = APIRouter()

AcademicLevel = Literal[
    "School Student",
    "High School Student",
    "College Student",
    "Working Professional",
    "Research Fellow",
]


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="New chat", max_length=200)


class ConversationRename(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)


class ChatMessageCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    academic_level: AcademicLevel | None = None


class _StreamFinished:
    pass


_STREAM_FINISHED = _StreamFinished()


def _next_event(iterator: Iterator[str]) -> str | _StreamFinished:
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_FINISHED


def _safe_filename(filename: str) -> str:
    return Path(filename.replace("\\", "/")).name


def _conversation_view(conversation: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": conversation["id"],
        "title": conversation["title"],
        "created_at": conversation["created_at"],
        "updated_at": conversation["updated_at"],
    }


def _serialize_sources(sources: list[Any]) -> list[dict[str, Any]]:
    serialized = []
    for index, source in enumerate(sources, start=1):
        if isinstance(source, Document):
            metadata = source.metadata
            filename = metadata.get("source") or "Unknown file"
            page = metadata.get("page")
            snippet = source.page_content
        elif isinstance(source, dict):
            metadata = source.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            filename = (
                source.get("filename")
                or metadata.get("source")
                or "Unknown file"
            )
            page = source.get("page", metadata.get("page"))
            snippet = (
                source.get("snippet")
                or source.get("page_content")
                or source.get("excerpt")
                or ""
            )
        else:
            continue

        page_value = page if isinstance(page, (int, float, str)) else None
        citation = (
            f"[S{index}, p. {page_value}]"
            if page_value is not None
            else f"[S{index}]"
        )
        serialized.append(
            {
                "citation": citation,
                "filename": _safe_filename(str(filename)),
                "page": page_value,
                "snippet": str(snippet),
            }
        )
    return serialized


def _message_view(message: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": message["id"],
        "role": message["role"],
        "content": message["content"],
        "sources": _serialize_sources(message.get("sources") or []),
        "prompt": message.get("prompt"),
        "feedback": message.get("feedback"),
        "created_at": message["created_at"],
    }


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _not_found(_error: LookupError, resource: str) -> ApiError:
    message = str(_error) or f"{resource.title()} was not found."
    return ApiError(404, f"{resource}_not_found", message)


def _service_unavailable(error: Exception, resource: str) -> ApiError:
    logger.error(
        "%s service operation failed.",
        resource,
        exc_info=(type(error), error, error.__traceback__),
    )
    return ApiError(
        503,
        f"{resource}_unavailable",
        f"The {resource} service is currently unavailable.",
    )


@router.get("/conversations")
def list_workspace_conversations(
    search: str = "",
    limit: int = Query(default=100, ge=1, le=500),
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, list[dict[str, Any]]]:
    workspace_id = get_local_workspace_id(settings)
    try:
        conversations = services.conversations.list_conversations(
            workspace_id,
            settings.owner_id,
            search=search,
            limit=limit,
            database_path=settings.database_path,
        )
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error
    return {
        "conversations": [
            _conversation_view(conversation) for conversation in conversations
        ]
    }


@router.post("/conversations", status_code=201)
def create_workspace_conversation(
    request: ConversationCreate | None = None,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, Any]:
    workspace_id = get_local_workspace_id(settings)
    try:
        conversation = services.conversations.create_conversation(
            workspace_id,
            settings.owner_id,
            request.title if request is not None else "New chat",
            database_path=settings.database_path,
        )
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error
    return _conversation_view(conversation)


@router.get("/conversations/{conversation_id}")
def get_workspace_conversation(
    conversation_id: str,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, Any]:
    workspace_id = get_local_workspace_id(settings)
    try:
        conversation = services.conversations.get_conversation(
            workspace_id,
            settings.owner_id,
            conversation_id,
            database_path=settings.database_path,
        )
    except LookupError as error:
        raise _not_found(error, "conversation") from error
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error
    return _conversation_view(conversation)


@router.patch("/conversations/{conversation_id}")
def rename_workspace_conversation(
    conversation_id: str,
    request: ConversationRename,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, Any]:
    workspace_id = get_local_workspace_id(settings)
    try:
        conversation = services.conversations.rename_conversation(
            workspace_id,
            settings.owner_id,
            conversation_id,
            request.title,
            database_path=settings.database_path,
        )
    except LookupError as error:
        raise _not_found(error, "conversation") from error
    except ValueError as error:
        raise ApiError(422, "invalid_conversation", str(error)) from error
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error
    return _conversation_view(conversation)


@router.delete("/conversations/{conversation_id}")
def delete_workspace_conversation(
    conversation_id: str,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, str]:
    workspace_id = get_local_workspace_id(settings)
    try:
        services.conversations.delete_conversation(
            workspace_id,
            settings.owner_id,
            conversation_id,
            database_path=settings.database_path,
        )
    except LookupError as error:
        raise _not_found(error, "conversation") from error
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error
    return {"id": conversation_id, "status": "deleted"}


@router.get("/conversations/{conversation_id}/messages")
def list_workspace_messages(
    conversation_id: str,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, list[dict[str, Any]]]:
    workspace_id = get_local_workspace_id(settings)
    try:
        messages = services.conversations.list_messages(
            workspace_id,
            settings.owner_id,
            conversation_id,
            database_path=settings.database_path,
        )
    except LookupError as error:
        raise _not_found(error, "conversation") from error
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error
    return {"messages": [_message_view(message) for message in messages]}


@router.post("/conversations/{conversation_id}/messages/stream")
async def stream_workspace_message(
    conversation_id: str,
    request: ChatMessageCreate,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> StreamingResponse:
    workspace_id = get_local_workspace_id(settings)
    content = request.content.strip()
    if not content:
        raise ApiError(422, "invalid_message", "Message content cannot be empty.")

    try:
        await run_in_threadpool(
            services.conversations.get_conversation,
            workspace_id,
            settings.owner_id,
            conversation_id,
            database_path=settings.database_path,
        )
        previous_messages = await run_in_threadpool(
            services.conversations.list_messages,
            workspace_id,
            settings.owner_id,
            conversation_id,
            database_path=settings.database_path,
        )
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in previous_messages
            if message["role"] in {"user", "assistant"}
        ]
    except LookupError as error:
        raise _not_found(error, "conversation") from error
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error

    try:
        academic_level = request.academic_level
        if academic_level is None:
            academic_level = await run_in_threadpool(
                services.memories.get_preference,
                workspace_id,
                settings.owner_id,
                "academic_level",
                default="College Student",
                database_path=settings.database_path,
            )
        if academic_level not in {
            "School Student",
            "High School Student",
            "College Student",
            "Working Professional",
            "Research Fellow",
        }:
            academic_level = "College Student"
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "workspace preference") from error

    try:
        await run_in_threadpool(
            services.conversations.append_message,
            workspace_id,
            settings.owner_id,
            conversation_id,
            "user",
            content,
            prompt=content,
            database_path=settings.database_path,
        )
    except LookupError as error:
        raise _not_found(error, "conversation") from error
    except (sqlite3.Error, RuntimeError) as error:
        raise _service_unavailable(error, "conversation") from error

    def event_stream():
        answer = None
        completed = False
        try:
            answer = services.knowledge.answer_in_workspace(
                workspace_id,
                settings.owner_id,
                content,
                academic_level,
                history=history,
                database_path=settings.database_path,
            )
            sources = _serialize_sources(answer.sources)
            yield _sse_event("sources", {"sources": sources})

            response_parts: list[str] = []
            for token in answer.stream:
                if not isinstance(token, str):
                    raise TypeError("The answer stream returned a non-text token.")
                if not token:
                    continue
                response_parts.append(token)
                yield _sse_event("delta", {"text": token})

            response_text = "".join(response_parts)
            assistant_message = services.conversations.append_message(
                workspace_id,
                settings.owner_id,
                conversation_id,
                "assistant",
                response_text,
                sources=sources,
                prompt=content,
                database_path=settings.database_path,
            )
            completed = True
            yield _sse_event(
                "done",
                {
                    "conversation_id": conversation_id,
                    "message_id": assistant_message["id"],
                },
            )
        except Exception:
            logger.exception(
                "Chat generation failed for conversation %s.",
                conversation_id,
            )
            yield _sse_event(
                "error",
                {
                    "code": "chat_generation_failed",
                    "message": "The answer could not be completed. Please retry.",
                },
            )
        finally:
            if not completed and answer is not None:
                close_stream = getattr(answer.stream, "close", None)
                if callable(close_stream):
                    try:
                        close_stream()
                    except Exception:
                        logger.exception(
                            "Could not close the interrupted answer stream."
                        )

    async def async_event_stream():
        iterator = event_stream()
        try:
            while True:
                chunk = await run_in_threadpool(_next_event, iterator)
                if isinstance(chunk, _StreamFinished):
                    break
                yield chunk
        finally:
            iterator.close()

    return StreamingResponse(
        async_event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
