import threading
import time
from typing import Any, Callable, List, Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, Request, UploadFile

from app.core.config import settings
from app.core.security import (
    extract_client_ip,
    rate_limiter,
    verify_admin_api_key,
    verify_backend_api_key,
)
from app.schemas.request import ChatRequest, SessionStartRequest
from app.schemas.response import ChatResponse

router = APIRouter(
    prefix="/api/v1",
    tags=["RAG API"],
)


class _LazyServiceProxy:
    """
    Thread-safe lazy proxy that defers heavy ML/Pinecone/Vision/DB imports and
    initialization until first actual use so uvicorn binds and serves /health immediately.
    """

    def __init__(self, factory: Callable[[], Any]):
        object.__setattr__(self, "_factory", factory)
        object.__setattr__(self, "_instance", None)
        object.__setattr__(self, "_lock", threading.Lock())

    def _get(self) -> Any:
        inst = object.__getattribute__(self, "_instance")
        if inst is None:
            lock = object.__getattribute__(self, "_lock")
            with lock:
                inst = object.__getattribute__(self, "_instance")
                if inst is None:
                    inst = object.__getattribute__(self, "_factory")()
                    object.__setattr__(self, "_instance", inst)
        return inst

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._get(), name, value)


def _build_ingest_service():
    from app.services.ingest_service import IngestService
    return IngestService()


def _build_chat_service():
    from app.services.chat_service import ChatService
    return ChatService()


def _build_quota_manager():
    from app.vision.quota_manager import get_quota_manager
    return get_quota_manager()


def _build_session_service():
    from app.services.session_service import SessionService
    return SessionService()


def _build_cleanup_service():
    from app.services.cleanup_service import CleanupService
    return CleanupService(session_service=session_service._get())


ingest_service = _LazyServiceProxy(_build_ingest_service)
chat_service = _LazyServiceProxy(_build_chat_service)
quota_manager = _LazyServiceProxy(_build_quota_manager)
session_service = _LazyServiceProxy(_build_session_service)
cleanup_service = _LazyServiceProxy(_build_cleanup_service)


_cleanup_trigger_lock = threading.Lock()
_last_cleanup_trigger_mono: float = 0.0
_CLEANUP_TRIGGER_INTERVAL_SECONDS = 60.0


def _trigger_background_cleanup() -> None:
    """Fire-and-forget throttled TTL cleanup without spawning thread storms."""
    global _last_cleanup_trigger_mono
    now_mono = time.monotonic()
    with _cleanup_trigger_lock:
        if _last_cleanup_trigger_mono and (now_mono - _last_cleanup_trigger_mono) < _CLEANUP_TRIGGER_INTERVAL_SECONDS:
            return
        _last_cleanup_trigger_mono = now_mono

    def _worker():
        try:
            cleanup_service.cleanup_expired_sessions()
        except Exception:
            pass

    threading.Thread(target=_worker, name="ttl-cleanup", daemon=True).start()


def require_session(
    request: Request,
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-ID"),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    _: None = Depends(verify_backend_api_key),
):
    """Validate per-visitor session credentials and enforce rate limiting (threadpool)."""
    client_ip = extract_client_ip(request)
    rate_limiter.check(f"api:{client_ip}", settings.RATE_LIMIT_REQUESTS_PER_MINUTE)
    return session_service.validate_session(x_session_id, x_session_token)


# =====================================================
# Sessions
# =====================================================

@router.post(
    "/session/start",
    summary="Start Isolated Private Session",
)
def start_session(
    request: Request,
    payload: SessionStartRequest | None = None,
    _: None = Depends(verify_backend_api_key),
):
    """
    Create an isolated per-visitor RAG session and log client IP/device metadata.
    Runs in FastAPI's worker threadpool so synchronous DB calls never block /health.
    """
    body_ip = payload.ip_address if payload else None
    client_ip = extract_client_ip(request, body_ip=body_ip)
    rate_limiter.check(f"session_start:{client_ip}", max(10, settings.RATE_LIMIT_REQUESTS_PER_MINUTE // 2))

    user_agent = (payload.user_agent if payload and payload.user_agent else None) or request.headers.get("user-agent", "")
    timezone_str = payload.timezone if payload and payload.timezone else ""

    _trigger_background_cleanup()

    return session_service.create_session(
        ip_address=client_ip,
        user_agent=user_agent,
        timezone_str=timezone_str,
    )


# =====================================================
# Documents
# =====================================================

@router.post(
    "/upload",
    summary="Upload Documents",
)
async def upload_documents(
    files: List[UploadFile] = File(...),
    session=Depends(require_session),
):
    """
    Upload one or more documents into the caller's isolated session workspace.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    _trigger_background_cleanup()

    return await ingest_service.ingest_documents(
        files,
        session_id=session.session_id,
        expires_at_epoch=session.expires_at_epoch,
    )


def _lightweight_list_documents(session_id: Optional[str] = None) -> tuple[list[str], list[dict], dict]:
    """
    List session files, metadata, and chunking config WITHOUT initializing
    Pinecone, Gemini Vision, Embedder, or DocumentLoader.
    """
    from pathlib import Path
    from app.core.constants import UPLOAD_FOLDER
    from app.core.security import safe_session_dir

    chunking = {
        "strategy": "medium",
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
    }
    base_dir = Path(UPLOAD_FOLDER)
    try:
        upload_dir = safe_session_dir(base_dir, session_id) if session_id else base_dir
    except ValueError:
        return [], [], chunking

    if not upload_dir.exists():
        return [], [], chunking

    names = sorted(
        f.name for f in upload_dir.iterdir()
        if f.is_file() and not f.name.startswith(".")
    )
    if not names:
        return [], [], chunking

    meta_map = session_service.get_session_documents_map(session_id) if session_id else {}
    details = [
        {
            "file_name": name,
            "file_type": meta_map.get(name, {}).get("file_type") or Path(name).suffix.lower(),
            "doc_type": meta_map.get(name, {}).get("doc_type") or "document",
            "discipline": meta_map.get(name, {}).get("discipline") or "general",
            "chunk_count": int(meta_map.get(name, {}).get("chunk_count", 0)),
            "uploaded_at": meta_map.get(name, {}).get("uploaded_at"),
        }
        for name in names
    ]
    return names, details, chunking


@router.get(
    "/documents",
    summary="List Uploaded Documents",
)
def list_documents(
    session=Depends(require_session),
):
    docs, details, chunking = _lightweight_list_documents(session_id=session.session_id)
    return {
        "documents": docs,
        "document_details": details,
        "chunking": chunking,
    }


@router.delete(
    "/documents",
    summary="Delete All Documents in Session",
)
def delete_all_documents(
    session=Depends(require_session),
):
    count = ingest_service.delete_all_documents(session_id=session.session_id)
    return {
        "message": f"Successfully deleted {count} document(s) and cleared your session workspace.",
        "deleted_count": count,
    }


@router.delete(
    "/documents/{document_name}",
    summary="Delete Document",
)
def delete_document(
    document_name: str,
    session=Depends(require_session),
):
    success = ingest_service.delete_document(document_name, session_id=session.session_id)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_name}' not found.",
        )
    return {
        "message": f"{document_name} deleted successfully."
    }


# =====================================================
# Vision & Quota Management
# =====================================================

@router.get(
    "/vision/budget",
    summary="Get Vision & Embedding API Quota and Budget Statistics",
)
def get_vision_budget(
    _: None = Depends(verify_backend_api_key),
):
    """
    Returns real-time client-side quota metrics:
    - Calls today vs configured daily budget
    - Estimated remaining budget
    - Images processed and cached hits
    - Rate limit errors and failed requests
    - Local OCR vs cloud vision breakdown
    """
    return quota_manager.get_stats()


# =====================================================
# Chat
# =====================================================

@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Chat with RAG Assistant",
)
def chat(
    request: ChatRequest,
    session=Depends(require_session),
):
    return chat_service.chat(
        question=request.question,
        document_id=request.document_id,
        top_k=request.top_k,
        history=request.history,
        retrieval_mode=request.retrieval_mode,
        session_id=session.session_id,
        client_ip=session.ip_address,
    )


# =====================================================
# Admin Maintenance (Locked behind X-Admin-Key)
# =====================================================

@router.get(
    "/admin/pinecone/stats",
    summary="Admin: Inspect Pinecone Vector Counts",
)
def admin_pinecone_stats(
    _: None = Depends(verify_admin_api_key),
):
    return ingest_service.pipeline.vector_store.get_index_stats()


@router.delete(
    "/admin/pinecone",
    summary="Admin: Wipe All Vectors From Pinecone",
)
def admin_wipe_pinecone(
    include_local: bool = True,
    purge_db: bool = False,
    _: None = Depends(verify_admin_api_key),
):
    """
    Delete EVERY indexed vector in Pinecone across all namespaces.
    Disabled (403) unless ADMIN_API_KEY is configured and matched via X-Admin-Key.
    """
    result = cleanup_service.wipe_all_pinecone_and_active_storage(
        vector_store=ingest_service.pipeline.vector_store,
        include_local=include_local,
        purge_db=purge_db,
    )
    return {
        "message": f"Wiped {result['deleted_vector_count']} vector(s) from Pinecone index '{result['index_name']}'.",
        **result,
    }
