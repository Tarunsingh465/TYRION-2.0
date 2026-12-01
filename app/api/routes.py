from typing import List, Optional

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
from app.services.chat_service import ChatService
from app.services.cleanup_service import CleanupService
from app.services.ingest_service import IngestService
from app.services.session_service import SessionContext, SessionService
from app.vision.quota_manager import get_quota_manager

router = APIRouter(
    prefix="/api/v1",
    tags=["RAG API"],
)

ingest_service = IngestService()
chat_service = ChatService()
quota_manager = get_quota_manager()
session_service = SessionService()
cleanup_service = CleanupService(session_service=session_service)


async def require_session(
    request: Request,
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-ID"),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    _: None = Depends(verify_backend_api_key),
) -> SessionContext:
    """Validate per-visitor session credentials and enforce rate limiting."""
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
async def start_session(
    request: Request,
    payload: SessionStartRequest | None = None,
    _: None = Depends(verify_backend_api_key),
):
    """
    Create an isolated per-visitor RAG session and log client IP/device metadata.
    """
    body_ip = payload.ip_address if payload else None
    client_ip = extract_client_ip(request, body_ip=body_ip)
    rate_limiter.check(f"session_start:{client_ip}", max(10, settings.RATE_LIMIT_REQUESTS_PER_MINUTE // 2))

    user_agent = (payload.user_agent if payload and payload.user_agent else None) or request.headers.get("user-agent", "")
    timezone_str = payload.timezone if payload and payload.timezone else ""

    # Run throttled TTL cleanup in the background of session creation
    try:
        cleanup_service.cleanup_expired_sessions(vector_store=ingest_service.pipeline.vector_store)
    except Exception:
        pass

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
    session: SessionContext = Depends(require_session),
):
    """
    Upload one or more documents into the caller's isolated session workspace.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    try:
        cleanup_service.cleanup_expired_sessions(vector_store=ingest_service.pipeline.vector_store)
    except Exception:
        pass

    return await ingest_service.ingest_documents(
        files,
        session_id=session.session_id,
        expires_at_epoch=session.expires_at_epoch,
    )


@router.get(
    "/documents",
    summary="List Uploaded Documents",
)
async def list_documents(
    session: SessionContext = Depends(require_session),
):
    docs = ingest_service.list_documents(session_id=session.session_id)
    details = ingest_service.list_document_details(session_id=session.session_id)
    chunking = ingest_service.get_chunking_config()
    return {
        "documents": docs,
        "document_details": details,
        "chunking": chunking,
    }


@router.delete(
    "/documents",
    summary="Delete All Documents in Session",
)
async def delete_all_documents(
    session: SessionContext = Depends(require_session),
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
async def delete_document(
    document_name: str,
    session: SessionContext = Depends(require_session),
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
async def get_vision_budget(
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
async def chat(
    request: ChatRequest,
    session: SessionContext = Depends(require_session),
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
async def admin_pinecone_stats(
    _: None = Depends(verify_admin_api_key),
):
    return ingest_service.pipeline.vector_store.get_index_stats()


@router.delete(
    "/admin/pinecone",
    summary="Admin: Wipe All Vectors From Pinecone",
)
async def admin_wipe_pinecone(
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
