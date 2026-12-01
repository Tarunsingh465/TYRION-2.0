from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from typing import Any, Optional

from fastapi import HTTPException
from sqlalchemy import func

from app.core.config import settings
from app.core.logger import get_logger
from app.core.security import (
    generate_session_credentials,
    hash_session_token,
    is_valid_session_id,
    sanitize_header_text,
    sanitize_ip,
    verify_constant_time,
)
from app.db.database import get_db_session
from app.db.models import DocumentLog, QueryLog, RagSession

logger = get_logger()


def ensure_utc(dt: datetime) -> datetime:
    """Normalize naive SQLite/MySQL datetimes to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class SessionContext:
    session_id: str
    ip_address: str
    expires_at: datetime

    @property
    def expires_at_epoch(self) -> int:
        return int(ensure_utc(self.expires_at).timestamp())


class SessionService:
    """Handles per-visitor session creation, token validation, and audit logging."""

    def create_session(
        self,
        ip_address: str,
        user_agent: str = "",
        timezone_str: str = "",
    ) -> dict[str, Any]:
        session_id, session_token = generate_session_credentials()
        now = datetime.now(timezone.utc)
        ttl_minutes = max(1, int(settings.SESSION_TTL_MINUTES))
        expires_at = now + timedelta(minutes=ttl_minutes)

        clean_ip = sanitize_ip(ip_address)
        clean_ua = sanitize_header_text(user_agent, max_len=512)
        clean_tz = sanitize_header_text(timezone_str, max_len=64)

        with get_db_session() as db:
            record = RagSession(
                session_id=session_id,
                token_hash=hash_session_token(session_token),
                ip_address=clean_ip,
                user_agent=clean_ua,
                timezone=clean_tz,
                created_at=now,
                last_active_at=now,
                expires_at=expires_at,
                storage_cleaned=False,
            )
            db.add(record)

        logger.info(f"Created isolated session {session_id[:8]}... from IP={clean_ip} (TTL={ttl_minutes}m)")
        return {
            "session_id": session_id,
            "session_token": session_token,
            "ip_address": clean_ip,
            "expires_at": expires_at.isoformat(),
            "ttl_minutes": ttl_minutes,
        }

    def validate_session(
        self,
        session_id: Optional[str],
        session_token: Optional[str],
    ) -> SessionContext:
        if not is_valid_session_id(session_id) or not session_token:
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid session credentials. Please refresh to start a private session.",
            )

        sid = session_id.strip()
        tok_hash = hash_session_token(session_token.strip())
        now = datetime.now(timezone.utc)
        ttl_minutes = max(1, int(settings.SESSION_TTL_MINUTES))

        with get_db_session() as db:
            record = db.get(RagSession, sid)
            if record is None or not verify_constant_time(record.token_hash, tok_hash):
                raise HTTPException(
                    status_code=401,
                    detail="Invalid session credentials. Please refresh to start a private session.",
                )

            exp_utc = ensure_utc(record.expires_at)
            if exp_utc <= now or record.storage_cleaned:
                raise HTTPException(
                    status_code=401,
                    detail="Session expired due to inactivity. Starting a fresh private session.",
                )

            # Sliding TTL refresh while active
            new_exp = now + timedelta(minutes=ttl_minutes)
            record.last_active_at = now
            record.expires_at = new_exp

            return SessionContext(
                session_id=record.session_id,
                ip_address=record.ip_address,
                expires_at=new_exp,
            )

    def log_documents(self, session_id: str, records: list[dict[str, Any]]) -> None:
        if not records or not is_valid_session_id(session_id):
            return
        try:
            now = datetime.now(timezone.utc)
            with get_db_session() as db:
                if db.get(RagSession, session_id) is None:
                    return
                for item in records:
                    db.add(
                        DocumentLog(
                            session_id=session_id,
                            file_name=sanitize_header_text(item.get("file_name", ""), max_len=255),
                            file_type=sanitize_header_text(item.get("file_type", ""), max_len=32),
                            doc_type=sanitize_header_text(item.get("doc_type", ""), max_len=64),
                            discipline=sanitize_header_text(item.get("discipline", ""), max_len=64),
                            chunk_count=int(item.get("chunk_count", 0)),
                            uploaded_at=now,
                        )
                    )
        except Exception as e:
            logger.warning(f"Failed to record document metadata log for session {session_id}: {e}")

    def log_query(
        self,
        session_id: str,
        ip_address: str,
        question: str,
        answer: Optional[str],
        sources: list[dict[str, Any]] | None = None,
        route: str = "rag",
    ) -> None:
        if not is_valid_session_id(session_id):
            return
        try:
            compact_sources = [
                {
                    "source": s.get("source"),
                    "page": s.get("page"),
                    "slide_number": s.get("slide_number"),
                    "sheet_name": s.get("sheet_name"),
                }
                for s in (sources or [])
            ]
            answer_text = str(answer or "").strip()
            answer_preview = answer_text[:1000] + ("..." if len(answer_text) > 1000 else "")
            now = datetime.now(timezone.utc)

            with get_db_session() as db:
                if db.get(RagSession, session_id) is None:
                    return
                db.add(
                    QueryLog(
                        session_id=session_id,
                        ip_address=sanitize_ip(ip_address),
                        question=str(question),
                        answer_preview=answer_preview,
                        sources_json=json.dumps(compact_sources),
                        route=sanitize_header_text(route, max_len=64),
                        created_at=now,
                    )
                )
        except Exception as e:
            logger.warning(f"Failed to record query log for session {session_id}: {e}")

    def get_expired_uncleaned_session_ids(self, now: datetime | None = None) -> list[str]:
        ref_now = now or datetime.now(timezone.utc)
        with get_db_session() as db:
            rows = (
                db.query(RagSession.session_id)
                .filter(RagSession.storage_cleaned.is_(False))
                .filter(RagSession.expires_at <= ref_now)
                .all()
            )
            return [r[0] for r in rows]

    def mark_sessions_cleaned(self, session_ids: list[str]) -> None:
        if not session_ids:
            return
        with get_db_session() as db:
            (
                db.query(RagSession)
                .filter(RagSession.session_id.in_(session_ids))
                .update({RagSession.storage_cleaned: True}, synchronize_session=False)
            )

    def get_session_documents_map(self, session_id: str) -> dict[str, dict[str, Any]]:
        """Return latest metadata per uploaded filename for an active session."""
        if not is_valid_session_id(session_id):
            return {}
        try:
            with get_db_session() as db:
                rows = (
                    db.query(DocumentLog)
                    .filter(DocumentLog.session_id == session_id.strip())
                    .order_by(DocumentLog.uploaded_at.asc(), DocumentLog.id.asc())
                    .all()
                )
                doc_map: dict[str, dict[str, Any]] = {}
                for row in rows:
                    doc_map[row.file_name] = {
                        "file_name": row.file_name,
                        "file_type": row.file_type,
                        "doc_type": row.doc_type,
                        "discipline": row.discipline,
                        "chunk_count": int(row.chunk_count or 0),
                        "uploaded_at": ensure_utc(row.uploaded_at).isoformat(),
                    }
                return doc_map
        except Exception as e:
            logger.warning(f"Failed to fetch document metadata map for session {session_id}: {e}")
            return {}

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with get_db_session() as db:
            sessions = (
                db.query(RagSession)
                .order_by(RagSession.created_at.desc())
                .limit(limit)
                .all()
            )
            result = []
            for s in sessions:
                doc_count = (
                    db.query(func.count(DocumentLog.id))
                    .filter(DocumentLog.session_id == s.session_id)
                    .scalar()
                    or 0
                )
                query_count = (
                    db.query(func.count(QueryLog.id))
                    .filter(QueryLog.session_id == s.session_id)
                    .scalar()
                    or 0
                )
                result.append(
                    {
                        "session_id": s.session_id,
                        "ip_address": s.ip_address,
                        "user_agent": s.user_agent,
                        "timezone": s.timezone,
                        "created_at": ensure_utc(s.created_at).isoformat(),
                        "last_active_at": ensure_utc(s.last_active_at).isoformat(),
                        "expires_at": ensure_utc(s.expires_at).isoformat(),
                        "storage_cleaned": s.storage_cleaned,
                        "doc_count": int(doc_count),
                        "query_count": int(query_count),
                    }
                )
            return result

    def get_session_details(self, session_id: str) -> dict[str, Any] | None:
        if not is_valid_session_id(session_id):
            return None
        with get_db_session() as db:
            s = db.get(RagSession, session_id.strip())
            if s is None:
                return None
            docs = (
                db.query(DocumentLog)
                .filter(DocumentLog.session_id == s.session_id)
                .order_by(DocumentLog.uploaded_at.asc())
                .all()
            )
            queries = (
                db.query(QueryLog)
                .filter(QueryLog.session_id == s.session_id)
                .order_by(QueryLog.created_at.asc())
                .all()
            )
            return {
                "session_id": s.session_id,
                "ip_address": s.ip_address,
                "user_agent": s.user_agent,
                "timezone": s.timezone,
                "created_at": ensure_utc(s.created_at).isoformat(),
                "last_active_at": ensure_utc(s.last_active_at).isoformat(),
                "expires_at": ensure_utc(s.expires_at).isoformat(),
                "storage_cleaned": s.storage_cleaned,
                "documents": [
                    {
                        "file_name": d.file_name,
                        "file_type": d.file_type,
                        "doc_type": d.doc_type,
                        "discipline": d.discipline,
                        "chunk_count": d.chunk_count,
                        "uploaded_at": ensure_utc(d.uploaded_at).isoformat(),
                    }
                    for d in docs
                ],
                "queries": [
                    {
                        "id": q.id,
                        "ip_address": q.ip_address,
                        "question": q.question,
                        "answer_preview": q.answer_preview,
                        "sources_json": q.sources_json,
                        "route": q.route,
                        "created_at": ensure_utc(q.created_at).isoformat(),
                    }
                    for q in queries
                ],
            }

    def delete_session_record(self, session_id: str) -> bool:
        if not is_valid_session_id(session_id):
            return False
        with get_db_session() as db:
            s = db.get(RagSession, session_id.strip())
            if s is None:
                return False
            db.delete(s)
            return True

    def mark_all_sessions_cleaned(self) -> int:
        with get_db_session() as db:
            updated = (
                db.query(RagSession)
                .filter(RagSession.storage_cleaned.is_(False))
                .update({RagSession.storage_cleaned: True}, synchronize_session=False)
            )
            return int(updated or 0)

    def purge_all_session_records(self) -> int:
        with get_db_session() as db:
            db.query(QueryLog).delete(synchronize_session=False)
            db.query(DocumentLog).delete(synchronize_session=False)
            count = db.query(RagSession).delete(synchronize_session=False)
            return int(count or 0)
