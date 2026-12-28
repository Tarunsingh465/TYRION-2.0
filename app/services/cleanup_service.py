from datetime import datetime, timezone
from pathlib import Path
import shutil
import threading
import time
from typing import TYPE_CHECKING, Optional

from app.core.constants import BM25_FOLDER, UPLOAD_FOLDER
from app.core.logger import get_logger
from app.core.security import is_valid_session_id, safe_session_dir
from app.retrieval.bm25 import BM25Manager
from app.services.session_service import SessionService

if TYPE_CHECKING:
    from app.vectorstore.pinecone import PineconeManager

logger = get_logger()

_cleanup_lock = threading.Lock()
_last_cleanup_monotonic: float = 0.0
_MIN_CLEANUP_INTERVAL_SECONDS = 60.0


class CleanupService:
    """Purges expired or manually deleted session files, BM25 indexes, and Pinecone vectors."""

    def __init__(self, session_service: Optional[SessionService] = None):
        self.session_service = session_service or SessionService()

    def purge_local_session_files(self, session_id: str) -> None:
        if not is_valid_session_id(session_id):
            return
        try:
            session_upload_dir = safe_session_dir(Path(UPLOAD_FOLDER), session_id)
            if session_upload_dir.exists():
                shutil.rmtree(session_upload_dir, ignore_errors=True)
        except Exception as e:
            logger.warning(f"Failed removing local upload dir for {session_id}: {e}")

        try:
            BM25Manager().delete_session_index(session_id)
        except Exception as e:
            logger.warning(f"Failed removing BM25 index for {session_id}: {e}")

    def purge_session_storage(
        self,
        session_id: str,
        vector_store: Optional["PineconeManager"] = None,
    ) -> None:
        """Immediately remove all uploads, BM25 index, and Pinecone vectors for session_id."""
        self.purge_local_session_files(session_id)
        try:
            if vector_store is None:
                from app.vectorstore.pinecone import PineconeManager
                vs = PineconeManager()
            else:
                vs = vector_store
            vs.delete_by_session(session_id)
        except Exception as e:
            logger.warning(f"Could not delete Pinecone vectors for session {session_id}: {e}")

    def cleanup_expired_sessions(
        self,
        vector_store: Optional["PineconeManager"] = None,
        force: bool = False,
    ) -> int:
        """
        Clean up expired sessions' disk files, BM25 indexes, and Pinecone vectors.
        Throttled by default so hot endpoints do not repeatedly hit DB/Pinecone.
        """
        global _last_cleanup_monotonic

        now_mono = time.monotonic()
        if not force and (now_mono - _last_cleanup_monotonic) < _MIN_CLEANUP_INTERVAL_SECONDS:
            return 0

        if not _cleanup_lock.acquire(blocking=False):
            return 0

        try:
            if not force and (time.monotonic() - _last_cleanup_monotonic) < _MIN_CLEANUP_INTERVAL_SECONDS:
                return 0
            _last_cleanup_monotonic = time.monotonic()

            now = datetime.now(timezone.utc)
            expired_ids = self.session_service.get_expired_uncleaned_session_ids(now=now)

            for sid in expired_ids:
                self.purge_local_session_files(sid)

            # Sweep expired Pinecone vectors across all expired sessions in one filter delete
            if expired_ids or force:
                try:
                    if vector_store is None:
                        from app.vectorstore.pinecone import PineconeManager
                        vs = PineconeManager()
                    else:
                        vs = vector_store
                    vs.delete_expired(int(now.timestamp()))
                except Exception as e:
                    logger.debug(f"Pinecone TTL vector cleanup notice: {e}")

            if expired_ids:
                self.session_service.mark_sessions_cleaned(expired_ids)
                logger.info(f"TTL cleanup purged storage for {len(expired_ids)} expired session(s).")

            # Clean stray expired BM25/upload dirs whose DB session was deleted externally
            self._sweep_orphaned_local_dirs(expired_ids)

            return len(expired_ids)
        finally:
            _cleanup_lock.release()

    def _sweep_orphaned_local_dirs(self, known_expired: list[str]) -> None:
        for sid in known_expired:
            self.purge_local_session_files(sid)
        bm25_dir = Path(BM25_FOLDER)
        upload_root = Path(UPLOAD_FOLDER)
        # Ensure empty root folders exist safely
        bm25_dir.mkdir(parents=True, exist_ok=True)
        upload_root.mkdir(parents=True, exist_ok=True)

    def wipe_all_pinecone_and_active_storage(
        self,
        vector_store: Optional["PineconeManager"] = None,
        include_local: bool = True,
        purge_db: bool = False,
    ) -> dict:
        """
        Admin operation: delete EVERY indexed vector from Pinecone across all namespaces,
        and optionally synchronize local uploads/BM25 and DB session records.
        """
        if vector_store is None:
            from app.vectorstore.pinecone import PineconeManager
            vs = PineconeManager()
        else:
            vs = vector_store
        pinecone_result = vs.wipe_all_vectors()

        removed_local_items = 0
        removed_bm25_items = 0
        if include_local:
            upload_root = Path(UPLOAD_FOLDER)
            if upload_root.exists():
                for entry in upload_root.iterdir():
                    if entry.name.startswith("."):
                        continue
                    try:
                        if entry.is_dir():
                            shutil.rmtree(entry, ignore_errors=True)
                            removed_local_items += 1
                        elif entry.is_file():
                            entry.unlink(missing_ok=True)
                            removed_local_items += 1
                    except Exception as e:
                        logger.warning(f"Failed removing local upload entry '{entry.name}': {e}")

            removed_bm25_items = BM25Manager().clear_all()

        if purge_db:
            db_affected = self.session_service.purge_all_session_records()
        elif include_local:
            db_affected = self.session_service.mark_all_sessions_cleaned()
        else:
            db_affected = 0

        return {
            **pinecone_result,
            "local_upload_entries_removed": removed_local_items,
            "bm25_indexes_cleared": removed_bm25_items,
            "db_sessions_affected": db_affected,
            "db_purged": purge_db,
        }
