import os
from pathlib import Path
import shutil
from typing import Optional
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.constants import MAX_FILE_SIZE_MB, MAX_TOTAL_UPLOAD_MB, UPLOAD_FOLDER, UploadLimitError
from app.core.logger import get_logger
from app.core.security import safe_session_dir, safe_session_file
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.bm25 import BM25Manager
from app.services.session_service import SessionService
from app.vision.quota_manager import get_quota_manager

logger = get_logger()


class IngestService:

    def __init__(self):
        self.pipeline = IngestionPipeline()
        self.session_service = SessionService()

    def _resolve_upload_dir(self, session_id: Optional[str]) -> Path:
        base_dir = Path(UPLOAD_FOLDER)
        if session_id:
            return safe_session_dir(base_dir, session_id)
        return base_dir

    async def ingest_documents(
        self,
        files: list[UploadFile],
        session_id: Optional[str] = None,
        expires_at_epoch: Optional[int] = None,
    ):
        get_quota_manager().reset_upload_session()

        if len(files) > settings.MAX_FILES_PER_UPLOAD:
            raise HTTPException(
                status_code=400,
                detail=f"Too many files in one upload (max {settings.MAX_FILES_PER_UPLOAD}).",
            )

        try:
            upload_dir = self._resolve_upload_dir(session_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        upload_dir.mkdir(parents=True, exist_ok=True)
        existing_docs = set(self.list_documents(session_id=session_id))
        max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
        max_total_bytes = MAX_TOTAL_UPLOAD_MB * 1024 * 1024
        total_upload_bytes = 0
        read_chunk_size = 1024 * 1024  # Stream in 1 MB chunks to avoid 20-200 MB RAM spikes

        paths: list[Path] = []
        file_mappings: list[tuple[Path, Path]] = []
        existed_before_any = False
        staging_dir = upload_dir / f".staging_{uuid4().hex[:10]}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            for file in files:
                if not file.filename:
                    raise HTTPException(
                        status_code=400,
                        detail="Upload contained a file with no filename.",
                    )

                try:
                    if session_id:
                        final_path = safe_session_file(Path(UPLOAD_FOLDER), session_id, file.filename)
                    else:
                        safe_filename = Path(file.filename).name.strip()
                        if not safe_filename or safe_filename in {".", ".."} or safe_filename.startswith("."):
                            raise ValueError("Invalid filename.")
                        final_path = upload_dir / safe_filename
                except ValueError as e:
                    raise HTTPException(status_code=400, detail=str(e))

                if final_path.name not in existing_docs and len(existing_docs) + len(paths) >= settings.MAX_ACTIVE_DOCS_PER_SESSION:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Session document limit reached (max {settings.MAX_ACTIVE_DOCS_PER_SESSION} files). Please remove unused documents first.",
                    )

                if final_path.exists():
                    existed_before_any = True

                # Stream straight into hidden staging dir so large uploads never spike RAM
                # and failed/timed-out uploads NEVER leave ghost files in Knowledge Base.
                staged_path = staging_dir / final_path.name
                file_bytes = 0
                with open(staged_path, "wb") as buffer:
                    while True:
                        chunk = await file.read(read_chunk_size)
                        if not chunk:
                            break
                        file_bytes += len(chunk)
                        total_upload_bytes += len(chunk)
                        if file_bytes > max_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail=f"File '{final_path.name}' exceeds the {MAX_FILE_SIZE_MB} MB size limit.",
                            )
                        if total_upload_bytes > max_total_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Total upload batch exceeds the {MAX_TOTAL_UPLOAD_MB} MB limit. Upload fewer or smaller files at once.",
                            )
                        buffer.write(chunk)

                if file_bytes == 0:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Uploaded file '{final_path.name}' is empty.",
                    )

                logger.success(f"Saved: {final_path.name} ({file_bytes / 1024:.1f} KB)")
                paths.append(staged_path)
                file_mappings.append((staged_path, final_path))

            if session_id is not None:
                result = await run_in_threadpool(
                    self.pipeline.ingest,
                    paths,
                    session_id=session_id,
                    expires_at_epoch=expires_at_epoch,
                    cleanup_existing=existed_before_any,
                )
            else:
                result = await run_in_threadpool(self.pipeline.ingest, paths)

            # Atomically promote staged files into active session folder ONLY after indexing succeeds
            for staged_path, final_path in file_mappings:
                os.replace(staged_path, final_path)

            if session_id:
                svc = getattr(self, "session_service", None) or SessionService()
                await run_in_threadpool(
                    svc.log_documents,
                    session_id,
                    result.get("document_records", []),
                )

            return result
        except HTTPException:
            raise
        except UploadLimitError as e:
            logger.warning(f"Upload rejected by resource limit: {e}")
            raise HTTPException(status_code=413, detail=str(e))
        except ValueError as e:
            logger.error(f"Ingestion failed with validation error: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            err_lower = str(e).lower()
            logger.error(f"Ingestion failed with unexpected error: {e}")
            if "429" in err_lower or "resource_exhausted" in err_lower or "quota" in err_lower or "rate limit" in err_lower:
                raise HTTPException(
                    status_code=429,
                    detail="Upstream embedding or vision API rate limit exceeded. Please wait a minute and retry.",
                )
            if "timeout" in err_lower or "timed out" in err_lower or "deadline" in err_lower:
                raise HTTPException(
                    status_code=504,
                    detail="Document indexing timed out while contacting upstream AI/vector services. Please retry.",
                )
            raise HTTPException(status_code=500, detail="Document ingestion failed.")
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def list_documents(self, session_id: Optional[str] = None) -> list[str]:
        try:
            upload_dir = self._resolve_upload_dir(session_id)
        except ValueError:
            return []
        if not upload_dir.exists():
            return []
        return sorted(
            [
                f.name
                for f in upload_dir.iterdir()
                if f.is_file() and not f.name.startswith(".")
            ]
        )

    def list_document_details(self, session_id: Optional[str] = None) -> list[dict]:
        """Return active filenames enriched with chunk count, doc_type, discipline, and file_type."""
        names = self.list_documents(session_id=session_id)
        if not names:
            return []
        svc = getattr(self, "session_service", None) or SessionService()
        meta_map = svc.get_session_documents_map(session_id) if session_id else {}
        details: list[dict] = []
        for name in names:
            info = meta_map.get(name, {})
            details.append(
                {
                    "file_name": name,
                    "file_type": info.get("file_type") or Path(name).suffix.lower(),
                    "doc_type": info.get("doc_type") or "document",
                    "discipline": info.get("discipline") or "general",
                    "chunk_count": int(info.get("chunk_count", 0)),
                    "uploaded_at": info.get("uploaded_at"),
                }
            )
        return details

    def get_chunking_config(self) -> dict:
        splitter = self.pipeline.splitter
        return {
            "strategy": splitter.strategy_name,
            "chunk_size": splitter.chunk_size,
            "chunk_overlap": splitter.chunk_overlap,
        }

    def delete_document(self, document_name: str, session_id: Optional[str] = None) -> bool:
        try:
            if session_id:
                file_path = safe_session_file(Path(UPLOAD_FOLDER), session_id, document_name)
                safe_name = file_path.name
            else:
                safe_name = Path(document_name).name
                file_path = Path(UPLOAD_FOLDER) / safe_name
        except ValueError:
            return False

        file_deleted = False
        if file_path.exists() and file_path.is_file():
            file_path.unlink()
            file_deleted = True
            logger.info(f"Deleted local file: {safe_name}")

        try:
            if session_id:
                self.pipeline.vector_store.delete_document_for_session(safe_name, session_id=session_id)
            else:
                self.pipeline.vector_store.index.delete(filter={"file_name": {"$eq": safe_name}})
                self.pipeline.vector_store.index.delete(filter={"source": {"$eq": safe_name}})
            logger.info(f"Deleted vectors for '{safe_name}' from Pinecone")
        except Exception as e:
            logger.warning(f"Could not delete vectors from Pinecone for {safe_name}: {e}")

        try:
            if session_id:
                removed_bm25 = BM25Manager().get_index(session_id).remove_document_by_filename(safe_name)
            else:
                removed_bm25 = self.pipeline.bm25_index.remove_document_by_filename(safe_name)
            logger.info(f"Removed {removed_bm25} chunk(s) from BM25 index for '{safe_name}'.")
        except Exception as e:
            logger.warning(f"Could not remove BM25 chunks for {safe_name}: {e}")

        return file_deleted

    def delete_all_documents(self, session_id: Optional[str] = None) -> int:
        """
        Delete all uploaded documents and vectors for the caller's session only.
        """
        try:
            upload_dir = self._resolve_upload_dir(session_id)
        except ValueError:
            return 0

        count = 0
        if upload_dir.exists():
            for f in upload_dir.iterdir():
                if f.is_file() and not f.name.startswith("."):
                    try:
                        f.unlink()
                        count += 1
                    except Exception as e:
                        logger.warning(f"Failed to delete {f.name}: {e}")
            if session_id:
                try:
                    shutil.rmtree(upload_dir, ignore_errors=True)
                except Exception:
                    pass
            logger.info(f"Deleted {count} local uploaded file(s).")

        try:
            if session_id:
                self.pipeline.vector_store.delete_by_session(session_id)
                logger.success(f"Purged vectors for session {session_id[:8]}... from Pinecone.")
            else:
                self.pipeline.vector_store.delete_all()
                logger.success("Purged all vectors from Pinecone index.")
        except Exception as e:
            logger.warning(f"Could not purge Pinecone vectors: {e}")

        try:
            if session_id:
                BM25Manager().delete_session_index(session_id)
                logger.success(f"Cleared BM25 sparse index for session {session_id[:8]}...")
            else:
                self.pipeline.bm25_index.clear()
                logger.success("Cleared BM25 sparse index.")
        except Exception as e:
            logger.warning(f"Could not clear BM25 index: {e}")

        return count
