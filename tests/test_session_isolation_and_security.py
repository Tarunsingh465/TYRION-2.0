"""
Security, Multi-Tenant Session Isolation, Audit Logging, and TTL Cleanup Tests.
TYRION-2.0
"""

from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.constants import BM25_FOLDER, UPLOAD_FOLDER
from app.core.security import rate_limiter, safe_session_dir, safe_session_file
from app.db.database import get_db_session, normalize_database_url, reset_engine_for_testing
from app.db.manage_sessions import cmd_delete, cmd_inspect, cmd_list, cmd_pinecone_stats, cmd_wipe_pinecone
from app.db.models import DocumentLog, QueryLog, RagSession
from app.retrieval.bm25 import BM25Manager
from app.services.cleanup_service import CleanupService
from app.services.session_service import SessionService


class TestSessionIsolationAndSecurity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test_dir = Path(tempfile.mkdtemp(prefix="tyrion_sec_test_"))
        cls._prev_db_url = settings.DATABASE_URL
        cls._prev_backend_key = settings.BACKEND_API_KEY
        cls._prev_admin_key = settings.ADMIN_API_KEY
        cls._prev_rate_limit = settings.RATE_LIMIT_REQUESTS_PER_MINUTE
        cls._prev_ttl = settings.SESSION_TTL_MINUTES
        cls._prev_max_docs = settings.MAX_ACTIVE_DOCS_PER_SESSION
        cls._prev_max_files = settings.MAX_FILES_PER_UPLOAD

        settings.DATABASE_URL = f"sqlite:///{(cls.test_dir / 'sec_audit.db').as_posix()}"
        settings.BACKEND_API_KEY = ""
        settings.RATE_LIMIT_REQUESTS_PER_MINUTE = 200
        settings.SESSION_TTL_MINUTES = 120
        reset_engine_for_testing()

        from app.main import app

        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        settings.DATABASE_URL = cls._prev_db_url
        settings.BACKEND_API_KEY = cls._prev_backend_key
        settings.ADMIN_API_KEY = cls._prev_admin_key
        settings.RATE_LIMIT_REQUESTS_PER_MINUTE = cls._prev_rate_limit
        settings.SESSION_TTL_MINUTES = cls._prev_ttl
        settings.MAX_ACTIVE_DOCS_PER_SESSION = cls._prev_max_docs
        settings.MAX_FILES_PER_UPLOAD = cls._prev_max_files
        reset_engine_for_testing()
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def setUp(self):
        rate_limiter.reset()
        settings.BACKEND_API_KEY = ""
        settings.RATE_LIMIT_REQUESTS_PER_MINUTE = 200
        self.created_sessions: list[str] = []

    def tearDown(self):
        cleanup = CleanupService()
        for sid in self.created_sessions:
            cleanup.purge_local_session_files(sid)
            try:
                SessionService().delete_session_record(sid)
            except Exception:
                pass

    def _start_session(self, ip: str = "203.0.113.10", ua: str = "TestBrowser/1.0", tz: str = "Asia/Kolkata") -> dict:
        resp = self.client.post(
            "/api/v1/session/start",
            json={"ip_address": ip, "user_agent": ua, "timezone": tz},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.created_sessions.append(data["session_id"])
        return {
            "session_id": data["session_id"],
            "session_token": data["session_token"],
            "headers": {
                "X-Session-ID": data["session_id"],
                "X-Session-Token": data["session_token"],
            },
        }

    # -------------------------------------------------------------
    # 1. URL Normalization & Security Headers
    # -------------------------------------------------------------
    def test_database_url_normalization(self):
        self.assertEqual(normalize_database_url(""), "sqlite:///data/tyrion_local.db")
        self.assertEqual(
            normalize_database_url("postgres://u:p@host:5432/db"),
            "postgresql+psycopg://u:p@host:5432/db",
        )
        self.assertEqual(
            normalize_database_url("postgresql://u:p@host:5432/db?sslmode=require"),
            "postgresql+psycopg://u:p@host:5432/db?sslmode=require",
        )
        self.assertEqual(
            normalize_database_url("mysql://root:pw@localhost:3306/tyrion_db"),
            "mysql+pymysql://root:pw@localhost:3306/tyrion_db",
        )

    def test_security_headers_present(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")
        self.assertEqual(resp.headers.get("referrer-policy"), "no-referrer")

    # -------------------------------------------------------------
    # 2. Authentication, Token Hashing & Backend Secret Enforcement
    # -------------------------------------------------------------
    def test_endpoints_reject_missing_or_wrong_session_credentials(self):
        sess = self._start_session()

        # Unauthenticated calls must return 401
        self.assertEqual(self.client.get("/api/v1/documents").status_code, 401)
        self.assertEqual(self.client.delete("/api/v1/documents").status_code, 401)
        self.assertEqual(self.client.post("/api/v1/chat", json={"question": "hi"}).status_code, 401)

        # Wrong token for valid session_id must return 401
        bad_headers = {"X-Session-ID": sess["session_id"], "X-Session-Token": "wrong-token"}
        self.assertEqual(self.client.get("/api/v1/documents", headers=bad_headers).status_code, 401)

        # Raw token must never be stored in DB (only SHA-256 hash)
        with get_db_session() as db:
            row = db.get(RagSession, sess["session_id"])
            self.assertIsNotNone(row)
            self.assertNotEqual(row.token_hash, sess["session_token"])
            self.assertEqual(len(row.token_hash), 64)
            self.assertEqual(row.ip_address, "203.0.113.10")
            self.assertEqual(row.user_agent, "TestBrowser/1.0")
            self.assertEqual(row.timezone, "Asia/Kolkata")

    def test_backend_api_key_enforcement(self):
        settings.BACKEND_API_KEY = "super-secret-render-key"
        try:
            self.assertEqual(self.client.post("/api/v1/session/start", json={}).status_code, 403)
            self.assertEqual(self.client.get("/api/v1/vision/budget").status_code, 403)

            ok_resp = self.client.post(
                "/api/v1/session/start",
                json={"ip_address": "198.51.100.5"},
                headers={"X-Backend-Key": "super-secret-render-key"},
            )
            self.assertEqual(ok_resp.status_code, 200)
            self.created_sessions.append(ok_resp.json()["session_id"])
        finally:
            settings.BACKEND_API_KEY = ""

    # -------------------------------------------------------------
    # 3. Cross-User File, BM25, Pinecone & Delete Isolation
    # -------------------------------------------------------------
    @patch("app.vectorstore.pinecone.PineconeManager.add_documents")
    @patch("app.vectorstore.pinecone.PineconeManager.delete_document_for_session")
    @patch("app.vectorstore.pinecone.PineconeManager.delete_by_session")
    def test_cross_user_isolation_even_with_identical_filenames(
        self, mock_del_session, mock_del_doc, mock_add_docs
    ):
        mock_add_docs.side_effect = lambda chunks: [c.metadata["chunk_id"] for c in chunks]

        user1 = self._start_session(ip="203.0.113.11")
        user2 = self._start_session(ip="203.0.113.12")

        # User 1 uploads report.md
        r1 = self.client.post(
            "/api/v1/upload",
            files=[("files", ("report.md", io.BytesIO(b"User1 reactor limit is 412 Celsius."), "text/markdown"))],
            headers=user1["headers"],
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        u1_chunk_ids = r1.json()["vector_ids"]
        self.assertTrue(all(cid.startswith(f"{user1['session_id']}_") for cid in u1_chunk_ids))

        # User 2 must see 0 documents and cannot delete User 1's file
        list2 = self.client.get("/api/v1/documents", headers=user2["headers"])
        self.assertEqual(list2.json()["documents"], [])
        self.assertEqual(
            self.client.delete("/api/v1/documents/report.md", headers=user2["headers"]).status_code,
            404,
        )

        # User 2 wipes all documents -> must NOT touch User 1's files or BM25
        wipe2 = self.client.delete("/api/v1/documents", headers=user2["headers"])
        self.assertEqual(wipe2.status_code, 200)
        mock_del_session.assert_called_with(user2["session_id"])
        list1 = self.client.get("/api/v1/documents", headers=user1["headers"])
        list1_data = list1.json()
        self.assertEqual(list1_data["documents"], ["report.md"])
        self.assertEqual(len(list1_data["document_details"]), 1)
        self.assertEqual(list1_data["document_details"][0]["file_name"], "report.md")
        self.assertGreaterEqual(list1_data["document_details"][0]["chunk_count"], 1)
        self.assertIn("chunking", list1_data)
        self.assertEqual(list1_data["chunking"]["strategy"], "medium")

        # User 2 uploads their own report.md -> completely separate disk/BM25/chunk_id
        r2 = self.client.post(
            "/api/v1/upload",
            files=[("files", ("report.md", io.BytesIO(b"User2 boiler steam pressure is 90 bar."), "text/markdown"))],
            headers=user2["headers"],
        )
        self.assertEqual(r2.status_code, 200, r2.text)
        u2_chunk_ids = r2.json()["vector_ids"]
        self.assertTrue(all(cid.startswith(f"{user2['session_id']}_") for cid in u2_chunk_ids))
        self.assertTrue(set(u1_chunk_ids).isdisjoint(set(u2_chunk_ids)))

        # BM25 isolation verification
        bm25_u1 = BM25Manager().get_index(user1["session_id"]).search(
            "steam pressure boiler", active_documents=["report.md"], session_id=user1["session_id"]
        )
        self.assertEqual(bm25_u1, [], "User 1 BM25 search must never leak User 2 content.")

        bm25_u2 = BM25Manager().get_index(user2["session_id"]).search(
            "reactor Celsius", active_documents=["report.md"], session_id=user2["session_id"]
        )
        self.assertEqual(bm25_u2, [], "User 2 BM25 search must never leak User 1 content.")

    # -------------------------------------------------------------
    # 4. Audit Database Logging (Filename + Metadata + Queries Only)
    # -------------------------------------------------------------
    @patch("app.vectorstore.pinecone.PineconeManager.add_documents")
    def test_audit_database_logs_metadata_and_queries(self, mock_add_docs):
        mock_add_docs.side_effect = lambda chunks: [c.metadata["chunk_id"] for c in chunks]
        sess = self._start_session(ip="198.51.100.77")

        secret_body = b"TOP SECRET TEXT THAT MUST NOT BE STORED IN SQL"
        up_resp = self.client.post(
            "/api/v1/upload",
            files=[("files", ("secret_manual.md", io.BytesIO(secret_body), "text/markdown"))],
            headers=sess["headers"],
        )
        self.assertEqual(up_resp.status_code, 200)

        chat_resp = self.client.post(
            "/api/v1/chat",
            json={"question": "Who developed you?"},
            headers=sess["headers"],
        )
        self.assertEqual(chat_resp.status_code, 200)
        self.assertIn("Tarun", chat_resp.json()["answer"])

        with get_db_session() as db:
            docs = db.query(DocumentLog).filter(DocumentLog.session_id == sess["session_id"]).all()
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].file_name, "secret_manual.md")
            self.assertEqual(docs[0].file_type, ".md")
            self.assertGreaterEqual(docs[0].chunk_count, 1)

            queries = db.query(QueryLog).filter(QueryLog.session_id == sess["session_id"]).all()
            self.assertEqual(len(queries), 1)
            self.assertEqual(queries[0].question, "Who developed you?")
            self.assertEqual(queries[0].ip_address, "198.51.100.77")
            self.assertEqual(queries[0].route, "zero_api")

        # Verify CLI inspect & list & delete work end-to-end
        self.assertEqual(cmd_list(10), 0)
        self.assertEqual(cmd_inspect(sess["session_id"]), 0)

        with patch("app.vectorstore.pinecone.PineconeManager.delete_by_session") as mock_pine_del:
            self.assertEqual(cmd_delete(sess["session_id"]), 0)
            mock_pine_del.assert_called_once_with(sess["session_id"])

        with get_db_session() as db:
            self.assertIsNone(db.get(RagSession, sess["session_id"]))
            self.assertEqual(db.query(DocumentLog).filter(DocumentLog.session_id == sess["session_id"]).count(), 0)
            self.assertEqual(db.query(QueryLog).filter(QueryLog.session_id == sess["session_id"]).count(), 0)

    # -------------------------------------------------------------
    # 5. TTL Auto-Cleanup & Storage Purge
    # -------------------------------------------------------------
    @patch("app.vectorstore.pinecone.PineconeManager.add_documents")
    @patch("app.vectorstore.pinecone.PineconeManager.delete_expired")
    def test_ttl_expiration_rejects_session_and_purges_storage(self, mock_del_exp, mock_add_docs):
        mock_add_docs.side_effect = lambda chunks: [c.metadata["chunk_id"] for c in chunks]
        sess = self._start_session()
        sid = sess["session_id"]

        up_resp = self.client.post(
            "/api/v1/upload",
            files=[("files", ("temp_note.md", io.BytesIO(b"Temporary note content."), "text/markdown"))],
            headers=sess["headers"],
        )
        self.assertEqual(up_resp.status_code, 200)
        self.assertTrue((Path(UPLOAD_FOLDER) / sid / "temp_note.md").exists())
        self.assertTrue((Path(BM25_FOLDER) / f"{sid}.json").exists())

        # Expire session in DB
        past_time = datetime.now(timezone.utc) - timedelta(minutes=5)
        with get_db_session() as db:
            row = db.get(RagSession, sid)
            row.expires_at = past_time

        # Expired credentials must be rejected
        self.assertEqual(self.client.get("/api/v1/documents", headers=sess["headers"]).status_code, 401)

        # Forced TTL cleanup must purge local dir, BM25 file, and Pinecone expired vectors
        cleaned_count = CleanupService().cleanup_expired_sessions(force=True)
        self.assertGreaterEqual(cleaned_count, 1)
        mock_del_exp.assert_called()
        self.assertFalse((Path(UPLOAD_FOLDER) / sid).exists())
        self.assertFalse((Path(BM25_FOLDER) / f"{sid}.json").exists())

        # DB audit record remains until admin deletes it, marked storage_cleaned=True
        with get_db_session() as db:
            row = db.get(RagSession, sid)
            self.assertIsNotNone(row)
            self.assertTrue(row.storage_cleaned)

    # -------------------------------------------------------------
    # 6. Extra Security Hardening (Traversal, Size Limit, Rate Limit)
    # -------------------------------------------------------------
    def test_path_traversal_and_upload_limits(self):
        with self.assertRaises(ValueError):
            safe_session_dir(Path(UPLOAD_FOLDER), "../../etc")
        with self.assertRaises(ValueError):
            safe_session_file(Path(UPLOAD_FOLDER), "valid-session-1234", ".hidden")

        sess = self._start_session()

        # Empty file rejected
        empty_resp = self.client.post(
            "/api/v1/upload",
            files=[("files", ("empty.txt", io.BytesIO(b""), "text/plain"))],
            headers=sess["headers"],
        )
        self.assertEqual(empty_resp.status_code, 400)

        # Oversized file rejected with 413
        with patch("app.services.ingest_service.MAX_FILE_SIZE_MB", 0):
            big_resp = self.client.post(
                "/api/v1/upload",
                files=[("files", ("big.txt", io.BytesIO(b"hello world"), "text/plain"))],
                headers=sess["headers"],
            )
            self.assertEqual(big_resp.status_code, 413)

    def test_sliding_window_rate_limiter_enforces_429(self):
        sess = self._start_session(ip="198.51.100.99")
        settings.RATE_LIMIT_REQUESTS_PER_MINUTE = 2
        rate_limiter.reset()
        try:
            self.assertEqual(self.client.get("/api/v1/documents", headers=sess["headers"]).status_code, 200)
            self.assertEqual(self.client.get("/api/v1/documents", headers=sess["headers"]).status_code, 200)
            self.assertEqual(self.client.get("/api/v1/documents", headers=sess["headers"]).status_code, 429)
        finally:
            settings.RATE_LIMIT_REQUESTS_PER_MINUTE = 200
            rate_limiter.reset()

    # -------------------------------------------------------------
    # 7. Admin Full Pinecone Wipe (CLI & Protected API)
    # -------------------------------------------------------------
    @patch("app.vectorstore.pinecone.PineconeManager.add_documents")
    def test_admin_pinecone_wipe_endpoint_fail_closed_and_authorized(self, mock_add_docs):
        mock_add_docs.side_effect = lambda chunks: [c.metadata["chunk_id"] for c in chunks]
        sess = self._start_session()
        sid = sess["session_id"]

        up_resp = self.client.post(
            "/api/v1/upload",
            files=[("files", ("admin_wipe_test.md", io.BytesIO(b"Vector content for admin wipe test."), "text/markdown"))],
            headers=sess["headers"],
        )
        self.assertEqual(up_resp.status_code, 200)

        # Disabled when ADMIN_API_KEY is unset (fail closed)
        settings.ADMIN_API_KEY = ""
        self.assertEqual(self.client.get("/api/v1/admin/pinecone/stats").status_code, 403)
        self.assertEqual(self.client.delete("/api/v1/admin/pinecone").status_code, 403)

        # Wrong key rejected
        settings.ADMIN_API_KEY = "admin-master-secret"
        try:
            self.assertEqual(
                self.client.delete("/api/v1/admin/pinecone", headers={"X-Admin-Key": "wrong"}).status_code,
                403,
            )

            mock_index = MagicMock()
            mock_index.describe_index_stats.return_value = {
                "total_vector_count": 12,
                "namespaces": {"": {"vector_count": 10}, "default": {"vector_count": 2}},
            }

            with patch.object(
                sys.modules["app.api.routes"].ingest_service.pipeline.vector_store,
                "index",
                mock_index,
            ):
                stats_resp = self.client.get(
                    "/api/v1/admin/pinecone/stats",
                    headers={"X-Admin-Key": "admin-master-secret"},
                )
                self.assertEqual(stats_resp.status_code, 200)
                self.assertEqual(stats_resp.json()["total_vector_count"], 12)

                wipe_resp = self.client.delete(
                    "/api/v1/admin/pinecone",
                    headers={"X-Admin-Key": "admin-master-secret"},
                )
                self.assertEqual(wipe_resp.status_code, 200)
                self.assertEqual(wipe_resp.json()["deleted_vector_count"], 12)

            mock_index.delete.assert_any_call(delete_all=True)
            mock_index.delete.assert_any_call(delete_all=True, namespace="default")
            self.assertFalse((Path(UPLOAD_FOLDER) / sid).exists())
            self.assertFalse((Path(BM25_FOLDER) / f"{sid}.json").exists())

            with get_db_session() as db:
                row = db.get(RagSession, sid)
                self.assertIsNotNone(row)
                self.assertTrue(row.storage_cleaned)
        finally:
            settings.ADMIN_API_KEY = ""

    def test_cli_pinecone_stats_and_wipe(self):
        with patch("app.vectorstore.pinecone.PineconeManager.get_index_stats", return_value={
            "index_name": "tyrion-2-0",
            "total_vector_count": 5,
            "namespaces": {"": 5},
        }), patch("app.vectorstore.pinecone.PineconeManager.wipe_all_vectors", return_value={
            "index_name": "tyrion-2-0",
            "deleted_vector_count": 5,
            "cleared_namespaces": ["(default)"],
        }) as mock_wipe:
            self.assertEqual(cmd_pinecone_stats(), 0)
            self.assertEqual(cmd_wipe_pinecone(yes=True, pinecone_only=True), 0)
            mock_wipe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
