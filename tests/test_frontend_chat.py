"""
Tests for Streamlit Frontend Chat Interface.
Verifies scrollable conversation container, fixed composer behavior,
chronological message ordering, and session state synchronization.
"""

import os
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "frontend" / "app.py")


class TestFrontendChatLayout(unittest.TestCase):
    def setUp(self):
        def mock_get(url, *args, **kwargs):
            m = MagicMock()
            if "health" in url:
                m.status_code = 200
            elif "documents" in url:
                m.status_code = 200
                m.json.return_value = {
                    "documents": ["industrial_turbine_manual.pdf"],
                    "document_details": [
                        {
                            "file_name": "industrial_turbine_manual.pdf",
                            "file_type": ".pdf",
                            "doc_type": "standard_specification",
                            "discipline": "mechanical",
                            "chunk_count": 14,
                        }
                    ],
                    "chunking": {
                        "strategy": "medium",
                        "chunk_size": 1000,
                        "chunk_overlap": 200,
                    },
                }
            return m

        def mock_post(url, *args, **kwargs):
            m = MagicMock()
            m.status_code = 200
            if "session/start" in url:
                m.json.return_value = {
                    "session_id": "test-session-1234",
                    "session_token": "test-token-secret",
                    "ttl_minutes": 120,
                }
                return m
            if "upload" in url:
                files_arg = kwargs.get("files") or []
                names = [f[1][0] for f in files_arg]
                m.json.return_value = {
                    "files": names,
                    "documents": len(names),
                    "chunks": 3 * len(names),
                    "disciplines": ["Mechanical Engineering"],
                }
                return m
            q = kwargs.get("json", {}).get("question", "Unknown")
            m.json.return_value = {
                "answer": f"Simulated technical answer for '{q}'.",
                "sources": [{"source": "industrial_turbine_manual.pdf", "page": 12}],
            }
            return m

        self.mock_get = mock_get
        self.mock_post = mock_post

    def test_initial_chat_state_empty(self):
        """Verify initial load has 1 chat composer and 0 messages."""
        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH, default_timeout=10).run()
            self.assertEqual(len(at.chat_input), 1, "Chat input composer must be present.")
            self.assertEqual(len(at.chat_message), 0, "No messages should be rendered on initial load.")

    def test_single_turn_ordering(self):
        """Verify first query generates user message followed immediately by assistant response."""
        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH).run()
            at.chat_input[0].set_value("What is the blade tip clearance?").run()

            self.assertEqual(len(at.chat_message), 2, "Should have 1 user message and 1 assistant message.")
            self.assertEqual(at.chat_message[0].avatar, "user")
            self.assertEqual(at.chat_message[0].markdown[0].value, "What is the blade tip clearance?")
            self.assertEqual(at.chat_message[1].avatar, "assistant")
            self.assertIn("Simulated technical answer", at.chat_message[1].markdown[0].value)

    def test_multi_turn_chronological_ordering(self):
        """Verify 5 consecutive queries remain strictly chronological without duplicating."""
        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH).run()
            queries = [
                "Query 1: Centrifugal pump flow rate",
                "Query 2: Bearing lubrication interval",
                "Query 3: Vibration threshold analysis",
                "Query 4: Emergency shutdown procedure",
                "Query 5: Seal degradation inspection",
            ]

            for idx, q in enumerate(queries, 1):
                at.chat_input[0].set_value(q).run()
                self.assertEqual(len(at.chat_message), idx * 2)

            # Check exact alternating order
            for i, q in enumerate(queries):
                user_msg = at.chat_message[i * 2]
                asst_msg = at.chat_message[i * 2 + 1]
                self.assertEqual(user_msg.avatar, "user")
                self.assertEqual(user_msg.markdown[0].value, q)
                self.assertEqual(asst_msg.avatar, "assistant")
                self.assertEqual(asst_msg.markdown[0].value, f"Simulated technical answer for '{q}'.")

            # Composer must still be present at bottom
            self.assertEqual(len(at.chat_input), 1)

    def test_scroll_elements_state_on_empty_and_active_chat(self):
        """Verify bottom anchor and scroll button are absent on empty chat and present with messages."""
        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH).run()

            # Empty chat: no scroll-to-bottom button
            btn_matches = [m for m in at.markdown if "scroll-to-bottom-btn" in m.value]
            self.assertEqual(len(btn_matches), 0, "Scroll-to-bottom button should not appear on empty chat.")

            # Send a query
            at.chat_input[0].set_value("Test query for scroll").run()

            # Active chat: scroll-to-bottom button and bottom anchor must be rendered
            anchor_matches = [m for m in at.markdown if "chat-bottom-anchor" in m.value]
            self.assertGreaterEqual(len(anchor_matches), 1, "Bottom anchor must be rendered when messages exist.")

            btn_matches_active = [m for m in at.markdown if "scroll-to-bottom-btn" in m.value]
            self.assertGreaterEqual(len(btn_matches_active), 1, "Scroll-to-bottom button must appear when messages exist.")


class TestFrontendSidebarLayout(unittest.TestCase):
    """Verifies that sidebar components render exactly once across all application states."""

    def setUp(self):
        def mock_get(url, *args, **kwargs):
            m = MagicMock()
            if "health" in url:
                m.status_code = 200
            elif "documents" in url:
                m.status_code = 200
                m.json.return_value = {
                    "documents": ["industrial_turbine_manual.pdf"],
                    "document_details": [
                        {
                            "file_name": "industrial_turbine_manual.pdf",
                            "file_type": ".pdf",
                            "doc_type": "standard_specification",
                            "discipline": "mechanical",
                            "chunk_count": 14,
                        }
                    ],
                    "chunking": {
                        "strategy": "medium",
                        "chunk_size": 1000,
                        "chunk_overlap": 200,
                    },
                }
            return m

        def mock_post(url, *args, **kwargs):
            m = MagicMock()
            m.status_code = 200
            if "session/start" in url:
                m.json.return_value = {
                    "session_id": "test-session-1234",
                    "session_token": "test-token-secret",
                    "ttl_minutes": 120,
                }
                return m
            if "upload" in url:
                files_arg = kwargs.get("files") or []
                names = [f[1][0] for f in files_arg]
                m.json.return_value = {
                    "files": names,
                    "documents": len(names),
                    "chunks": 3 * len(names),
                    "disciplines": ["Mechanical Engineering"],
                }
                return m
            q = kwargs.get("json", {}).get("question", "Unknown")
            m.json.return_value = {
                "answer": f"Simulated technical answer for '{q}'.",
                "sources": [{"source": "industrial_turbine_manual.pdf", "page": 12}],
            }
            return m

        self.mock_get = mock_get
        self.mock_post = mock_post

    def test_sidebar_single_rendering_initial_load(self):
        """Verify each sidebar section renders exactly once on initial load."""
        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH).run()

            # 1. File Uploader: exactly 1 instance with key 'sidebar_file_uploader'
            self.assertEqual(len(at.sidebar.file_uploader), 1, "Expected exactly 1 file uploader in sidebar.")
            self.assertEqual(at.sidebar.file_uploader[0].key, "sidebar_file_uploader")

            # 2. Project Branding: exactly 1 title and 1 developer badge
            branding_titles = [m for m in at.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]
            self.assertEqual(len(branding_titles), 1, "Branding title must render exactly once.")

            dev_cards = [m for m in at.sidebar.markdown if "developer-badge" in m.value]
            self.assertEqual(len(dev_cards), 1, "Developer card must render exactly once.")

            # 3. Section Headers: exactly 1 Upload header and 1 Knowledge Base header
            upload_headers = [m for m in at.sidebar.markdown if "#### 📂 Upload & Ingest" in m.value]
            self.assertEqual(len(upload_headers), 1, "Upload & Ingest header must render exactly once.")

            kb_headers = [m for m in at.sidebar.markdown if "#### 📄 Knowledge Base Documents" in m.value]
            self.assertEqual(len(kb_headers), 1, "Knowledge Base Documents header must render exactly once.")

            # 4. Single upload control in sidebar (no duplicate second upload button) + persistent metadata
            button_keys = [b.key for b in at.sidebar.button]
            self.assertNotIn("upload_index_btn", button_keys, "Sidebar should have only one upload control.")
            self.assertEqual(button_keys.count("wipe_all_docs_btn"), 1)
            self.assertEqual(button_keys.count("clear_chat_history_btn"), 1)
            self.assertEqual(button_keys.count("del_industrial_turbine_manual.pdf"), 1)

            sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
            self.assertIn("Chunking:", sidebar_md)
            self.assertIn("medium (1000 chars", sidebar_md)
            self.assertIn("14 chunks", sidebar_md)
            self.assertIn("mechanical", sidebar_md)

    def test_sidebar_no_duplication_after_multi_turn_reruns(self):
        """Verify sidebar elements do not duplicate across consecutive chat turns."""
        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH).run()

            for q in ["Query 1: Pump pressure", "Query 2: Bearing clearance", "Query 3: Oil filter"]:
                at.chat_input[0].set_value(q).run()

                # Verify sidebar remains singleton
                self.assertEqual(len(at.sidebar.file_uploader), 1)
                self.assertEqual(
                    len([m for m in at.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]), 1
                )
                self.assertEqual(
                    len([m for m in at.sidebar.markdown if "#### 📂 Upload & Ingest" in m.value]), 1
                )
                self.assertEqual(
                    len([m for m in at.sidebar.markdown if "#### 📄 Knowledge Base Documents" in m.value]), 1
                )
                button_keys = [b.key for b in at.sidebar.button]
                self.assertNotIn("upload_index_btn", button_keys)
                self.assertEqual(button_keys.count("clear_chat_history_btn"), 1)

    def test_sidebar_empty_knowledge_base_state(self):
        """Verify empty documents list renders empty state message without duplicating sections."""
        def mock_get_empty(url, *args, **kwargs):
            m = MagicMock()
            if "health" in url:
                m.status_code = 200
            elif "documents" in url:
                m.status_code = 200
                m.json.return_value = {"documents": []}
            return m

        with patch("requests.get", side_effect=mock_get_empty), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH).run()

            self.assertEqual(len(at.sidebar.file_uploader), 1)
            self.assertEqual(
                len([m for m in at.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]), 1
            )
            self.assertEqual(len(at.sidebar.info), 1)
            self.assertIn("No documents uploaded yet.", at.sidebar.info[0].value)

    def test_sidebar_offline_backend_state(self):
        """Verify offline bar shows Wake/Retry button while sidebar stays clean without duplicate button."""
        def mock_get_offline(url, *args, **kwargs):
            raise requests.exceptions.ConnectionError("Connection refused")

        with patch("requests.get", side_effect=mock_get_offline):
            at = AppTest.from_file(APP_PATH).run()

            self.assertEqual(len(at.sidebar.file_uploader), 1)
            self.assertEqual(
                len([m for m in at.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]), 1
            )
            self.assertEqual(
                len([m for m in at.sidebar.markdown if "#### 📂 Upload & Ingest" in m.value]), 1
            )
            self.assertTrue(any("Backend Offline" in w.value for w in at.sidebar.warning))
            # Wake button must be moved out of the sidebar and placed next to the main offline bar
            self.assertFalse(any(b.key == "wake_backend_btn" for b in at.sidebar.button))
            self.assertEqual(len([b for b in at.button if b.key == "wake_backend_btn"]), 1)
            self.assertTrue(any('<div class="offline-alert-bar">' in m.value for m in at.markdown))

    def test_sidebar_clear_chat_history_action(self):
        """Verify clicking Clear Chat History clears messages without duplicating sidebar elements."""
        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=self.mock_post):
            at = AppTest.from_file(APP_PATH).run()
            at.chat_input[0].set_value("Test query").run()
            self.assertEqual(len(at.chat_message), 2)

            # Click clear chat history
            clear_btn = [b for b in at.sidebar.button if b.key == "clear_chat_history_btn"][0]
            clear_btn.click().run()

            # Messages reset, sidebar remains unique
            self.assertEqual(len(at.chat_message), 0)
            self.assertEqual(len(at.sidebar.file_uploader), 1)
            self.assertEqual(len([m for m in at.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]), 1)
            self.assertEqual(len([b for b in at.sidebar.button if b.key == "clear_chat_history_btn"]), 1)

    def test_sidebar_document_delete_action(self):
        """Verify clicking delete document keeps sidebar singletons intact."""
        def mock_delete(url, *args, **kwargs):
            m = MagicMock()
            m.status_code = 200
            return m

        with patch("requests.get", side_effect=self.mock_get), \
             patch("requests.post", side_effect=self.mock_post), \
             patch("requests.delete", side_effect=mock_delete):
            at = AppTest.from_file(APP_PATH).run()
            del_btn = [b for b in at.sidebar.button if b.key == "del_industrial_turbine_manual.pdf"][0]
            del_btn.click().run()

            self.assertEqual(len(at.sidebar.file_uploader), 1)
            self.assertEqual(len([m for m in at.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]), 1)
            self.assertEqual(len([m for m in at.sidebar.markdown if "#### 📂 Upload & Ingest" in m.value]), 1)

    def test_chat_bar_paste_image_and_unsupported_file_detection(self):
        """Verify chat bar supports pasted/attached images (renamed uniquely) and rejects unsupported extensions."""
        uploaded_batches = []

        def spy_post(url, *args, **kwargs):
            if "upload" in url:
                uploaded_batches.append([f[1][0] for f in (kwargs.get("files") or [])])
            return self.mock_post(url, *args, **kwargs)

        with patch("requests.get", side_effect=self.mock_get), patch("requests.post", side_effect=spy_post):
            at = AppTest.from_file(APP_PATH).run()

            # 1. Drop an unsupported file (.exe) in the chat bar -> blocked without backend upload
            at.chat_input[0].upload("bad_payload.exe", b"MZbinary", "application/octet-stream").run()
            self.assertEqual(uploaded_batches, [])
            self.assertTrue(
                any("not supported" in m.markdown[0].value for m in at.chat_message),
                "Unsupported file drop should report format validation error.",
            )

            # 2. Paste clipboard screenshot ('image.png') with no prompt -> auto-renamed & indexed
            at.chat_input[0].upload("image.png", b"\x89PNG\r\n\x1a\nmockpng", "image/png").run()
            self.assertEqual(len(uploaded_batches), 1)
            self.assertTrue(uploaded_batches[0][0].startswith("pasted_image_"))
            self.assertTrue(uploaded_batches[0][0].endswith(".png"))
            sidebar_caps = " ".join(c.value for c in at.sidebar.caption)
            self.assertIn("Last Upload:", sidebar_caps)

            # 3. Attach supported doc + ask question in same submission
            at.chat_input[0].upload("pump_spec.md", b"# Pump Spec", "text/markdown").set_value("Summarize pump spec").run()
            self.assertEqual(len(uploaded_batches), 2)
            self.assertEqual(uploaded_batches[1], ["pump_spec.md"])
            self.assertTrue(
                any("Simulated technical answer for 'Summarize pump spec'" in m.markdown[0].value for m in at.chat_message)
            )

    def test_re_run_benchmark_button_does_not_duplicate_sidebar_uploader(self):
        """Verify executing or re-running the benchmark suite does not duplicate sidebar widgets.

        Regression test for: Execution Error: There are multiple elements with the same key: 'sidebar_file_uploader'.
        Caused by sys.path shadowing where 'from app.evaluation.runner import ExperimentRunner'
        previously self-imported frontend/app.py as 'app', re-executing sidebar rendering.
        """
        with patch("requests.get", side_effect=self.mock_get), \
             patch("requests.post", side_effect=self.mock_post), \
             patch("app.evaluation.runner.ExperimentRunner") as mock_runner:
            at = AppTest.from_file(APP_PATH).run()
            rerun_btns = [b for b in at.button if "Re-run Complete Evaluation" in b.label]
            self.assertEqual(len(rerun_btns), 1, "Rerun benchmark button should be visible in dashboard.")

            # Trigger benchmark execution rerun
            at2 = rerun_btns[0].click().run()

            # Verify no Streamlit duplicate key errors or exceptions were raised
            self.assertEqual(at2.error, [], f"Expected no errors, got: {[e.value for e in at2.error]}")
            self.assertEqual(len(at2.exception), 0, f"Expected no exceptions, got: {[e.value for e in at2.exception]}")

            # Verify sidebar uploader is rendered exactly once
            self.assertEqual(len(at2.sidebar.file_uploader), 1, "Sidebar file uploader must remain a singleton.")
            self.assertEqual(at2.sidebar.file_uploader[0].key, "sidebar_file_uploader")

            # Verify sidebar branding remains a singleton
            self.assertEqual(len([m for m in at2.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]), 1)

            # Verify the runner was called
            self.assertTrue(mock_runner.return_value.run_all.called)

    def test_execute_benchmark_suite_button_does_not_duplicate_sidebar_uploader(self):
        """Verify executing full benchmark suite from initial missing state does not duplicate sidebar."""
        with patch("requests.get", side_effect=self.mock_get), \
             patch("requests.post", side_effect=self.mock_post), \
             patch("app.evaluation.runner.ExperimentRunner") as mock_runner, \
             patch.object(Path, "exists", return_value=False):
            at = AppTest.from_file(APP_PATH).run()
            exec_btns = [b for b in at.button if "Execute Full Benchmark" in b.label]
            self.assertEqual(len(exec_btns), 1, "Execute benchmark button should be visible when results missing.")

            at2 = exec_btns[0].click().run()

            self.assertEqual(at2.error, [], f"Expected no errors, got: {[e.value for e in at2.error]}")
            self.assertEqual(len(at2.exception), 0)
            self.assertEqual(len(at2.sidebar.file_uploader), 1)
            self.assertEqual(at2.sidebar.file_uploader[0].key, "sidebar_file_uploader")
            self.assertEqual(len([m for m in at2.sidebar.markdown if "### 🏭 TYRION-2.0" in m.value]), 1)
            self.assertTrue(mock_runner.return_value.run_all.called)

    def test_frontend_app_cannot_be_imported_as_module(self):
        """Verify frontend/app.py raises ImportError when imported as a module, preventing self-execution."""
        import importlib
        with self.assertRaises(ImportError) as ctx:
            importlib.import_module("frontend.app")
        self.assertIn("frontend/app.py is a Streamlit application entrypoint", str(ctx.exception))


class TestFrontendCloudBackendConfig(unittest.TestCase):
    """Verifies configurable BACKEND_URL normalization and remote wake-up controls."""

    def test_backend_url_env_normalization(self):
        """Verify BACKEND_URL strips trailing slashes and /api/v1 cleanly."""
        captured_urls = []

        def mock_get(url, *args, **kwargs):
            captured_urls.append(url)
            m = MagicMock()
            m.status_code = 200
            if "documents" in url:
                m.json.return_value = {"documents": []}
            elif "vision/budget" in url:
                m.json.return_value = {}
            return m

        def mock_post(url, *args, **kwargs):
            m = MagicMock()
            m.status_code = 200
            m.json.return_value = {
                "session_id": "test-session-cfg",
                "session_token": "test-token-cfg",
                "ttl_minutes": 120,
            }
            return m

        with patch.dict(os.environ, {"BACKEND_URL": "https://tyrion-api.onrender.com/api/v1/"}), \
             patch("requests.get", side_effect=mock_get), \
             patch("requests.post", side_effect=mock_post):
            AppTest.from_file(APP_PATH).run()

        self.assertIn("https://tyrion-api.onrender.com/health", captured_urls)
        self.assertIn("https://tyrion-api.onrender.com/api/v1/documents", captured_urls)
        self.assertNotIn("https://tyrion-api.onrender.com/api/v1/api/v1/documents", captured_urls)

    def test_remote_offline_shows_wake_button_and_triggers_retry(self):
        """Verify remote offline state renders Wake / Retry Backend next to offline bar (not sidebar) and retries health."""
        calls = []

        def mock_get(url, *args, **kwargs):
            calls.append((url, kwargs.get("timeout")))
            m = MagicMock()
            # First health check fails (sleeping); wake button call succeeds
            if len(calls) == 1:
                raise ConnectionError("Backend sleeping")
            m.status_code = 200
            if "documents" in url:
                m.json.return_value = {"documents": []}
            elif "vision/budget" in url:
                m.json.return_value = {}
            return m

        def mock_post(url, *args, **kwargs):
            m = MagicMock()
            m.status_code = 200
            m.json.return_value = {
                "session_id": "test-session-wake",
                "session_token": "test-token-wake",
                "ttl_minutes": 120,
            }
            return m

        with patch.dict(os.environ, {"BACKEND_URL": "https://tyrion-api.onrender.com"}), \
             patch("requests.get", side_effect=mock_get), \
             patch("requests.post", side_effect=mock_post):
            at = AppTest.from_file(APP_PATH).run()
            self.assertFalse(
                any(b.key == "wake_backend_btn" for b in at.sidebar.button),
                "Wake / Retry Backend button must not remain in sidebar.",
            )
            wake_btns = [b for b in at.button if b.key == "wake_backend_btn"]
            self.assertEqual(len(wake_btns), 1, "Remote offline bar must expose Wake / Retry Backend button.")
            self.assertTrue(any("tyrion-api.onrender.com" in m.value and '<div class="offline-alert-bar">' in m.value for m in at.markdown))
            self.assertTrue(any("Backend Offline" in w.value for w in at.sidebar.warning))

            at2 = wake_btns[0].click().run()
            self.assertEqual(at2.error, [])
            self.assertTrue(any(timeout and timeout >= 60.0 for _, timeout in calls))
            self.assertFalse(any('<div class="offline-alert-bar">' in m.value for m in at2.markdown))

    def test_remote_offline_wake_failure_shows_retry_warning(self):
        """Verify clicking Wake / Retry Backend while still unreachable shows a clean warning."""
        def mock_get_always_down(url, *args, **kwargs):
            raise ConnectionError("Still waking")

        with patch.dict(os.environ, {"BACKEND_URL": "https://tyrion-api.onrender.com"}), \
             patch("requests.get", side_effect=mock_get_always_down):
            at = AppTest.from_file(APP_PATH).run()
            wake_btn = [b for b in at.button if b.key == "wake_backend_btn"][0]
            at2 = wake_btn.click().run()
            self.assertTrue(any("did not respond yet" in w.value for w in at2.warning))
            self.assertTrue(any('<div class="offline-alert-bar">' in m.value for m in at2.markdown))
            self.assertFalse(any(b.key == "wake_backend_btn" for b in at2.sidebar.button))

    def test_frontend_sends_session_and_backend_headers_and_escapes_xss(self):
        """Verify frontend sends X-Session-ID, X-Session-Token, X-Backend-Key and escapes malicious filenames."""
        captured_headers = []

        def mock_get(url, *args, **kwargs):
            captured_headers.append((url, kwargs.get("headers", {})))
            m = MagicMock()
            m.status_code = 200
            if "documents" in url:
                m.json.return_value = {"documents": ['<script>alert(1)</script>.pdf']}
            elif "vision/budget" in url:
                m.json.return_value = {}
            return m

        def mock_post(url, *args, **kwargs):
            captured_headers.append((url, kwargs.get("headers", {})))
            m = MagicMock()
            m.status_code = 200
            m.json.return_value = {
                "session_id": "sess-xss-1234",
                "session_token": "tok-xss-secret",
                "ttl_minutes": 120,
            }
            return m

        with patch.dict(os.environ, {"BACKEND_API_KEY": "secret-gateway-key"}), \
             patch("requests.get", side_effect=mock_get), \
             patch("requests.post", side_effect=mock_post):
            at = AppTest.from_file(APP_PATH).run()

        doc_reqs = [h for url, h in captured_headers if "documents" in url]
        self.assertTrue(doc_reqs)
        self.assertEqual(doc_reqs[0].get("X-Session-ID"), "sess-xss-1234")
        self.assertEqual(doc_reqs[0].get("X-Session-Token"), "tok-xss-secret")
        self.assertEqual(doc_reqs[0].get("X-Backend-Key"), "secret-gateway-key")

        sidebar_html = " ".join(m.value for m in at.sidebar.markdown)
        self.assertNotIn("<script>alert(1)</script>", sidebar_html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;.pdf", sidebar_html)

    def test_evaluation_dashboard_renders_v2_suite_pilot_and_report(self):
        """Verify Evaluation Tab dynamically renders V2 suite, full pilot citations/answers, and MD report without errors."""
        def mock_get(url, *args, **kwargs):
            m = MagicMock()
            m.status_code = 200
            if "documents" in url:
                m.json.return_value = {"documents": [], "document_details": [], "chunking": {"strategy": "medium", "chunk_size": 1000, "chunk_overlap": 200}}
            elif "vision/budget" in url:
                m.json.return_value = {"calls_today": 1, "daily_budget": 50, "remaining_budget": 49, "cached_hits": 2, "images_processed": 2, "local_ocr_calls": 0}
            return m

        def mock_post(url, *args, **kwargs):
            m = MagicMock()
            m.status_code = 200
            m.json.return_value = {"session_id": "eval-tab-sess", "session_token": "eval-tab-tok", "ttl_minutes": 120}
            return m

        with patch("requests.get", side_effect=mock_get), \
             patch("requests.post", side_effect=mock_post):
            at = AppTest.from_file(APP_PATH).run()

        self.assertEqual(at.error, [], f"Evaluation tab errors found: {[e.value for e in at.error]}")
        self.assertEqual(len(at.exception), 0, f"Evaluation tab exceptions: {[e.value for e in at.exception]}")

        # Verify dynamic V2 Feature Suite KPI and generated pilot fields appear
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Evaluation Scope", metric_labels)
        self.assertIn("Optimal Cutoff (τ*)", metric_labels)
        self.assertIn("V2 Feature Suite", metric_labels)

        all_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("Model Generated Answer", all_markdown)
        self.assertIn("Source Citations", all_markdown)
        self.assertIn("Unified Benchmark & V2 Evaluation Report", all_markdown)


if __name__ == "__main__":
    unittest.main()
