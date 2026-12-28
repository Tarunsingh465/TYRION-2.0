from datetime import datetime, timezone
import html
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

# Fix sys.path: Ensure project root takes precedence over the 'frontend' directory.
# Streamlit prepends the script's directory (frontend/) to sys.path[0]. Because this
# file is named app.py, any subsequent 'from app.evaluation.runner import ...'
# causes Python to self-import frontend/app.py as package 'app', re-executing this file
# and creating duplicate Streamlit widgets with identical keys ('sidebar_file_uploader').
ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = Path(__file__).resolve().parent

if str(FRONTEND_DIR) in sys.path:
    sys.path.remove(str(FRONTEND_DIR))
if str(ROOT_DIR) not in sys.path or sys.path[0] != str(ROOT_DIR):
    sys.path.insert(0, str(ROOT_DIR))

# Safeguard against accidental re-execution if imported as a module
if __name__ != "__main__":
    raise ImportError("frontend/app.py is a Streamlit application entrypoint and cannot be imported as a module.")

import requests
import streamlit as st
import streamlit.components.v1 as components

def _resolve_backend_base_url() -> str:
    """Resolve backend base URL from environment variables or Streamlit secrets."""
    raw_url = os.getenv("BACKEND_URL") or os.getenv("API_URL") or ""
    if not raw_url:
        try:
            if "BACKEND_URL" in st.secrets:
                raw_url = str(st.secrets["BACKEND_URL"])
            elif "API_URL" in st.secrets:
                raw_url = str(st.secrets["API_URL"])
        except Exception:
            pass

    if not raw_url:
        raw_url = "http://127.0.0.1:8000"

    normalized = raw_url.strip().rstrip("/")
    if normalized.endswith("/api/v1"):
        normalized = normalized[: -len("/api/v1")]
    return normalized or "http://127.0.0.1:8000"


BACKEND_BASE_URL = _resolve_backend_base_url()
IS_REMOTE_BACKEND = not BACKEND_BASE_URL.startswith(("http://127.0.0.1", "http://localhost"))
API_URL = f"{BACKEND_BASE_URL}/api/v1"
HEALTH_URL = f"{BACKEND_BASE_URL}/health"
RESULTS_JSON_PATH = Path("evaluation/results/EXPERIMENT_RESULTS.json")
RESULTS_CSV_PATH = Path("evaluation/results/EXPERIMENT_RESULTS.csv")
ERROR_MD_PATH = Path("ERROR_ANALYSIS.md")


def _resolve_backend_api_key() -> str:
    """Resolve optional shared backend secret key from env, Streamlit secrets, or local .env."""
    raw_key = os.getenv("BACKEND_API_KEY") or ""
    if not raw_key:
        try:
            if "BACKEND_API_KEY" in st.secrets:
                raw_key = str(st.secrets["BACKEND_API_KEY"])
        except Exception:
            pass
    if not raw_key:
        try:
            from dotenv import dotenv_values

            env_path = ROOT_DIR / ".env"
            if env_path.exists():
                raw_key = str(dotenv_values(env_path).get("BACKEND_API_KEY") or "")
        except Exception:
            pass
    return raw_key.strip()


BACKEND_API_KEY = _resolve_backend_api_key()


def _extract_visitor_telemetry() -> dict:
    """Extract visitor IP, User-Agent, and timezone from Streamlit browser context."""
    ip_addr = None
    user_agent = ""
    tz_str = ""
    try:
        headers = st.context.headers
        if headers:
            xff = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
            x_real = headers.get("x-real-ip") or headers.get("X-Real-Ip")
            if xff:
                ip_addr = str(xff).split(",", 1)[0].strip()
            elif x_real:
                ip_addr = str(x_real).strip()
            user_agent = str(headers.get("user-agent") or headers.get("User-Agent") or "")
        if not ip_addr:
            ip_addr = st.context.ip_address
        tz_str = str(st.context.timezone or "")
    except Exception:
        pass

    return {
        "ip_address": ip_addr or "127.0.0.1",
        "user_agent": user_agent[:512],
        "timezone": tz_str[:64],
    }


def _backend_headers(include_session: bool = True) -> dict[str, str]:
    headers: dict[str, str] = {}
    if BACKEND_API_KEY:
        headers["X-Backend-Key"] = BACKEND_API_KEY
    if include_session:
        sid = st.session_state.get("session_id")
        tok = st.session_state.get("session_token")
        if sid and tok:
            headers["X-Session-ID"] = str(sid)
            headers["X-Session-Token"] = str(tok)
    return headers


def ensure_backend_session(force_new: bool = False) -> bool:
    """Ensure this browser tab holds a valid isolated backend session."""
    if force_new:
        st.session_state.pop("session_id", None)
        st.session_state.pop("session_token", None)

    if st.session_state.get("session_id") and st.session_state.get("session_token"):
        return True

    try:
        resp = requests.post(
            f"{API_URL}/session/start",
            json=_extract_visitor_telemetry(),
            headers=_backend_headers(include_session=False),
            timeout=20 if IS_REMOTE_BACKEND else 8,
        )
        if resp.status_code == 200:
            payload = resp.json()
            if payload.get("session_id") and payload.get("session_token"):
                st.session_state.session_id = payload["session_id"]
                st.session_state.session_token = payload["session_token"]
                st.session_state.session_ttl_minutes = payload.get("ttl_minutes", 120)
                return True
    except Exception:
        pass
    return False


st.set_page_config(
    page_title="TYRION-2.0 | Industrial Intelligence Assistant",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- STYLES ---------------- #
css_file = Path(__file__).parent / "styles.css"
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def check_backend_status(timeout_seconds: float | None = None) -> bool:
    """Check if the backend FastAPI server is healthy."""
    timeout = timeout_seconds if timeout_seconds is not None else (8.0 if IS_REMOTE_BACKEND else 2.0)
    try:
        response = requests.get(HEALTH_URL, timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


SUPPORTED_TYPES = [
    "pdf", "docx", "pptx", "txt", "md",
    "csv", "xlsx", "png", "jpg", "jpeg",
    "tiff", "tif", "bmp", "webp",
]
SUPPORTED_EXTENSIONS = {f".{ext}" for ext in SUPPORTED_TYPES}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
CLIPBOARD_GENERIC_NAMES = {"image.png", "image.jpg", "image.jpeg", "image.webp"}


def _validate_and_prepare_files(raw_files) -> tuple[list[tuple[str, bytes, str]], list[str]]:
    """
    Validate uploaded/dropped/pasted files against SUPPORTED_EXTENSIONS.
    Assigns unique timestamped names to generic clipboard screenshots ('image.png').
    Returns (valid_payloads, error_messages).
    """
    valid_payloads: list[tuple[str, bytes, str]] = []
    errors: list[str] = []
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    for idx, uf in enumerate(raw_files or [], start=1):
        orig_name = str(getattr(uf, "name", "") or "uploaded_file")
        ext = Path(orig_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            ext_label = ext or "no extension"
            errors.append(f"`{orig_name}` ({ext_label} is not supported)")
            continue

        raw_bytes = uf.getvalue() if hasattr(uf, "getvalue") else uf.read()
        if not raw_bytes:
            errors.append(f"`{orig_name}` (empty file)")
            continue

        upload_name = orig_name
        if orig_name.lower() in CLIPBOARD_GENERIC_NAMES:
            upload_name = f"pasted_image_{ts_tag}_{idx}{ext}"

        mime = getattr(uf, "type", None) or "application/octet-stream"
        valid_payloads.append((upload_name, raw_bytes, mime))

    return valid_payloads, errors


def _extract_error_detail(response: requests.Response) -> str:
    """Extract clean 'detail' field from FastAPI error JSON without dumping HTML."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail"):
            return str(payload["detail"])
    except Exception:
        pass
    text = (response.text or "").strip()
    return text[:300] if text else f"HTTP {response.status_code}"


def _upload_files_to_backend(payload_files: list[tuple[str, bytes, str]]) -> tuple[dict | None, str | None]:
    """Upload validated files into the caller's isolated backend session."""
    multipart_files = [("files", item) for item in payload_files]
    try:
        ensure_backend_session()
        response = requests.post(
            f"{API_URL}/upload",
            files=multipart_files,
            headers=_backend_headers(),
            timeout=150,
        )
        if response.status_code == 401 and ensure_backend_session(force_new=True):
            response = requests.post(
                f"{API_URL}/upload",
                files=multipart_files,
                headers=_backend_headers(),
                timeout=150,
            )

        if response.status_code == 200:
            result = response.json()
            st.session_state.last_upload_summary = result
            return result, None
        return None, _extract_error_detail(response)
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to backend server."
    except requests.exceptions.ReadTimeout:
        return None, (
            "Upload timed out while indexing on the backend (large/scanned files or slow upstream embedding API). "
            "Please retry with a smaller file or wait a moment."
        )
    except Exception as e:
        return None, f"Backend Error: {e}"


def inject_auto_scroll():
    """Client-side auto-scroll injector and scroll-to-bottom event binder.

    1. Directly scrolls all scrollable containers for the chat history.
    2. Calls scrollIntoView() on the anchor at the bottom of the conversation.
    3. Attaches a MutationObserver so dynamically generated streams/spinners trigger instant scrolling.
    4. Attaches click handlers for the 'Scroll to bottom' button.
    """
    components.html(
        """
        <script>
        (function() {
            function scrollToBottom(smooth = true) {
                try {
                    const doc = window.parent.document;
                    if (!doc) return;

                    // Scroll ONLY the internal chat history containers (never the outer page)
                    const containers = doc.querySelectorAll(
                        '.st-key-chat_history_container, ' +
                        '[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-chat_history_container), ' +
                        'div.st-key-chat_history_container'
                    );
                    containers.forEach(el => {
                        el.scrollTo({
                            top: el.scrollHeight,
                            behavior: smooth ? 'smooth' : 'auto'
                        });
                    });
                } catch (e) {}
            }

            // Fire immediately and at stepped intervals to catch layout updates & font rendering
            scrollToBottom(false);
            setTimeout(() => scrollToBottom(true), 50);
            setTimeout(() => scrollToBottom(true), 150);
            setTimeout(() => scrollToBottom(true), 350);
            setTimeout(() => scrollToBottom(true), 700);

            try {
                const doc = window.parent.document;
                if (!doc) return;

                // Attach MutationObserver to auto-scroll whenever content changes (generation, spinner, etc.)
                const target = doc.querySelector('.st-key-chat_history_container') ||
                               doc.querySelector('[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-chat_history_container)');
                if (target && !target.__ragScrollObserverAttached) {
                    target.__ragScrollObserverAttached = true;
                    const observer = new MutationObserver(() => {
                        scrollToBottom(true);
                    });
                    observer.observe(target, { childList: true, subtree: true });
                }

                // Bind click event for the Scroll to Bottom button
                const btn = doc.getElementById('scroll-to-bottom-btn');
                if (btn && !btn.__ragClickBound) {
                    btn.__ragClickBound = true;
                    btn.addEventListener('click', function(e) {
                        e.preventDefault();
                        scrollToBottom(true);
                    });
                }
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def format_source_card(source: dict) -> str:
    src = html.escape(str(source.get("source") or "Document"))
    file_type = str(source.get("file_type") or "").lower()
    doc_type = str(source.get("doc_type") or "").lower()
    method = source.get("extraction_method")

    is_image = (
        file_type in ["jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif"]
        or doc_type == "image"
        or (method and "vision" in str(method))
    )
    icon = "🖼️" if is_image else "📄"

    details = []
    page = source.get("page")
    if page is not None:
        try:
            details.append(f"Page {int(page)}")
        except (ValueError, TypeError):
            details.append(f"Page {html.escape(str(page))}")

    slide = source.get("slide_number")
    if slide is not None:
        details.append(f"Slide {html.escape(str(slide))}")

    sheet = source.get("sheet_name")
    cell = source.get("cell_anchor")
    if sheet:
        sheet_info = f"Sheet: {html.escape(str(sheet))}"
        if cell:
            sheet_info += f" ({html.escape(str(cell))})"
        details.append(sheet_info)

    img_idx = source.get("image_index")
    if img_idx is not None and not slide and not sheet:
        details.append(f"Img #{html.escape(str(img_idx))}")

    if method == "gemini_vision":
        details.append("Vision")
    elif method == "local_ocr":
        details.append("OCR")

    detail_str = f" · {' · '.join(details)}" if details else ""
    return f'<div class="source-card">{icon} {src}{detail_str}</div>'


# Check live health (use longer timeout when user explicitly clicks Wake / Retry Backend)
if st.session_state.get("wake_backend_btn"):
    wake_spinner = (
        "Waking up cloud backend (~30–60s)..."
        if IS_REMOTE_BACKEND
        else "Retrying backend connection..."
    )
    with st.spinner(wake_spinner):
        is_online = check_backend_status(timeout_seconds=65.0 if IS_REMOTE_BACKEND else 5.0)
    if is_online:
        st.session_state.pop("_wake_retry_failed", None)
        st.toast("Backend is back online!", icon="✅")
    else:
        st.session_state["_wake_retry_failed"] = True
else:
    is_online = check_backend_status()
status_text = "ONLINE" if is_online else "OFFLINE"
status_class = "online" if is_online else "offline"
blinker_class = "blinker-online" if is_online else "blinker-offline"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "quick_prompt" not in st.session_state:
    st.session_state.quick_prompt = None

if "processed_sidebar_files" not in st.session_state:
    st.session_state.processed_sidebar_files = set()

if "last_upload_summary" not in st.session_state:
    st.session_state.last_upload_summary = None

if is_online:
    ensure_backend_session()


# ---------------- SIDEBAR ---------------- #
def render_sidebar(is_online: bool) -> None:
    """Authoritative, single-location renderer for the Streamlit sidebar.

    Renders each section exactly once in strict sequence:
    1. Project Branding (Title, description, developer card)
    2. Upload & Ingest (Single auto-indexing uploader + chunking/upload info)
    3. Knowledge Base Documents (Per-document metadata, delete buttons, wipe button)
    4. API Quota & Usage
    5. Clear Chat History & Private Session Controls
    """
    with st.sidebar:
        # 1. Project Branding
        st.markdown("### 🏭 TYRION-2.0")
        st.caption("Industrial Knowledge Intelligence & Decision Support System")
        st.markdown(
            """
            <div class="developer-badge">
                <span>👨‍💻</span>
                <span>Developed by <b>Tarun</b> · B.Tech · Data Science & AI</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # 2. Upload & Ingest (Single-step uploader — auto-indexes on drop/select)
        st.markdown("#### 📂 Upload & Ingest")

        uploaded_files = st.file_uploader(
            "Drop or Browse Files / Images (Auto-Indexes)",
            type=None,
            accept_multiple_files=True,
            help="Supports PDF, DOCX, PPTX, CSV, XLSX, TXT, MD, and images (PNG, JPG, TIFF, WEBP, BMP). Unsupported files are automatically detected.",
            key="sidebar_file_uploader",
        )

        st.caption("🔒 *Supports PDF, DOCX, PPTX, CSV, XLSX, TXT, MD & images · Also paste (`Ctrl+V`) or drop files directly in chat.*")

        if uploaded_files:
            pending_files = []
            for uf in uploaded_files:
                sig = (
                    getattr(uf, "file_id", None) or uf.name,
                    uf.name,
                    getattr(uf, "size", None),
                )
                if sig not in st.session_state.processed_sidebar_files:
                    pending_files.append((sig, uf))

            if pending_files:
                valid_payloads, invalid_errors = _validate_and_prepare_files([uf for _, uf in pending_files])
                if invalid_errors:
                    st.warning(
                        "⚠️ **Unsupported / invalid file(s):** "
                        + ", ".join(invalid_errors)
                        + f"\n\nSupported types: `{', '.join(SUPPORTED_TYPES)}`"
                    )
                    for sig, uf in pending_files:
                        if Path(uf.name).suffix.lower() not in SUPPORTED_EXTENSIONS or not uf.getvalue():
                            st.session_state.processed_sidebar_files.add(sig)

                if valid_payloads:
                    if not is_online:
                        st.error("Cannot upload: Backend is currently OFFLINE.")
                    else:
                        with st.spinner("Uploading, chunking & embedding into your private session..."):
                            result, err = _upload_files_to_backend(valid_payloads)
                            if result:
                                for sig, _ in pending_files:
                                    st.session_state.processed_sidebar_files.add(sig)
                                st.toast(f"Indexed {len(result.get('files', []))} file(s)", icon="✅")
                                st.rerun()
                            else:
                                st.error(err or "Upload failed.")

        last_summary = st.session_state.get("last_upload_summary")
        if last_summary:
            disciplines = last_summary.get("disciplines", [])
            disc_str = f" · {', '.join(disciplines)}" if disciplines else ""
            st.caption(
                f"✅ **Last Upload:** {len(last_summary.get('files', []))} file(s) · "
                f"**{last_summary.get('chunks', 0)}** chunks{disc_str}"
            )

        st.divider()

        # 3. Knowledge Base Documents
        st.markdown("#### 📄 Knowledge Base Documents")

        if is_online:
            try:
                ensure_backend_session()
                response = requests.get(
                    f"{API_URL}/documents",
                    headers=_backend_headers(),
                    timeout=25 if IS_REMOTE_BACKEND else 10,
                )
                if response.status_code == 401 and ensure_backend_session(force_new=True):
                    response = requests.get(
                        f"{API_URL}/documents",
                        headers=_backend_headers(),
                        timeout=25 if IS_REMOTE_BACKEND else 10,
                    )
                if response.status_code == 200:
                    data = response.json()
                    docs = data.get("documents", [])
                    doc_details = data.get("document_details") or [
                        {"file_name": d, "file_type": Path(str(d)).suffix.lower()} for d in docs
                    ]
                    chunking_cfg = data.get("chunking") or {}
                    if chunking_cfg:
                        strat = html.escape(str(chunking_cfg.get("strategy", "medium")))
                        c_size = int(chunking_cfg.get("chunk_size", 1000))
                        c_over = int(chunking_cfg.get("chunk_overlap", 200))
                        st.markdown(
                            f'<div class="chunking-pill">🧩 <b>Chunking:</b> {strat} ({c_size} chars · {c_over} overlap)</div>',
                            unsafe_allow_html=True,
                        )

                    if not doc_details:
                        st.info("No documents uploaded yet.")
                    else:
                        total_chunks = sum(int(d.get("chunk_count", 0)) for d in doc_details)
                        chunk_summary = f" · {total_chunks} total chunk(s)" if total_chunks else ""
                        st.caption(f"📚 {len(doc_details)} document(s) in your private session{chunk_summary}")

                        for item in doc_details:
                            doc_name = str(item.get("file_name") or "Document")
                            safe_doc_label = html.escape(doc_name)
                            ext = str(item.get("file_type") or Path(doc_name).suffix).lower()
                            icon = "🖼️" if ext in IMAGE_EXTENSIONS else "📄"

                            meta_parts = []
                            chunks = item.get("chunk_count")
                            if chunks:
                                meta_parts.append(f"{int(chunks)} chunk{'s' if int(chunks) != 1 else ''}")
                            if ext:
                                meta_parts.append(html.escape(ext))
                            doc_type = item.get("doc_type")
                            if doc_type:
                                meta_parts.append(html.escape(str(doc_type)))
                            discipline = item.get("discipline")
                            if discipline:
                                meta_parts.append(html.escape(str(discipline)))
                            meta_line = " · ".join(meta_parts)

                            col_doc, col_del = st.columns([4, 1])
                            with col_doc:
                                meta_html = f'<div class="document-meta">{meta_line}</div>' if meta_line else ""
                                st.markdown(
                                    f'<div class="document-name" title="{safe_doc_label}">{icon} {safe_doc_label}</div>{meta_html}',
                                    unsafe_allow_html=True,
                                )
                            with col_del:
                                if st.button("🗑", key=f"del_{doc_name}", help=f"Delete {doc_name}"):
                                    try:
                                        del_resp = requests.delete(
                                            f"{API_URL}/documents/{quote(doc_name, safe='')}",
                                            headers=_backend_headers(),
                                            timeout=10,
                                        )
                                        if del_resp.status_code == 200:
                                            st.toast(f"Removed {doc_name}", icon="✅")
                                            st.rerun()
                                        else:
                                            st.error(f"Failed to delete {doc_name}: {del_resp.text}")
                                    except Exception as e:
                                        st.error(f"Failed to delete: {e}")
                        if doc_details:
                            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
                            if st.button("🗑 Wipe All Documents", key="wipe_all_docs_btn", use_container_width=True, help="Removes all uploaded documents in your private session"):
                                try:
                                    del_all_resp = requests.delete(
                                        f"{API_URL}/documents",
                                        headers=_backend_headers(),
                                        timeout=10,
                                    )
                                    if del_all_resp.status_code == 200:
                                        st.session_state.last_upload_summary = None
                                        st.toast("Knowledge base cleared!", icon="✅")
                                        st.rerun()
                                    else:
                                        st.error(f"Failed to clear knowledge base: {del_all_resp.text}")
                                except Exception as e:
                                    st.error(f"Failed to clear knowledge base: {e}")
                else:
                    st.warning("Could not fetch document list.")
            except requests.exceptions.Timeout:
                st.warning("⏳ Timed out loading documents (backend busy — please retry in a moment).")
            except Exception:
                st.warning("⚠️ Unable to load documents right now.")
        else:
            st.warning("⚠️ Backend Offline")

        st.divider()

        # 4. API Budget & Quota Protection Monitor
        st.markdown("#### ⚡ API Quota & Usage")
        if is_online:
            try:
                b_resp = requests.get(
                    f"{API_URL}/vision/budget",
                    headers=_backend_headers(include_session=False),
                    timeout=8,
                )
                if b_resp.status_code == 200:
                    b_data = b_resp.json()
                    c_today = b_data.get("calls_today", 0)
                    b_limit = b_data.get("daily_budget", 50)
                    c_rem = b_data.get("remaining_budget", 50)
                    c_hits = b_data.get("cached_hits", 0)
                    c_local = b_data.get("local_ocr_calls", 0)
                    c_cloud = b_data.get("cloud_vision_calls", 0)
                    c_rate = b_data.get("rate_limit_errors", 0)

                    col_q1, col_q2 = st.columns(2)
                    with col_q1:
                        st.metric("Calls Today", f"{c_today}/{b_limit}")
                    with col_q2:
                        st.metric("Cache Hits", f"{c_hits}")

                    st.caption(
                        f"☁️ **Cloud Vision:** {c_cloud} · 🖥️ **Local OCR:** {c_local}  \n"
                        f"⚡ **Remaining:** {c_rem} calls · ⚠️ **Rate Limits:** {c_rate}"
                    )
                    st.caption("<span style='font-size: 11px; opacity: 0.7;'>*Configured app budget, not Google backend quota.*</span>", unsafe_allow_html=True)
            except Exception:
                st.caption("Quota telemetry unavailable.")

        st.divider()

        # 5. Clear Chat History & Private Session Controls
        if st.button("🧹 Clear Chat History", key="clear_chat_history_btn", use_container_width=True):
            st.session_state.messages = []
            st.session_state.quick_prompt = None
            st.rerun()

        ttl_mins = st.session_state.get("session_ttl_minutes", 120)
        st.caption(f"🔒 Isolated private session · auto-expires after {ttl_mins}m inactivity")
        if st.button("🔄 Reset Private Session", key="reset_session_btn", use_container_width=True, help="Clears your uploaded files and starts a brand-new private session"):
            if is_online and st.session_state.get("session_id"):
                try:
                    requests.delete(
                        f"{API_URL}/documents",
                        headers=_backend_headers(),
                        timeout=8,
                    )
                except Exception:
                    pass
            st.session_state.messages = []
            st.session_state.quick_prompt = None
            st.session_state.last_upload_summary = None
            if is_online:
                ensure_backend_session(force_new=True)
            else:
                st.session_state.pop("session_id", None)
                st.session_state.pop("session_token", None)
            st.rerun()


# Render authoritative sidebar once
render_sidebar(is_online)


# ---------------- MAIN CONTENT ---------------- #

col_header, col_badge = st.columns([3.8, 1.4])
with col_header:
    st.markdown("## 🤖 TYRION-2.0 Industrial Intelligence")
    st.caption("Grounded Document Q&A · Industrial Root Cause Analysis · Retrieval Evaluation & Benchmarking")
with col_badge:
    st.markdown(
        f"""
        <div class="inline-status-badge {status_class}">
            <span class="{blinker_class}"></span>
            <span>{status_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

tab_chat, tab_eval = st.tabs(["💬 Industrial Intelligence Chat", "📊 Evaluation & Benchmark Dashboard"])

# =========================================================
# TAB 1: INDUSTRIAL INTELLIGENCE CHAT
# =========================================================
with tab_chat:
    if not is_online:
        backend_display = html.escape(
            BACKEND_BASE_URL.removeprefix("https://").removeprefix("http://")
        )
        if IS_REMOTE_BACKEND:
            offline_bar_html = (
                f'<div class="offline-alert-bar">'
                f'<span class="offline-alert-icon">⚠️</span>'
                f'<span><b>Backend Offline:</b> Cloud FastAPI server on <code>{backend_display}</code> '
                f'is unreachable or sleeping (~30–60s cold start).</span>'
                f'</div>'
            )
        else:
            offline_bar_html = (
                f'<div class="offline-alert-bar">'
                f'<span class="offline-alert-icon">⚠️</span>'
                f'<span><b>Backend Offline:</b> The FastAPI server is currently unreachable on '
                f'<code>{backend_display}</code>. Verify it is running (<code>python run.py</code>).</span>'
                f'</div>'
            )

        col_offline_msg, col_offline_btn = st.columns(
            [3.9, 1.3],
            gap="small",
            vertical_alignment="center",
        )
        with col_offline_msg:
            st.markdown(offline_bar_html, unsafe_allow_html=True)
        with col_offline_btn:
            st.button(
                "🔄 Wake / Retry Backend",
                key="wake_backend_btn",
                use_container_width=True,
                help="Check backend health and wake a sleeping cloud server",
            )
        if st.session_state.pop("_wake_retry_failed", False):
            st.warning("Backend did not respond yet. Please try again in a few seconds.")

    # 1. Independent Scrollable Conversation Container
    chat_container = st.container(height=480, border=False, key="chat_history_container")

    with chat_container:
        # Hero Section when chat is empty
        if not st.session_state.messages:
            st.markdown(
                """
                <div class="hero-box">
                    <h3 style="margin-top:0;">👋 Welcome to TYRION-2.0</h3>
                    <p style="color:#94a3b8; font-size: 0.95rem;">
                        Ask questions about your uploaded documents, paste screenshots (<code>Ctrl+V</code>),
                        drag &amp; drop files into the chat bar, or test engineering troubleshooting queries.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("##### 💡 Try asking:")
            sug_col1, sug_col2 = st.columns(2)
            with sug_col1:
                if st.button("📄 Summarize the uploaded documents", use_container_width=True):
                    st.session_state.quick_prompt = "Summarize the uploaded documents"
                    st.rerun()
                if st.button("⚙️ Why is my PC heating 98 degree celcius?", use_container_width=True):
                    st.session_state.quick_prompt = "Why is my PC heating 98 degree celcius"
                    st.rerun()
            with sug_col2:
                if st.button("👨‍💻 Who developed you and what is your purpose?", use_container_width=True):
                    st.session_state.quick_prompt = "Who developed you and what is your purpose?"
                    st.rerun()
                if st.button("🔧 Explain turbocharger failure root causes & safety", use_container_width=True):
                    st.session_state.quick_prompt = "Explain turbocharger failure root causes & safety"
                    st.rerun()

        # Render complete conversation history in chronological order
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    st.markdown('<div class="source-pill-container">', unsafe_allow_html=True)
                    for source in msg["sources"]:
                        st.markdown(
                            format_source_card(source),
                            unsafe_allow_html=True,
                        )
                    st.markdown('</div>', unsafe_allow_html=True)

        # Render bottom anchor for reliable auto-scrolling
        if st.session_state.messages:
            st.markdown('<div id="chat-bottom-anchor"></div>', unsafe_allow_html=True)

    # 2. Floating "Scroll to bottom" button (zero-height overlay so composer never shifts)
    if st.session_state.messages:
        st.markdown(
            """
            <div class="scroll-bottom-container">
                <button id="scroll-to-bottom-btn" class="scroll-bottom-btn" title="Scroll to bottom of response">
                    <span class="scroll-bottom-icon">⬇</span>
                    <span>Scroll to bottom</span>
                </button>
            </div>
            """,
            unsafe_allow_html=True,
        )
        inject_auto_scroll()

    # 3. Fixed-Bottom Chat Composer (+ icon, drag-and-drop any file, Ctrl+V image paste)
    chat_submission = st.chat_input(
        "Ask a question, paste an image (Ctrl+V), or drop/attach files...",
        key="chat_composer",
        accept_file="multiple",
        file_type=None,
    )

    if isinstance(chat_submission, str):
        input_text = chat_submission.strip()
        attached_files = []
    elif chat_submission is not None:
        input_text = str(getattr(chat_submission, "text", None) or "").strip()
        attached_files = list(getattr(chat_submission, "files", None) or [])
    else:
        input_text = ""
        attached_files = []

    prompt = input_text or st.session_state.quick_prompt

    if attached_files or prompt:
        st.session_state.quick_prompt = None
        uploaded_names: list[str] = []
        upload_blocked_error = False

        if attached_files:
            valid_payloads, invalid_errors = _validate_and_prepare_files(attached_files)

            if invalid_errors:
                err_text = (
                    "⚠️ **Unsupported / invalid file(s):** "
                    + ", ".join(invalid_errors)
                    + f"\n\nSupported formats: `{', '.join(SUPPORTED_TYPES)}`"
                )
                st.session_state.messages.append({"role": "assistant", "content": err_text})
                if not valid_payloads and not prompt:
                    st.rerun()

            if valid_payloads:
                if not is_online:
                    offline_msg = (
                        "⚠️ Cannot upload attached file(s): The backend is offline."
                    )
                    st.session_state.messages.append({"role": "assistant", "content": offline_msg})
                    upload_blocked_error = True
                else:
                    with chat_container:
                        with st.spinner("Uploading & indexing attached file(s) into your private session..."):
                            upload_res, upload_err = _upload_files_to_backend(valid_payloads)

                    if upload_res:
                        uploaded_names = list(upload_res.get("files", []))
                        chunks_created = upload_res.get("chunks", 0)
                        discs = ", ".join(upload_res.get("disciplines", [])) or "General"
                        if not prompt:
                            st.session_state.messages.append(
                                {
                                    "role": "user",
                                    "content": f"📎 Attached & indexed: `{', '.join(uploaded_names)}`",
                                }
                            )
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": (
                                        f"✅ Indexed **{len(uploaded_names)} file(s)** "
                                        f"(`{', '.join(uploaded_names)}`) into **{chunks_created} chunk(s)** "
                                        f"(Discipline: **{discs}**). Ask me anything about them!"
                                    ),
                                }
                            )
                            st.rerun()
                    else:
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": f"⚠️ Failed to upload attached file(s): {upload_err}",
                            }
                        )
                        upload_blocked_error = True

        if prompt and not upload_blocked_error:
            display_prompt = (
                f"📎 *Indexed `{', '.join(uploaded_names)}`*\n\n{prompt}"
                if uploaded_names
                else prompt
            )
            st.session_state.messages.append({"role": "user", "content": display_prompt})
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(display_prompt)

                inject_auto_scroll()

                with st.chat_message("assistant"):
                    if not is_online:
                        offline_msg = (
                            "⚠️ Cannot generate response: The remote FastAPI backend is offline or waking up from free-tier sleep. Click **Wake / Retry Backend** next to the offline bar above (~30–60s) and try again."
                            if IS_REMOTE_BACKEND
                            else "⚠️ Cannot generate response: The FastAPI backend is currently OFFLINE. Start the server (`python run.py`) and click **Wake / Retry Backend** above."
                        )
                        st.error(offline_msg)
                        st.session_state.messages.append({"role": "assistant", "content": offline_msg})
                    else:
                        with st.spinner("Analyzing and retrieving relevant knowledge..."):
                            try:
                                ensure_backend_session()
                                chat_payload = {
                                    "question": prompt,
                                    "history": st.session_state.messages[:-1][-6:],
                                }
                                response = requests.post(
                                    f"{API_URL}/chat",
                                    json=chat_payload,
                                    headers=_backend_headers(),
                                    timeout=120,
                                )
                                if response.status_code == 401 and ensure_backend_session(force_new=True):
                                    response = requests.post(
                                        f"{API_URL}/chat",
                                        json=chat_payload,
                                        headers=_backend_headers(),
                                        timeout=120,
                                    )

                                if response.status_code == 200:
                                    data = response.json()
                                    answer = data.get("answer", "No response received.")
                                    sources = data.get("sources", [])

                                    st.markdown(answer)

                                    if sources:
                                        st.markdown('<div class="source-pill-container">', unsafe_allow_html=True)
                                        for source in sources:
                                            st.markdown(
                                                format_source_card(source),
                                                unsafe_allow_html=True,
                                            )
                                        st.markdown('</div>', unsafe_allow_html=True)

                                    st.session_state.messages.append(
                                        {
                                            "role": "assistant",
                                            "content": answer,
                                            "sources": sources,
                                        }
                                    )
                                else:
                                    err_msg = f"Error {response.status_code}: {_extract_error_detail(response)}"
                                    st.error(err_msg)
                                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
                            except requests.exceptions.ConnectionError:
                                err_msg = (
                                    "⚠️ Cannot connect to the cloud backend right now. Please click **Wake / Retry Backend** above and try again."
                                    if IS_REMOTE_BACKEND
                                    else "⚠️ Cannot connect to backend server. Is FastAPI running on port 8000?"
                                )
                                st.error(err_msg)
                                st.session_state.messages.append({"role": "assistant", "content": err_msg})
                            except requests.exceptions.ReadTimeout:
                                err_msg = "⏳ Request timed out while generating the response. Please retry in a moment."
                                st.error(err_msg)
                                st.session_state.messages.append({"role": "assistant", "content": err_msg})
                            except Exception as e:
                                err_msg = f"Backend Error: {e}"
                                st.error(err_msg)
                                st.session_state.messages.append({"role": "assistant", "content": err_msg})
        st.rerun()


# =========================================================
# TAB 2: EVALUATION & BENCHMARK DASHBOARD (UNIFIED V2)
# =========================================================
with tab_eval:
    import pandas as pd

    st.markdown("### 📊 Unified RAG & V2 Feature Evaluation Dashboard")
    st.caption("Calibrated Industrial IR Benchmarks · Multi-Split Generalization · End-to-End V2 Feature Suite · Latency Decomposition")

    json_file = RESULTS_JSON_PATH
    report_md_path = Path("RAG_EVALUATION_REPORT.md")
    v2_csv_path = Path("evaluation/results/V2_FEATURE_EVALUATION.csv")

    if not json_file.exists():
        st.warning("⚠️ No executed benchmark results found on disk (`evaluation/results/EXPERIMENT_RESULTS.json`).")
        st.markdown(
            """
            Click below to execute the unified evaluation runner across the **50-question industrial dataset**
            and **V2 End-to-End Feature Suite** (`Vision/PDFium`, `Query Understanding`, `Tone Intelligence`,
            `Guardrails/Session Isolation`, and `UI Contracts`).
            """
        )
        if IS_REMOTE_BACKEND:
            st.caption("ℹ️ Note: Re-running the full benchmark executes locally in the frontend runtime and requires corpus & API configs.")
        if st.button("🚀 Execute Full Benchmark Suite Now", type="primary", key="eval_exec_initial_btn"):
            with st.spinner("Running calibrated IR + V2 feature evaluation suite..."):
                try:
                    from app.evaluation.runner import ExperimentRunner
                    runner = ExperimentRunner()
                    runner.run_all()
                    st.success("✅ Benchmark execution completed!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to execute runner: {e}")
    else:
        try:
            raw_json_text = json_file.read_text(encoding="utf-8")
            data = json.loads(raw_json_text)
            meta = data.get("metadata", {})
            dev_methods = data.get("development_split_benchmarks", data.get("retrieval_methods", []))
            test_methods = data.get("held_out_test_split_benchmarks", [])
            calib_curve = data.get("calibration_curve", [])
            chunk_comp = data.get("chunk_size_comparison", {})
            pilot_cases = data.get("answer_quality_pilot", [])
            v2_suite = data.get("v2_feature_suite", {})

            calib_tau = float(meta.get("calibrated_threshold", 0.65))
            opt_calib_row = next(
                (c for c in calib_curve if abs(float(c.get("threshold", -1.0)) - calib_tau) < 1e-6),
                {},
            )
            opt_f1 = opt_calib_row.get("balanced_f1")

            bm25_res = next((m for m in dev_methods if "BM25" in m.get("method_name", "")), {})
            dense_res = next((m for m in dev_methods if "Dense" in m.get("method_name", "")), {})
            hybrid_dev_res = next((m for m in dev_methods if "Hybrid" in m.get("method_name", "")), {})
            hybrid_test_res = next((m for m in test_methods if "Hybrid" in m.get("method_name", "")), {})

            v2_total = int(v2_suite.get("total_checks", 0))
            v2_passed = int(v2_suite.get("passed_checks", 0))
            v2_rate = float(v2_suite.get("overall_pass_rate", 0.0)) * 100.0

            # Top KPI Cards (5 metrics when V2 suite present, all dynamically populated)
            kpi_c1, kpi_c2, kpi_c3, kpi_c4, kpi_c5 = st.columns(5)
            with kpi_c1:
                ir_q = int(meta.get("total_questions", 50))
                st.metric(
                    label="Evaluation Scope",
                    value=f"{ir_q} IR + {v2_total} V2",
                    help=f"{meta.get('dev_questions_count', 35)} Dev + {meta.get('test_questions_count', 15)} Held-out IR queries + {v2_total} V2 feature checks",
                )
            with kpi_c2:
                st.metric(
                    label="Optimal Cutoff (τ*)",
                    value=f"τ* = {calib_tau:.2f}",
                    delta=f"F1 = {opt_f1:.4f}" if opt_f1 is not None else None,
                    help="Empirical cosine threshold calibrated exclusively on Dev split",
                )
            with kpi_c3:
                bm25_lat = bm25_res.get("mean_latency_ms")
                st.metric(
                    label="Okapi BM25 Latency",
                    value=f"{bm25_lat:.2f} ms" if bm25_lat is not None else "N/A",
                    delta="Local CPU",
                    delta_color="normal",
                    help="In-memory sparse lookup on local CPU",
                )
            with kpi_c4:
                dense_lat = dense_res.get("mean_latency_ms")
                st.metric(
                    label="Dense Vector Latency",
                    value=f"{dense_lat:.1f} ms" if dense_lat is not None else "N/A",
                    delta="Cloud API",
                    delta_color="inverse",
                    help="Cloud Gemini embedding generation + Pinecone Serverless query",
                )
            with kpi_c5:
                st.metric(
                    label="V2 Feature Suite",
                    value=f"{v2_passed}/{v2_total}" if v2_total else "Not Run",
                    delta=f"{v2_rate:.1f}% Pass · {v2_suite.get('total_api_tokens_used', 0)} tok" if v2_total else None,
                    delta_color="normal",
                    help="End-to-end checks for Vision/PDFium, Query Understanding, Tone Fallback, Guardrails & UI contracts",
                )

            # API Quota & Usage Telemetry Section
            st.markdown("---")
            st.markdown("#### ⚡ API Usage & Quota Protection Telemetry")
            if is_online:
                try:
                    b_resp = requests.get(
                        f"{API_URL}/vision/budget",
                        headers=_backend_headers(include_session=False),
                        timeout=4,
                    )
                    if b_resp.status_code == 200:
                        b = b_resp.json()
                        q_c1, q_c2, q_c3, q_c4, q_c5 = st.columns(5)
                        with q_c1:
                            st.metric("Calls Today", f"{b.get('calls_today', 0)} / {b.get('daily_budget', 50)}")
                        with q_c2:
                            st.metric("Remaining Budget", f"{b.get('remaining_budget', 50)}")
                        with q_c3:
                            st.metric("Cache Hits", f"{b.get('cached_hits', 0)}", delta="0 tokens", delta_color="normal")
                        with q_c4:
                            st.metric("Images Processed", f"{b.get('images_processed', 0)}")
                        with q_c5:
                            st.metric("Local OCR Calls", f"{b.get('local_ocr_calls', 0)}", delta="Zero cost", delta_color="normal")

                        st.caption(
                            f"☁️ **Cloud Vision Calls:** {b.get('cloud_vision_calls', 0)} · "
                            f"⚠️ **Rate Limits:** {b.get('rate_limit_errors', 0)} · "
                            f"📦 **Per-Upload Limit:** {b.get('max_calls_per_upload', 5)} · "
                            f"🖥️ **Local-First Mode:** {'Enabled' if b.get('local_first') else 'Disabled'}"
                        )
                    else:
                        st.caption("ℹ️ Vision quota telemetry unavailable from backend right now.")
                except Exception:
                    st.caption("ℹ️ Vision quota telemetry unreachable.")
            else:
                st.caption("ℹ️ Backend is currently offline; live API budget telemetry will appear when connected.")

            with st.expander("ℹ️ Environment & Experiment Metadata", expanded=False):
                st.markdown(
                    f"""
                    - **Experiment ID**: `{meta.get('experiment_id', 'EXP-V2')}` (`phase={meta.get('phase', '4.0-v2')}`)
                    - **Git Commit**: `{meta.get('git_commit', 'unknown')}`
                    - **Host**: `{meta.get('host', 'unknown')}`
                    - **Embedding Model**: `{meta.get('embedding_model', 'models/gemini-embedding-001')}` (`K={meta.get('k', 5)}`)
                    - **Calibrated Dense Cutoff (τ*)**: `{calib_tau:.2f}` · **BM25 Cutoff**: `{meta.get('bm25_threshold', 5.0)}` · **RRF k**: `{meta.get('rrf_k', 60)}`
                    - **Timestamp (UTC)**: `{meta.get('timestamp_utc', '')}`
                    """
                )

            st.divider()

            # Sub-tabs covering V2 Features + Quantitative IR + Pilot + Full MD Report
            sub_v2, sub_dev, sub_test, sub_calib, sub_lat, sub_chunk, sub_pilot, sub_report = st.tabs([
                f"🚀 V2 Feature Suite ({v2_passed}/{v2_total})" if v2_total else "🚀 V2 Feature Suite",
                f"🔬 Dev Split (N={meta.get('dev_questions_count', 35)})",
                f"🛡️ Held-Out Test (N={meta.get('test_questions_count', 15)})",
                "🎯 Threshold Calibration (τ)",
                "⏱️ Latency Breakdown",
                "📐 Chunk Sensitivity",
                f"📝 Answer Pilot (N={len(pilot_cases)})",
                "📄 Report & Error Analysis",
            ])

            # ---------------- SUBTAB 1: V2 FEATURE SUITE ---------------- #
            with sub_v2:
                st.markdown("#### 🚀 End-to-End V2 Production Feature Evaluation")
                st.caption("Programmatic verification of Multimodal PDF/Vision, Query Understanding, Cross-Page Synthesis, Tone Intelligence, Guardrails & UI Contracts.")

                pillar_summary = v2_suite.get("pillar_summary", [])
                v2_checks = v2_suite.get("checks", [])

                if pillar_summary:
                    pillar_df = pd.DataFrame([
                        {
                            "Capability Pillar": p.get("pillar", ""),
                            "Checks": int(p.get("total", 0)),
                            "Passed": int(p.get("passed", 0)),
                            "Failed": int(p.get("failed", 0)),
                            "Pass Rate (%)": round(float(p.get("pass_rate", 0.0)) * 100.0, 1),
                            "Mean Latency (ms)": round(float(p.get("mean_latency_ms", 0.0)), 2),
                            "API Tokens": int(p.get("tokens_used", 0)),
                        }
                        for p in pillar_summary
                    ])
                    st.dataframe(pillar_df, use_container_width=True, hide_index=True)

                    if v2_checks:
                        st.markdown("##### Detailed Feature Verification Matrix")
                        checks_df = pd.DataFrame([
                            {
                                "Check ID": c.get("check_id", ""),
                                "Pillar": c.get("pillar", ""),
                                "Feature": c.get("feature_name", ""),
                                "Status": "✅ PASS" if c.get("passed") else "❌ FAIL",
                                "Latency (ms)": round(float(c.get("latency_ms", 0.0)), 2),
                                "Tokens": int(c.get("tokens_used", 0)),
                                "Outcome": c.get("details", ""),
                            }
                            for c in v2_checks
                        ])
                        st.dataframe(checks_df, use_container_width=True, hide_index=True)

                    if v2_csv_path.exists():
                        st.download_button(
                            "⬇️ Download V2_FEATURE_EVALUATION.csv",
                            data=v2_csv_path.read_text(encoding="utf-8"),
                            file_name="V2_FEATURE_EVALUATION.csv",
                            mime="text/csv",
                            key="eval_dl_v2_csv",
                        )
                else:
                    st.info("No V2 feature evaluation data recorded yet. Click Re-run below locally to populate.")

            # ---------------- SUBTAB 2: DEV SPLIT ---------------- #
            with sub_dev:
                dev_n = dev_methods[0].get("total_questions", meta.get("dev_questions_count", 35)) if dev_methods else meta.get("dev_questions_count", 35)
                st.markdown(f"#### 🔬 Development Split Retrieval Benchmarks ($N={dev_n}$)")
                st.caption("Evaluated on development queries grounded in canonical deterministic chunk IDs.")

                if dev_methods:
                    dev_rows = []
                    chart_dev_rows = []
                    for m in dev_methods:
                        abs_m = m.get("abstention_metrics", {})
                        dev_rows.append({
                            "Retrieval Pipeline": m["method_name"],
                            "Precision@5": f"{m['mean_precision_at_k']:.3f} [{m['precision_ci_95'][0]:.3f}, {m['precision_ci_95'][1]:.3f}]",
                            "Recall@5": f"{m['mean_recall_at_k']:.3f} [{m['recall_ci_95'][0]:.3f}, {m['recall_ci_95'][1]:.3f}]",
                            "Hit Rate@5": f"{m['mean_hit_rate_at_k']:.3f} [{m['hit_rate_ci_95'][0]:.3f}, {m['hit_rate_ci_95'][1]:.3f}]",
                            "MRR": f"{m['mrr']:.3f} [{m['mrr_ci_95'][0]:.3f}, {m['mrr_ci_95'][1]:.3f}]",
                            "nDCG@5": f"{m['mean_ndcg_at_k']:.3f} [{m['ndcg_ci_95'][0]:.3f}, {m['ndcg_ci_95'][1]:.3f}]",
                            "CAR (Abstain)": f"{abs_m.get('correct_abstention_rate', 1.0) * 100:.1f}%",
                            "FRR (False Retr)": f"{abs_m.get('false_retrieval_rate', 0.0) * 100:.1f}%",
                            "Mean Latency": f"{m['mean_latency_ms']:.2f} ms",
                            "P95 Latency": f"{m['p95_latency_ms']:.2f} ms",
                        })
                        chart_dev_rows.append({
                            "Pipeline": m["method_name"],
                            "Hit Rate@5": m["mean_hit_rate_at_k"],
                            "MRR": m["mrr"],
                            "nDCG@5": m["mean_ndcg_at_k"],
                        })

                    st.dataframe(dev_rows, use_container_width=True, hide_index=True)
                    st.bar_chart(pd.DataFrame(chart_dev_rows).set_index("Pipeline"))

                    if hybrid_dev_res:
                        h_hit = hybrid_dev_res.get("mean_hit_rate_at_k", 0.0) * 100.0
                        h_mrr = hybrid_dev_res.get("mrr", 0.0)
                        h_frr = hybrid_dev_res.get("abstention_metrics", {}).get("false_retrieval_rate", 0.0) * 100.0
                        b_hit = bm25_res.get("mean_hit_rate_at_k", 0.0)
                        b_lat = bm25_res.get("mean_latency_ms", 0.0)
                        st.info(
                            f"💡 **Dev Finding ($\\tau^* = {calib_tau:.2f}$)**: **Hybrid RRF** achieves "
                            f"**{h_hit:.1f}% Hit Rate@5** and **{h_mrr:.4f} MRR** ({h_frr:.1f}% FRR), "
                            f"while BM25 Sparse executes in **{b_lat:.2f} ms** (**{b_hit:.4f} Hit Rate@5**)."
                        )

                    if "category_breakdown" in hybrid_dev_res:
                        st.markdown("##### 📌 Hybrid RRF Breakdown by Inquiry Category")
                        cat_rows = [
                            {
                                "Category": cat_name,
                                "Questions": metrics.get("count", 0),
                                "Precision@5": f"{metrics.get('precision_at_k', 0):.3f}",
                                "Recall@5": f"{metrics.get('recall_at_k', 0):.3f}",
                                "Hit Rate@5": f"{metrics.get('hit_rate_at_k', 0):.3f}",
                                "MRR": f"{metrics.get('mrr', 0):.3f}",
                                "nDCG@5": f"{metrics.get('ndcg_at_k', 0):.3f}",
                                "Latency": f"{metrics.get('latency_ms', 0):.2f} ms",
                            }
                            for cat_name, metrics in hybrid_dev_res["category_breakdown"].items()
                        ]
                        st.dataframe(cat_rows, use_container_width=True, hide_index=True)
                else:
                    st.info("No development split benchmarks recorded.")

            # ---------------- SUBTAB 3: HELD-OUT TEST SPLIT ---------------- #
            with sub_test:
                test_n = test_methods[0].get("total_questions", meta.get("test_questions_count", 15)) if test_methods else meta.get("test_questions_count", 15)
                st.markdown(f"#### 🛡️ Held-Out Test Split Generalization Benchmarks ($N={test_n}$)")
                st.caption(f"Evaluated on unseen test queries with frozen optimal cutoff $\\tau^* = {calib_tau:.2f}$. Zero parameter tuning performed on this split.")

                if test_methods:
                    test_rows = []
                    for m in test_methods:
                        abs_m = m.get("abstention_metrics", {})
                        test_rows.append({
                            "Retrieval Pipeline": m["method_name"],
                            "Precision@5": f"{m['mean_precision_at_k']:.3f} [{m['precision_ci_95'][0]:.3f}, {m['precision_ci_95'][1]:.3f}]",
                            "Recall@5": f"{m['mean_recall_at_k']:.3f} [{m['recall_ci_95'][0]:.3f}, {m['recall_ci_95'][1]:.3f}]",
                            "Hit Rate@5": f"{m['mean_hit_rate_at_k']:.3f} [{m['hit_rate_ci_95'][0]:.3f}, {m['hit_rate_ci_95'][1]:.3f}]",
                            "MRR": f"{m['mrr']:.3f} [{m['mrr_ci_95'][0]:.3f}, {m['mrr_ci_95'][1]:.3f}]",
                            "nDCG@5": f"{m['mean_ndcg_at_k']:.3f} [{m['ndcg_ci_95'][0]:.3f}, {m['ndcg_ci_95'][1]:.3f}]",
                            "CAR (Abstain)": f"{abs_m.get('correct_abstention_rate', 1.0) * 100:.1f}%",
                            "FRR (False Retr)": f"{abs_m.get('false_retrieval_rate', 0.0) * 100:.1f}%",
                            "Mean Latency": f"{m['mean_latency_ms']:.2f} ms",
                            "P95 Latency": f"{m['p95_latency_ms']:.2f} ms",
                        })
                    st.dataframe(test_rows, use_container_width=True, hide_index=True)

                    if hybrid_test_res:
                        ht_hit = hybrid_test_res.get("mean_hit_rate_at_k", 0.0)
                        ht_car = hybrid_test_res.get("abstention_metrics", {}).get("correct_abstention_rate", 1.0)
                        ht_mrr = hybrid_test_res.get("mrr", 0.0)
                        st.success(
                            f"✅ **Generalization Confirmed**: Under frozen threshold $\\tau^* = {calib_tau:.2f}$, "
                            f"Hybrid RRF achieves **{ht_hit:.4f} Hit Rate@5**, **{ht_mrr:.4f} MRR**, and **{ht_car:.4f} CAR** on unseen held-out test queries."
                        )
                else:
                    st.info("No held-out test split results recorded in current experiment JSON.")

            # ---------------- SUBTAB 4: CALIBRATION CURVE ---------------- #
            with sub_calib:
                st.markdown("#### 🎯 Cosine Similarity Cutoff Calibration ($\\tau \\in [0.50, 0.75]$)")
                st.caption("Grid search on the Development split to determine the optimal threshold $\\tau^*$ balancing domain recall against out-of-domain false positives.")

                if calib_curve:
                    calib_rows = []
                    calib_chart_rows = []
                    for c in calib_curve:
                        t_val = float(c["threshold"])
                        is_opt = " ⭐ OPTIMAL" if abs(t_val - calib_tau) < 1e-6 else ""
                        calib_rows.append({
                            "Threshold (τ)": f"{t_val:.2f}{is_opt}",
                            "Answerable Hit Rate@5": f"{c['answerable_hit_rate'] * 100:.1f}%",
                            "Unanswerable CAR": f"{c['unanswerable_car'] * 100:.1f}%",
                            "Unanswerable FRR": f"{c['unanswerable_frr'] * 100:.1f}%",
                            "Retrieval Precision": f"{c['retrieval_precision'] * 100:.1f}%",
                            "Balanced F1 Score": f"{c['balanced_f1']:.4f}",
                        })
                        calib_chart_rows.append({
                            "Threshold": f"{t_val:.2f}",
                            "Hit Rate@5": c["answerable_hit_rate"],
                            "CAR": c["unanswerable_car"],
                            "Balanced F1": c["balanced_f1"],
                        })
                    st.dataframe(calib_rows, use_container_width=True, hide_index=True)
                    st.line_chart(pd.DataFrame(calib_chart_rows).set_index("Threshold"))

                    opt_hit = opt_calib_row.get("answerable_hit_rate", 1.0) * 100.0
                    opt_frr = opt_calib_row.get("unanswerable_frr", 0.0) * 100.0
                    opt_f1_disp = opt_calib_row.get("balanced_f1", 1.0)
                    st.warning(
                        f"🛡️ **Calibration Analysis**: Selected optimal cutoff $\\tau^* = {calib_tau:.2f}$ achieves "
                        f"**{opt_hit:.1f}% Hit Rate@5** with **{opt_frr:.1f}% False Retrieval Rate** ($F_1 = {opt_f1_disp:.4f}$)."
                    )
                else:
                    st.info("No calibration curve data recorded.")

            # ---------------- SUBTAB 5: LATENCY DECOMPOSITION ---------------- #
            with sub_lat:
                st.markdown("#### ⏱️ Granular Latency Decomposition (Local CPU vs Cloud API)")
                st.caption("Stage-by-stage latency measurements across query preprocessing, embedding generation, Pinecone query, local BM25, and RRF fusion.")

                if dev_methods:
                    lat_rows = []
                    for m in dev_methods:
                        lb = m.get("latency_breakdown", {})
                        lat_rows.append({
                            "Pipeline": m["method_name"],
                            "Query Prep (ms) [Local]": f"{lb.get('query_preprocessing_ms', 0):.3f}",
                            "Embedding (ms) [Cloud]": f"{lb.get('embedding_generation_ms', 0):.2f}",
                            "Pinecone (ms) [Cloud]": f"{lb.get('pinecone_search_ms', 0):.2f}",
                            "BM25 (ms) [Local]": f"{lb.get('bm25_search_ms', 0):.3f}",
                            "RRF Fusion (ms) [Local]": f"{lb.get('rrf_fusion_ms', 0):.3f}",
                            "Total Latency (ms)": f"{lb.get('total_latency_ms', m['mean_latency_ms']):.2f}",
                        })
                    st.dataframe(lat_rows, use_container_width=True, hide_index=True)

                    bm25_total = float(bm25_res.get("mean_latency_ms") or 0.0)
                    dense_total = float(dense_res.get("mean_latency_ms") or 0.0)
                    if bm25_total > 0 and dense_total > 0:
                        speedup = int(round(dense_total / bm25_total))
                        st.info(
                            f"⚡ **Latency Asymmetry**: Local CPU Okapi BM25 executes in **{bm25_total:.2f} ms** vs "
                            f"**{dense_total:.2f} ms** for cloud dense retrieval (~**{speedup:,}x faster**)."
                        )
                else:
                    st.info("No latency breakdown recorded.")

            # ---------------- SUBTAB 6: CHUNK SIZE SENSITIVITY ---------------- #
            with sub_chunk:
                st.markdown("#### 📐 Chunk Size & Information Boundary Analysis")
                st.caption("Empirical comparison across Small (500 chars), Medium (1000 chars), and Large (1500 chars) chunk configurations.")

                if chunk_comp:
                    chunk_rows = []
                    for strat_key, strat_data in chunk_comp.items():
                        m_name = str(strat_data.get("method_name", ""))
                        win_label = m_name.split(": ")[-1].rstrip(")") if ": " in m_name else strat_key.capitalize()
                        chunk_rows.append({
                            "Strategy Preset": strat_key.capitalize(),
                            "Window Size": win_label,
                            "Precision@5": f"{strat_data['mean_precision_at_k']:.3f} [{strat_data['precision_ci_95'][0]:.3f}, {strat_data['precision_ci_95'][1]:.3f}]",
                            "Recall@5": f"{strat_data['mean_recall_at_k']:.3f} [{strat_data['recall_ci_95'][0]:.3f}, {strat_data['recall_ci_95'][1]:.3f}]",
                            "Hit Rate@5": f"{strat_data['mean_hit_rate_at_k']:.3f}",
                            "MRR": f"{strat_data['mrr']:.3f}",
                            "nDCG@5": f"{strat_data['mean_ndcg_at_k']:.3f}",
                            "Mean Latency": f"{strat_data['mean_latency_ms']:.2f} ms",
                        })
                    st.dataframe(chunk_rows, use_container_width=True, hide_index=True)

                    s_hit = chunk_comp.get("small", {}).get("mean_hit_rate_at_k", 0.0) * 100.0
                    m_hit = chunk_comp.get("medium", {}).get("mean_hit_rate_at_k", 0.0) * 100.0
                    l_hit = chunk_comp.get("large", {}).get("mean_hit_rate_at_k", 0.0) * 100.0
                    st.info(
                        f"💡 **Boundary Analysis**: Small chunks achieve **{s_hit:.1f}% Hit Rate@5**, "
                        f"Medium reaches **{m_hit:.1f}%**, and Large captures **{l_hit:.1f}%** of contiguous formulas & multi-line tables."
                    )
                else:
                    st.info("No chunk size comparison data recorded.")

            # ---------------- SUBTAB 7: QUALITATIVE PILOT ---------------- #
            with sub_pilot:
                st.markdown("#### 📝 Qualitative Answer Quality Pilot (Audited)")
                st.caption("Audited review of representative technical queries verifying faithfulness, relevance, citations, and numerical accuracy.")

                if pilot_cases:
                    for i, case in enumerate(pilot_cases):
                        q_preview = str(case.get("question", ""))[:75]
                        with st.expander(f"📌 [{case.get('question_id', i+1)}] {case.get('category', 'General')}: {q_preview}...", expanded=(i == 0)):
                            st.markdown(f"**Question**: {case.get('question', '')}")
                            st.markdown(f"**Expected Verbatim Ground Truth**: {case.get('expected_answer', '')}")
                            if case.get("generated_answer"):
                                st.markdown(f"**Model Generated Answer**: {case['generated_answer']}")
                            if case.get("source_citations"):
                                st.markdown("**Source Citations**: " + ", ".join(f"`{c}`" for c in case["source_citations"]))
                            col_f, col_r, col_c = st.columns(3)
                            with col_f:
                                st.markdown(f"**Faithfulness**: `{case.get('faithfulness', 'N/A')}`")
                            with col_r:
                                st.markdown(f"**Answer Relevance**: `{case.get('answer_relevance', 'N/A')}`")
                            with col_c:
                                cit_str = "✅ Valid Citations" if case.get("citations_valid", True) else "❌ Invalid Citations"
                                st.markdown(f"**Citation Grounding**: `{cit_str}`")
                            if case.get("factual_or_citation_errors"):
                                st.caption(f"🔎 **Audit Notes**: {case['factual_or_citation_errors']}")
                            verdict = str(case.get("review_verdict", "PASS"))
                            if verdict.startswith("FAIL"):
                                st.warning(f"**Review Verdict**: {verdict}")
                            else:
                                st.success(f"**Review Verdict**: {verdict}")
                            if case.get("retrieved_chunk_ids"):
                                st.markdown("**Retrieved Canonical Chunks**:")
                                for cid in case["retrieved_chunk_ids"]:
                                    st.code(cid, language="text")
                else:
                    st.info("No qualitative pilot cases recorded.")

            # ---------------- SUBTAB 8: REPORT & ERROR ANALYSIS ---------------- #
            with sub_report:
                st.markdown("#### 📄 Full Markdown Benchmark Report & Error Analysis")

                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    if report_md_path.exists():
                        st.download_button(
                            "⬇️ Download RAG_EVALUATION_REPORT.md",
                            data=report_md_path.read_text(encoding="utf-8"),
                            file_name="RAG_EVALUATION_REPORT.md",
                            mime="text/markdown",
                            key="eval_dl_report_md",
                        )
                with dl_col2:
                    st.download_button(
                        "⬇️ Download EXPERIMENT_RESULTS.json",
                        data=raw_json_text,
                        file_name="EXPERIMENT_RESULTS.json",
                        mime="application/json",
                        key="eval_dl_results_json",
                    )

                if report_md_path.exists():
                    with st.expander("📖 Full Unified Evaluation Report (`RAG_EVALUATION_REPORT.md`)", expanded=True):
                        st.markdown(report_md_path.read_text(encoding="utf-8"))
                else:
                    st.info("RAG_EVALUATION_REPORT.md not found.")

                st.divider()
                if ERROR_MD_PATH.exists():
                    with st.expander("⚠️ Failure & Error Taxonomy (`ERROR_ANALYSIS.md`)", expanded=False):
                        st.markdown(ERROR_MD_PATH.read_text(encoding="utf-8"))
                else:
                    st.info("ERROR_ANALYSIS.md not found.")

            st.divider()

            # ---------------- RE-RUN BENCHMARK ACTION ---------------- #
            if IS_REMOTE_BACKEND:
                st.info("ℹ️ Live benchmark re-execution runs locally (`python -m app.evaluation.runner`) so cloud frontend containers do not expose evaluation keys.")
            else:
                if st.button("🔄 Re-run Complete Evaluation Benchmark Suite", key="eval_rerun_btn", use_container_width=True):
                    with st.spinner("Executing unified IR + V2 feature benchmark suite (uses disk cache, 0 extra tokens)..."):
                        try:
                            from app.evaluation.runner import ExperimentRunner
                            r = ExperimentRunner()
                            r.run_all()
                            st.toast("Unified evaluation benchmark completed!", icon="✅")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Execution Error: {e}")

        except Exception as e:
            st.error(f"Error parsing experiment results: {e}")