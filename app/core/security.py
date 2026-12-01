from collections import defaultdict, deque
import hashlib
import hmac
import ipaddress
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Optional

from fastapi import Header, HTTPException, Request

from app.core.config import settings

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def is_valid_session_id(session_id: Optional[str]) -> bool:
    """Return True if session_id matches safe alphanumeric/UUID format."""
    if not session_id or not isinstance(session_id, str):
        return False
    return bool(SESSION_ID_PATTERN.fullmatch(session_id.strip()))


def generate_session_credentials() -> tuple[str, str]:
    """Generate a fresh random session_id and high-entropy secret session_token."""
    import uuid

    return str(uuid.uuid4()), secrets.token_urlsafe(32)


def hash_session_token(token: str) -> str:
    """Compute SHA-256 hex digest of a session token (raw tokens are never stored)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_constant_time(expected: str, provided: str) -> bool:
    """Timing-safe string equality check."""
    if not expected or not provided:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


def sanitize_header_text(value: Optional[str], max_len: int = 512) -> str:
    """Strip control characters (newlines/null bytes) and cap length to prevent log injection."""
    if not value:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value)).strip()
    return cleaned[:max_len]


def sanitize_ip(raw_ip: Optional[str]) -> str:
    """Extract and validate the leading IPv4/IPv6 address safely."""
    if not raw_ip:
        return "unknown"
    candidate = str(raw_ip).split(",", 1)[0].strip()
    if not candidate:
        return "unknown"
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        cleaned = sanitize_header_text(candidate, max_len=64)
        return cleaned or "unknown"


def extract_client_ip(request: Request, body_ip: Optional[str] = None) -> str:
    """
    Resolve client IP from Streamlit-forwarded IP, X-Forwarded-For, or socket peer.
    """
    if body_ip:
        parsed = sanitize_ip(body_ip)
        if parsed != "unknown":
            return parsed

    forwarded_for = request.headers.get("x-forwarded-for") or request.headers.get("x-real-ip")
    if forwarded_for:
        parsed = sanitize_ip(forwarded_for)
        if parsed != "unknown":
            return parsed

    if request.client and request.client.host:
        return sanitize_ip(request.client.host)

    return "unknown"


def safe_session_dir(base_dir: Path, session_id: str) -> Path:
    """Resolve and validate a session-specific directory under base_dir."""
    if not is_valid_session_id(session_id):
        raise ValueError("Invalid session_id format.")
    resolved_base = base_dir.resolve()
    target = (resolved_base / session_id.strip()).resolve()
    if not target.is_relative_to(resolved_base) or target == resolved_base:
        raise ValueError("Path traversal detected in session directory.")
    return target


def safe_session_file(base_dir: Path, session_id: str, filename: str) -> Path:
    """Resolve and validate a file path inside a session directory."""
    session_dir = safe_session_dir(base_dir, session_id)
    safe_name = Path(filename).name.strip()
    if not safe_name or safe_name in {".", ".."} or safe_name.startswith("."):
        raise ValueError("Invalid filename.")
    target = (session_dir / safe_name).resolve()
    if not target.is_relative_to(session_dir):
        raise ValueError("Path traversal detected in filename.")
    return target


async def verify_backend_api_key(
    x_backend_key: Optional[str] = Header(default=None, alias="X-Backend-Key"),
) -> None:
    """
    Enforce shared frontend-to-backend secret when BACKEND_API_KEY is configured.
    No-op when BACKEND_API_KEY is blank (local dev/tests).
    """
    configured_key = (settings.BACKEND_API_KEY or "").strip()
    if not configured_key:
        return
    if not x_backend_key or not verify_constant_time(configured_key, x_backend_key.strip()):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Invalid or missing backend API key.",
        )


async def verify_admin_api_key(
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
) -> None:
    """
    Fail-closed guard for remote admin maintenance endpoints.
    Disabled (returns 403) unless ADMIN_API_KEY is explicitly configured and matched.
    """
    configured_admin_key = (settings.ADMIN_API_KEY or "").strip()
    if not configured_admin_key:
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Remote admin endpoints are disabled (ADMIN_API_KEY is not configured).",
        )
    if not x_admin_key or not verify_constant_time(configured_admin_key, x_admin_key.strip()):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Invalid or missing admin API key.",
        )


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter per client key."""

    def __init__(self, window_seconds: int = 60):
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, max_requests: int) -> None:
        if max_requests <= 0:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_requests:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please wait a moment before sending more requests.",
                )
            dq.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
