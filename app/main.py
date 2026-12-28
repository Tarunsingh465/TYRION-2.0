from contextlib import asynccontextmanager
import threading

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger()


def _run_startup_maintenance() -> None:
    """Initialize DB schema and sweep expired sessions off the main event loop."""
    try:
        from app.db.database import init_db
        from app.services.cleanup_service import CleanupService

        init_db()
        CleanupService().cleanup_expired_sessions(force=False)
    except Exception as e:
        logger.warning(f"Startup DB/TTL initialization notice: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup and shutdown events.
    Heavy DB/TTL checks run in a background daemon thread so /health responds immediately.
    """
    logger.info("Starting RAG FastAPI Application...")
    threading.Thread(
        target=_run_startup_maintenance,
        name="startup-maintenance",
        daemon=True,
    ).start()

    yield

    logger.info("Shutting down RAG FastAPI Application...")


docs_disabled = bool(settings.HIDE_API_DOCS)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Industrial Knowledge Intelligence & Decision Support RAG API",
    lifespan=lifespan,
    docs_url=None if docs_disabled else "/docs",
    redoc_url=None if docs_disabled else "/redoc",
    openapi_url=None if docs_disabled else "/openapi.json",
)

allowed_origins = [
    origin.strip()
    for origin in (settings.ALLOWED_ORIGINS or "*").split(",")
    if origin.strip()
] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.get("/", tags=["System"])
async def root():
    return {
        "message": "Welcome to RAG FastAPI",
        "version": settings.APP_VERSION,
    }


@app.api_route("/health", methods=["GET", "HEAD"], tags=["System"])
async def health():
    return {
        "status": "online",
        "version": settings.APP_VERSION,
        "app": settings.APP_NAME,
    }


app.include_router(router)
