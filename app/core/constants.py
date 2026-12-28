"""
Application-wide constants.
Avoid hardcoding values throughout the project.
"""

# ==========================================
# API
# ==========================================

API_PREFIX = "/api/v1"
RAG_SIMILARITY_THRESHOLD = 0.55

# ==========================================
# Supported File Types
# ==========================================

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
}

SUPPORTED_FILE_EXTENSIONS = {
    # Documents & PDF
    ".pdf",
    # Images (Multimodal Vision & OCR)
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".bmp",
    ".webp",
    # Office
    ".docx",
    ".pptx",
    # Tabular
    ".csv",
    ".xlsx",
    # Text
    ".txt",
    ".md",
}

SUPPORTED_MIME_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/bmp",
    "image/webp",
    "image/x-ms-bmp",
    "image/x-tiff",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "text/csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/plain",
    "text/markdown",
}

# ==========================================
# Retrieval
# ==========================================

DEFAULT_TOP_K = 5
MAX_TOP_K = 20

# ==========================================
# Chunking
# ==========================================

MIN_CHUNK_SIZE = 200
MAX_CHUNK_SIZE = 2000

# ==========================================
# Upload
# ==========================================

MAX_FILE_SIZE_MB = 20
MAX_TOTAL_UPLOAD_MB = 25
MAX_PDF_PAGES = 150
MAX_TABULAR_ROWS = 5000
MAX_CHUNKS_PER_UPLOAD = 250

UPLOAD_FOLDER = "data/uploads"
BM25_FOLDER = "data/bm25"


class UploadLimitError(ValueError):
    """Raised when an uploaded document exceeds safe size, page, row, or chunk limits."""
    pass

# ==========================================
# Status Messages
# ==========================================

UPLOAD_SUCCESS = "Document uploaded successfully."

INDEX_SUCCESS = "Document indexed successfully."

DELETE_SUCCESS = "Document deleted successfully."

NO_DOCUMENT_FOUND = "No document found."

# ==========================================
# Metadata Keys
# ==========================================

SOURCE = "source"
PAGE = "page"
CHUNK_ID = "chunk_id"

# ==========================================
# API Tags (Swagger)
# ==========================================

CHAT_TAG = "Chat"
DOCUMENT_TAG = "Documents"
SYSTEM_TAG = "System"
