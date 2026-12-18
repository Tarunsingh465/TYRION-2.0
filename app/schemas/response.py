from pydantic import BaseModel
from typing import List


class SourceDocument(BaseModel):
    source: str
    page: int | None = None
    section: str | None = None
    slide_number: int | None = None
    sheet_name: str | None = None
    cell_anchor: str | None = None
    image_index: int | None = None
    extraction_method: str | None = None
    file_type: str | None = None
    doc_type: str | None = None
    score: float | None = None
    rrf_score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    out_of_context: bool = False
    similarity_score: float | None = None


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    message: str


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str