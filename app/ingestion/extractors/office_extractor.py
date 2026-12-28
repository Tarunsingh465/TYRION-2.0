"""
Office Document Extractor for TYRION-2.0.
Extracts structured hierarchical text, tables, and embedded images from DOCX and PPTX.
Preserves slide numbers, image indices, and table associations.
"""

import gc
import hashlib
import io
from pathlib import Path
import time
from typing import List

from PIL import Image
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from pptx import Presentation

from app.core.config import settings
from app.core.logger import get_logger
from app.vision.client import get_vision_client
from app.vision.preprocessor import ImagePreprocessor

logger = get_logger()


class OfficeExtractor:
    """
    Structured extractor for Microsoft Office documents (.docx and .pptx).
    Extracts text, markdown tables, and embedded diagrams/photographs with provenance.
    """

    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.vision_client = get_vision_client()

    def extract(self, file_path: Path) -> List[Document]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()

        if suffix == ".docx":
            return self._extract_docx(file_path)
        elif suffix == ".pptx":
            return self._extract_pptx(file_path)
        else:
            raise ValueError(f"Unsupported Office document format: '{suffix}'")

    def _extract_docx(self, file_path: Path) -> List[Document]:
        try:
            doc = DocxDocument(file_path)
        except Exception as e:
            logger.error(f"Failed to open DOCX file '{file_path.name}': {e}")
            raise ValueError(f"Malformed or unreadable DOCX file: {e}")

        documents: List[Document] = []
        current_section = "General / Introduction"
        current_block: List[str] = []
        approx_page = 1
        words_count = 0

        def flush_block(section_name: str, has_tbl: bool = False):
            nonlocal words_count, approx_page
            content = "\n".join(current_block).strip()
            if content:
                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": file_path.name,
                            "page": approx_page,
                            "section": section_name,
                            "has_table": has_tbl,
                            "file_type": ".docx",
                            "doc_type": "docx_section",
                        },
                    )
                )
                current_block.clear()
                words_count += len(content.split())
                if words_count > 450:
                    approx_page += 1
                    words_count = 0

        # 1. Traverse body elements in document order
        for child in doc.element.body:
            if isinstance(child, CT_P):
                p = Paragraph(child, doc)
                text = p.text.strip()
                if not text:
                    continue

                style_name = (p.style.name if p.style else "").lower()
                is_heading = style_name.startswith("heading") or (p.style and p.style.name in ["Title", "Subtitle"])

                if is_heading:
                    if current_block:
                        flush_block(current_section)
                    current_section = text
                    current_block.append(f"### {text}")
                else:
                    current_block.append(text)

            elif isinstance(child, CT_Tbl):
                tbl = Table(child, doc)
                md_table = self._table_to_markdown(tbl)
                if md_table:
                    current_block.append(f"\n{md_table}\n")
                    flush_block(current_section, has_tbl=True)

        if current_block:
            flush_block(current_section)

        # 2. Extract embedded images in DOCX with whole-document OCR cap, deadline, and proper cleanup
        cloud_vision_enabled = bool(settings.ALLOW_CLOUD_VISION_PROCESSING)
        max_visual_ops = max(1, int(getattr(settings, "VISION_MAX_CALLS_PER_UPLOAD", 5))) if cloud_vision_enabled else 3
        max_ocr_seconds = 90.0 if cloud_vision_enabled else 30.0
        min_img_bytes = 1500 if cloud_vision_enabled else 4096
        has_meaningful_doc_text = sum(len(d.page_content) for d in documents) >= 50
        allow_embedded = cloud_vision_enabled or not has_meaningful_doc_text
        if settings.ENABLE_IMAGE_ANALYSIS and allow_embedded and hasattr(doc, "part"):
            img_counter = 0
            visual_ops_used = 0
            ocr_started_at = time.monotonic()
            seen_docx_hashes: set[str] = set()
            for rel in doc.part.related_parts.values():
                if visual_ops_used >= max_visual_ops or (time.monotonic() - ocr_started_at) >= max_ocr_seconds:
                    break
                if "image" in rel.content_type:
                    img_counter += 1
                    try:
                        raw_img_bytes = rel.blob
                        if not raw_img_bytes or len(raw_img_bytes) < min_img_bytes:
                            continue
                        pil_img = Image.open(io.BytesIO(raw_img_bytes))
                        try:
                            is_dec, reason = self.preprocessor.is_decorative_or_ignorable(pil_img, raw_img_bytes)
                            if is_dec:
                                continue

                            img_hash = hashlib.sha256(raw_img_bytes).hexdigest()
                            if img_hash in seen_docx_hashes:
                                continue
                            seen_docx_hashes.add(img_hash)

                            frames = self.preprocessor.load_and_preprocess(pil_img)
                            for f_img, f_meta in frames:
                                try:
                                    if visual_ops_used >= max_visual_ops or (time.monotonic() - ocr_started_at) >= max_ocr_seconds:
                                        break
                                    visual_ops_used += 1
                                    v_res = self.vision_client.analyze_image(
                                        image=f_img,
                                        prompt_hint=f"DOCX embedded image {img_counter} from {file_path.name}",
                                        metadata=f_meta,
                                    )
                                    v_md = v_res.to_rag_markdown()
                                    if v_md.strip():
                                        documents.append(
                                            Document(
                                                page_content=v_md,
                                                metadata={
                                                    "source": file_path.name,
                                                    "page": approx_page,
                                                    "image_index": img_counter,
                                                    "file_type": ".docx",
                                                    "doc_type": "docx_embedded_image",
                                                    "extraction_method": v_res.metadata.get("provider", "gemini-vision"),
                                                    "technical_labels": v_res.technical_labels[:10],
                                                    "units_and_measurements": v_res.units_and_measurements[:10],
                                                },
                                            )
                                        )
                                finally:
                                    f_img.close()
                        finally:
                            pil_img.close()
                    except Exception as e:
                        logger.debug(f"Failed to process embedded image {img_counter} in DOCX: {e}")
            gc.collect()

        logger.info(f"Extracted {len(documents)} structured block(s) from DOCX '{file_path.name}'")
        return documents

    def _table_to_markdown(self, table: Table) -> str:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(cells)

        if not rows:
            return ""

        headers = rows[0]
        body = rows[1:] if len(rows) > 1 else []

        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in body:
            padded_row = row + [""] * (len(headers) - len(row))
            md_lines.append("| " + " | ".join(padded_row[:len(headers)]) + " |")

        return "\n".join(md_lines)

    def _extract_pptx(self, file_path: Path) -> List[Document]:
        try:
            prs = Presentation(file_path)
        except Exception as e:
            logger.error(f"Failed to open PPTX file '{file_path.name}': {e}")
            raise ValueError(f"Malformed or unreadable PPTX file: {e}")

        documents: List[Document] = []
        seen_pptx_hashes: set[str] = set()
        cloud_vision_enabled = bool(settings.ALLOW_CLOUD_VISION_PROCESSING)
        max_visual_ops = max(1, int(getattr(settings, "VISION_MAX_CALLS_PER_UPLOAD", 5))) if cloud_vision_enabled else 3
        max_ocr_seconds = 90.0 if cloud_vision_enabled else 30.0
        min_img_bytes = 1500 if cloud_vision_enabled else 4096
        visual_ops_used = 0
        ocr_started_at = time.monotonic()

        for slide_idx, slide in enumerate(prs.slides, start=1):
            slide_parts: List[str] = []
            has_table = False
            pending_images: List[tuple[int, bytes]] = []
            img_index_on_slide = 0

            for shape in slide.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        text = paragraph.text.strip()
                        if text:
                            slide_parts.append(text)
                elif shape.has_table:
                    has_table = True
                    table_lines = []
                    for row in shape.table.rows:
                        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                        if any(cells):
                            table_lines.append("| " + " | ".join(cells) + " |")
                    if table_lines:
                        slide_parts.append("\n".join(table_lines))

                # Defer embedded image OCR until slide text length is known (so local-only mode skips images on text slides)
                elif settings.ENABLE_IMAGE_ANALYSIS and hasattr(shape, "image"):
                    img_index_on_slide += 1
                    try:
                        raw_blob = shape.image.blob
                        if raw_blob and len(raw_blob) >= min_img_bytes:
                            pending_images.append((img_index_on_slide, raw_blob))
                    except Exception as e:
                        logger.debug(f"Failed to read PPTX slide image: {e}")

            content = "\n".join(slide_parts).strip()
            has_slide_text = len(content) >= 50
            allow_slide_images = cloud_vision_enabled or not has_slide_text

            if allow_slide_images and pending_images:
                for img_idx, raw_blob in pending_images[:4]:
                    if visual_ops_used >= max_visual_ops or (time.monotonic() - ocr_started_at) >= max_ocr_seconds:
                        break
                    try:
                        pil_img = Image.open(io.BytesIO(raw_blob))
                        try:
                            is_dec, reason = self.preprocessor.is_decorative_or_ignorable(pil_img, raw_blob)
                            if is_dec:
                                continue

                            img_hash = hashlib.sha256(raw_blob).hexdigest()
                            if img_hash in seen_pptx_hashes:
                                continue
                            seen_pptx_hashes.add(img_hash)

                            frames = self.preprocessor.load_and_preprocess(pil_img)
                            for f_img, f_meta in frames:
                                try:
                                    if visual_ops_used >= max_visual_ops or (time.monotonic() - ocr_started_at) >= max_ocr_seconds:
                                        break
                                    visual_ops_used += 1
                                    v_res = self.vision_client.analyze_image(
                                        image=f_img,
                                        prompt_hint=f"PPTX Slide {slide_idx} Image from {file_path.name}",
                                        metadata=f_meta,
                                    )
                                    v_md = v_res.to_rag_markdown()
                                    if v_md.strip():
                                        documents.append(
                                            Document(
                                                page_content=v_md,
                                                metadata={
                                                    "source": file_path.name,
                                                    "page": slide_idx,
                                                    "slide_number": slide_idx,
                                                    "image_index": img_idx,
                                                    "file_type": ".pptx",
                                                    "doc_type": "pptx_embedded_image",
                                                    "extraction_method": v_res.metadata.get("provider", "gemini-vision"),
                                                    "technical_labels": v_res.technical_labels[:10],
                                                    "units_and_measurements": v_res.units_and_measurements[:10],
                                                },
                                            )
                                        )
                                finally:
                                    f_img.close()
                        finally:
                            pil_img.close()
                    except Exception as e:
                        logger.debug(f"Failed to extract PPTX slide image: {e}")

            if not content:
                content = f"[Slide {slide_idx}: Visual/Diagrammatic slide with no extractable text]"

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "page": slide_idx,
                        "slide_number": slide_idx,
                        "has_table": has_table,
                        "file_type": ".pptx",
                        "doc_type": "pptx_slide_text",
                    },
                )
            )
        if visual_ops_used > 0:
            gc.collect()

        if not documents:
            documents.append(
                Document(
                    page_content="[Empty presentation: No slides found]",
                    metadata={
                        "source": file_path.name,
                        "page": 1,
                        "slide_number": 1,
                        "has_table": False,
                        "file_type": ".pptx",
                    },
                )
            )

        logger.info(f"Extracted {len(documents)} item(s) from PPTX '{file_path.name}'")
        return documents
