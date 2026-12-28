"""
Local and Multimodal PDF Extractor for TYRION-2.0.
Extracts native text offline using pypdf. For scanned, image-only, or vector-outlined
PDF pages with little/no extractable text, extracts embedded images or renders the
full page via PDFium (pypdfium2) and invokes multimodal vision / local OCR.
"""

import gc
import hashlib
import io
from pathlib import Path
import time
from typing import List, Optional

from PIL import Image, ImageStat
import pypdf
from langchain_core.documents import Document

from app.core.config import settings
from app.core.constants import MAX_PDF_PAGES, UploadLimitError
from app.core.logger import get_logger
from app.ingestion.cleaner import TextCleaner
from app.vision.client import get_vision_client
from app.vision.preprocessor import ImagePreprocessor

logger = get_logger()


class PdfExtractor:
    """
    Extract text from PDFs locally using pypdf, with multimodal vision and full-page
    rendering intelligence for scanned pages, vector-outlined PDFs, and diagrams.
    """

    def __init__(self):
        self.cleaner = TextCleaner()
        self.preprocessor = ImagePreprocessor()
        self.vision_client = get_vision_client()

    def _extract_docs_from_pil(
        self,
        pil_img: Image.Image,
        file_name: str,
        page_num: int,
        total_pages: int,
        doc_type: str,
        prompt_hint: str,
        image_index: Optional[int] = None,
    ) -> List[Document]:
        """Run preprocessor + VisionClient on a single PIL image and build RAG Documents."""
        docs: List[Document] = []
        processed_frames = self.preprocessor.load_and_preprocess(pil_img)
        for f_img, f_meta in processed_frames:
            vision_res = self.vision_client.analyze_image(
                image=f_img,
                prompt_hint=prompt_hint,
                metadata=f_meta,
            )
            has_useful_text = bool(
                vision_res.ocr_text.strip()
                or vision_res.tables_markdown
                or vision_res.processing_status == "success"
            )
            if not has_useful_text and vision_res.processing_status in {"cloud_disabled", "partial_fallback", "failed"}:
                logger.warning(
                    f"Vision/OCR returned no readable text on page {page_num} of '{file_name}' "
                    f"(status={vision_res.processing_status})."
                )
                continue

            vision_md = self.cleaner.clean(vision_res.to_rag_markdown())
            if vision_md.strip():
                meta = {
                    "source": file_name,
                    "file_name": file_name,
                    "page": page_num,
                    "total_pages": total_pages,
                    "file_type": ".pdf",
                    "doc_type": doc_type,
                    "extraction_method": vision_res.metadata.get("provider", "gemini-vision"),
                    "technical_labels": vision_res.technical_labels[:10],
                    "units_and_measurements": vision_res.units_and_measurements[:10],
                }
                if image_index is not None:
                    meta["image_index"] = image_index
                docs.append(Document(page_content=vision_md, metadata=meta))
        return docs

    @staticmethod
    def _is_blank_rendered_page(pil_img: Image.Image) -> bool:
        """Skip completely uniform blank white pages without skipping valid low-ink pages."""
        try:
            stat = ImageStat.Stat(pil_img.convert("RGB"))
            return (max(stat.stddev) if stat.stddev else 0.0) < 1.5
        except Exception:
            return False

    def _render_and_extract_page(
        self,
        pdfium_doc,
        page_index: int,
        file_name: str,
        total_pages: int,
        scale: float = 1.5,
    ) -> List[Document]:
        """Render a PDF page via pypdfium2 and release bitmap/PIL buffers promptly."""
        page_num = page_index + 1
        pdfium_page = pdfium_doc[page_index]
        bitmap = None
        pil_img = None
        try:
            bitmap = pdfium_page.render(scale=scale)
            pil_img = bitmap.to_pil()
        finally:
            if bitmap is not None and hasattr(bitmap, "close"):
                try:
                    bitmap.close()
                except Exception:
                    pass
            if hasattr(pdfium_page, "close"):
                try:
                    pdfium_page.close()
                except Exception:
                    pass

        try:
            if pil_img is None or self._is_blank_rendered_page(pil_img):
                logger.debug(f"Skipping blank rendered PDF page {page_num} in '{file_name}'.")
                return []

            return self._extract_docs_from_pil(
                pil_img=pil_img,
                file_name=file_name,
                page_num=page_num,
                total_pages=total_pages,
                doc_type="scanned_page_vision",
                prompt_hint=(
                    f"Full rendered PDF page from '{file_name}', Page {page_num} of {total_pages}. "
                    "Transcribe all visible text, headings, course codes, modules, bullet points, and Markdown tables faithfully."
                ),
                image_index=1,
            )
        finally:
            if pil_img is not None:
                try:
                    pil_img.close()
                except Exception:
                    pass
            gc.collect()

    def extract(self, file_path: Path) -> List[Document]:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Extracting PDF content (text + visual diagrams): {file_path.name}")
        try:
            reader = pypdf.PdfReader(str(file_path))
        except Exception as e:
            logger.error(f"Failed to open PDF '{file_path.name}': {e}")
            raise ValueError(f"Malformed or unreadable PDF: {e}")

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as e:
                logger.warning(f"Could not decrypt PDF '{file_path.name}': {e}")

        documents: List[Document] = []
        total_pages = len(reader.pages)
        if total_pages > MAX_PDF_PAGES:
            del reader
            raise UploadLimitError(
                f"PDF '{file_path.name}' has {total_pages} pages (max {MAX_PDF_PAGES} pages per upload). "
                "Please split the PDF into smaller sections."
            )
        seen_image_hashes: set[str] = set()
        pdfium_doc = None
        cloud_vision_enabled = bool(settings.ALLOW_CLOUD_VISION_PROCESSING)
        max_visual_ops = max(1, int(getattr(settings, "VISION_MAX_CALLS_PER_UPLOAD", 5))) if cloud_vision_enabled else 3
        max_ocr_seconds = 90.0 if cloud_vision_enabled else 30.0
        visual_ops_used = 0
        ocr_started_at = time.monotonic()

        try:
            for index, page in enumerate(reader.pages):
                page_num = index + 1
                raw_text = ""
                try:
                    raw_text = page.extract_text() or ""
                except Exception as e:
                    logger.warning(f"Error extracting text on page {page_num} of '{file_path.name}': {e}")

                text = self.cleaner.clean(raw_text)
                has_meaningful_text = bool(text and len(text.strip()) >= 50)

                # 1. Normal text extraction when sufficient embedded PDF text exists
                if has_meaningful_text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file_path.name,
                                "file_name": file_path.name,
                                "page": page_num,
                                "total_pages": total_pages,
                                "file_type": ".pdf",
                                "doc_type": "pdf_page_text",
                                "extraction_method": "pypdf",
                            },
                        )
                    )

                # 2. Extract embedded raster images bounded tightly to avoid multi-minute OCR timeouts on low-CPU hosts.
                # When running local-only Tesseract (ALLOW_CLOUD_VISION_PROCESSING=False), skip embedded images on
                # pages that already have full extractable text so 10+ page illustrated PDFs index in seconds.
                page_visual_docs_added = 0
                is_scanned_page = not has_meaningful_text
                within_ocr_budget = (
                    visual_ops_used < max_visual_ops
                    and (time.monotonic() - ocr_started_at) < max_ocr_seconds
                )
                allow_embedded_on_page = is_scanned_page or cloud_vision_enabled
                if (
                    settings.ENABLE_IMAGE_ANALYSIS
                    and within_ocr_budget
                    and allow_embedded_on_page
                    and hasattr(page, "images")
                    and page.images
                ):
                    max_imgs_per_page = 4 if is_scanned_page else 2

                    for img_idx, img_obj in enumerate(page.images[:max_imgs_per_page]):
                        if visual_ops_used >= max_visual_ops or (time.monotonic() - ocr_started_at) >= max_ocr_seconds:
                            break
                        try:
                            img_data = img_obj.data
                            if not img_data or len(img_data) < 4096:
                                continue

                            pil_img = Image.open(io.BytesIO(img_data))
                            try:
                                is_dec, reason = self.preprocessor.is_decorative_or_ignorable(pil_img, img_data)
                                if is_dec:
                                    logger.debug(f"Skipping decorative PDF image on page {page_num}: {reason}")
                                    continue

                                img_hash = hashlib.sha256(img_data).hexdigest()
                                if img_hash in seen_image_hashes:
                                    logger.debug(f"Skipping duplicate PDF image on page {page_num} (hash={img_hash[:8]}).")
                                    continue
                                seen_image_hashes.add(img_hash)

                                visual_ops_used += 1
                                img_docs = self._extract_docs_from_pil(
                                    pil_img=pil_img,
                                    file_name=file_path.name,
                                    page_num=page_num,
                                    total_pages=total_pages,
                                    doc_type="scanned_page_vision" if is_scanned_page else "pdf_embedded_diagram",
                                    prompt_hint=f"PDF embedded image from {file_path.name}, Page {page_num}",
                                    image_index=img_idx + 1,
                                )
                                documents.extend(img_docs)
                                page_visual_docs_added += len(img_docs)
                            finally:
                                pil_img.close()
                        except Exception as e:
                            logger.warning(f"Could not analyze embedded image {img_idx + 1} on page {page_num}: {e}")

                # 3. Full-page rendering fallback (catches vector-outlined PDFs, inline images, or undecodable streams)
                within_ocr_budget = (
                    visual_ops_used < max_visual_ops
                    and (time.monotonic() - ocr_started_at) < max_ocr_seconds
                )
                if settings.ENABLE_IMAGE_ANALYSIS and is_scanned_page and page_visual_docs_added == 0 and within_ocr_budget:
                    try:
                        if pdfium_doc is None:
                            import pypdfium2 as pdfium
                            pdfium_doc = pdfium.PdfDocument(str(file_path))

                        logger.info(
                            f"Page {page_num} of '{file_path.name}' has no embedded text/images; "
                            "rendering full page for Vision/OCR extraction."
                        )
                        visual_ops_used += 1
                        rendered_docs = self._render_and_extract_page(
                            pdfium_doc=pdfium_doc,
                            page_index=index,
                            file_name=file_path.name,
                            total_pages=total_pages,
                        )
                        documents.extend(rendered_docs)
                        page_visual_docs_added += len(rendered_docs)
                    except Exception as e:
                        logger.warning(f"Full-page PDF render failed on page {page_num} of '{file_path.name}': {e}")

                # 4. Retain short text fragment if page rendering also produced nothing
                if is_scanned_page and page_visual_docs_added == 0 and text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file_path.name,
                                "file_name": file_path.name,
                                "page": page_num,
                                "total_pages": total_pages,
                                "file_type": ".pdf",
                                "doc_type": "pdf_page_text",
                                "extraction_method": "pypdf",
                            },
                        )
                    )
        finally:
            if pdfium_doc is not None and hasattr(pdfium_doc, "close"):
                try:
                    pdfium_doc.close()
                except Exception:
                    pass
            del reader
            gc.collect()

        if not documents:
            documents.append(
                Document(
                    page_content=f"[Scanned/Image-only PDF: No extractable embedded text found in '{file_path.name}']",
                    metadata={
                        "source": file_path.name,
                        "file_name": file_path.name,
                        "page": 1,
                        "total_pages": total_pages if total_pages else 1,
                        "file_type": ".pdf",
                        "doc_type": "empty_pdf",
                        "extraction_method": "none",
                    },
                )
            )

        logger.info(f"Extracted {len(documents)} document chunk(s) from '{file_path.name}'.")
        return documents
