"""Regression tests for upload streaming, batching, limits, concurrency, and extractor safety."""

import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from PIL import Image

from app.core.config import settings
from app.core.constants import (
    MAX_CHUNKS_PER_UPLOAD,
    MAX_FILE_SIZE_MB,
    MAX_PDF_PAGES,
    MAX_TABULAR_ROWS,
    MAX_TOTAL_UPLOAD_MB,
    UploadLimitError,
)
from app.ingestion.extractors.office_extractor import OfficeExtractor
from app.ingestion.extractors.pdf_extractor import PdfExtractor
from app.ingestion.extractors.tabular_extractor import TabularExtractor
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.bm25 import BM25Index, BM25Manager
from app.services.ingest_service import IngestService
from app.vectorstore.pinecone import PineconeManager
from app.vision.preprocessor import ImagePreprocessor


class _FakeUploadFile:
    """Minimal async UploadFile stub tracking chunked reads."""

    def __init__(self, filename: str, data: bytes):
        self.filename = filename
        self._buf = io.BytesIO(data)
        self.read_sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return self._buf.read(size)


class TestUploadResilience(unittest.IsolatedAsyncioTestCase):
    async def test_ingest_streams_chunks_and_enforces_batch_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = IngestService.__new__(IngestService)
            svc.pipeline = MagicMock()
            svc.session_service = MagicMock()

            # Single file streamed in 1 MB chunks, rejected > MAX_FILE_SIZE_MB
            oversized = _FakeUploadFile("huge.txt", b"a" * ((MAX_FILE_SIZE_MB + 1) * 1024 * 1024))
            with patch("app.services.ingest_service.UPLOAD_FOLDER", tmp), \
                 patch.object(svc, "list_documents", return_value=[]):
                with self.assertRaises(Exception) as ctx:
                    await svc.ingest_documents([oversized])
                self.assertEqual(getattr(ctx.exception, "status_code", None), 413)
                self.assertTrue(all(s == 1024 * 1024 for s in oversized.read_sizes))
                self.assertEqual([p.name for p in Path(tmp).iterdir()], [])

            # Batch of two files individually valid but exceeding MAX_TOTAL_UPLOAD_MB
            half_plus = int((MAX_TOTAL_UPLOAD_MB / 2 + 1) * 1024 * 1024)
            f1 = _FakeUploadFile("part1.txt", b"a" * half_plus)
            f2 = _FakeUploadFile("part2.txt", b"b" * half_plus)
            with patch("app.services.ingest_service.UPLOAD_FOLDER", tmp), \
                 patch.object(svc, "list_documents", return_value=[]):
                with self.assertRaises(Exception) as ctx:
                    await svc.ingest_documents([f1, f2])
                self.assertEqual(getattr(ctx.exception, "status_code", None), 413)
                self.assertEqual([p.name for p in Path(tmp).iterdir()], [])


class TestBatchingAndLimits(unittest.TestCase):
    def test_pinecone_batches_embeddings_and_upserts_and_sanitizes_metadata(self):
        pm = PineconeManager.__new__(PineconeManager)
        embed_batch_sizes: list[int] = []
        upsert_batch_sizes: list[int] = []
        captured_metas: list[dict] = []

        pm.embedding = MagicMock()
        pm.embedding.embed_documents.side_effect = lambda texts: (
            embed_batch_sizes.append(len(texts)) or [[0.1, 0.2, 0.3] for _ in texts]
        )
        pm.index = MagicMock()
        pm.index.upsert.side_effect = lambda vectors, **kwargs: (
            upsert_batch_sizes.append(len(vectors))
            or captured_metas.extend(v["metadata"] for v in vectors)
        )
        pm.vector_store = MagicMock()
        pm.vector_store._text_key = "text"
        pm.vector_store._namespace = None

        docs = [
            Document(
                page_content=f"chunk {i}",
                metadata={
                    "chunk_id": f"cid_{i}",
                    "page": i + 1,
                    "nullable_field": None,
                    "labels": ["a", None, 42],
                },
            )
            for i in range(65)
        ]

        ids = pm.add_documents(docs)
        self.assertEqual(len(ids), 65)
        self.assertEqual(embed_batch_sizes, [50, 15])
        self.assertEqual(upsert_batch_sizes, [25, 25, 15])
        self.assertNotIn("nullable_field", captured_metas[0])
        self.assertEqual(captured_metas[0]["labels"], ["a", "42"])
        self.assertEqual(captured_metas[0]["text"], "chunk 0")

    def test_pipeline_validates_chunk_cap_before_deleting_old_vectors(self):
        pipe = IngestionPipeline.__new__(IngestionPipeline)
        pipe.chunk_strategy = "medium"
        pipe.loader = MagicMock()
        pipe.loader.load.return_value = [Document(page_content="x" * 2000, metadata={"source": "big.pdf"})]
        pipe.splitter = MagicMock()
        pipe.splitter.split.return_value = [
            Document(page_content="c", metadata={"chunk_id": f"id_{i}", "document_id": "d1"})
            for i in range(MAX_CHUNKS_PER_UPLOAD + 1)
        ]
        pipe.vector_store = MagicMock()
        pipe.bm25_index = MagicMock()
        pipe.bm25_manager = MagicMock()

        with self.assertRaises(UploadLimitError):
            pipe.ingest("big.pdf", cleanup_existing=True)

        pipe.vector_store.delete_document_for_session.assert_not_called()
        pipe.bm25_index.remove_document_by_filename.assert_not_called()
        pipe.vector_store.add_documents.assert_not_called()

    def test_pdf_extractor_rejects_excessive_page_count_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "huge.pdf"
            pdf_path.write_bytes(b"%PDF-1.4")

            fake_reader = MagicMock()
            fake_reader.is_encrypted = False
            fake_reader.pages = [object()] * (MAX_PDF_PAGES + 1)

            ext = PdfExtractor.__new__(PdfExtractor)
            ext.cleaner = MagicMock()
            ext.preprocessor = MagicMock()
            ext.vision_client = MagicMock()

            with patch("app.ingestion.extractors.pdf_extractor.pypdf.PdfReader", return_value=fake_reader):
                with self.assertRaises(UploadLimitError):
                    ext.extract(pdf_path)

    def test_tabular_extractor_row_limit_and_excel_sheet_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "huge.csv"
            lines = ["col1,col2"] + [f"r{i},v{i}" for i in range(MAX_TABULAR_ROWS + 5)]
            csv_path.write_text("\n".join(lines), encoding="utf-8")

            ext = TabularExtractor.__new__(TabularExtractor)
            ext.rows_per_chunk = 35
            ext.preprocessor = MagicMock()
            ext.vision_client = MagicMock()

            with self.assertRaises(UploadLimitError):
                ext.extract(csv_path)

            # Valid Excel workbook should close cleanly and log sheet count without touching closed ExcelFile
            import pandas as pd

            xlsx_path = Path(tmp) / "small.xlsx"
            with pd.ExcelWriter(xlsx_path) as writer:
                pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_excel(writer, sheet_name="S1", index=False)

            with patch.object(settings, "ALLOW_CLOUD_VISION_PROCESSING", False):
                docs = ext.extract(xlsx_path)
            self.assertEqual(len(docs), 1)
            self.assertIn("S1", docs[0].metadata["sheet_name"])

    def test_office_pptx_skips_ocr_on_text_slides_in_local_mode(self):
        from pptx import Presentation

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "slide_img.png"
            Image.new("RGB", (300, 300), (120, 40, 200)).save(img_path, format="PNG")

            pptx_path = Path(tmp) / "deck.pptx"
            prs = Presentation()
            for i in range(5):
                slide = prs.slides.add_slide(prs.slide_layouts[5])
                slide.shapes.title.text = f"Slide {i + 1}: Industrial Turbine Operating Specification and Thermal Analysis"
                slide.shapes.add_picture(str(img_path), 100000, 1000000)
            prs.save(pptx_path)

            ext = OfficeExtractor.__new__(OfficeExtractor)
            ext.preprocessor = ImagePreprocessor()
            ext.vision_client = MagicMock()

            with patch.object(settings, "ALLOW_CLOUD_VISION_PROCESSING", False), \
                 patch.object(settings, "ENABLE_IMAGE_ANALYSIS", True):
                docs = ext.extract(pptx_path)

            self.assertEqual(len(docs), 5)
            ext.vision_client.analyze_image.assert_not_called()

    def test_preprocessor_rejects_oversized_pixel_image_before_stat(self):
        fake_img = MagicMock()
        fake_img.size = (20000, 20000)
        with patch("app.vision.preprocessor.ImageStat.Stat") as mock_stat:
            is_dec, reason = ImagePreprocessor.is_decorative_or_ignorable(fake_img)
        self.assertTrue(is_dec)
        self.assertIn("pixel limit", reason)
        mock_stat.assert_not_called()

    def test_bm25_atomic_save_thread_safety_and_lru_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "test_idx.json"
            idx = BM25Index(storage_path=idx_path)

            errors: list[Exception] = []

            def writer():
                try:
                    for i in range(25):
                        idx.add_documents([
                            Document(
                                page_content=f"turbine vibration fault code {i}",
                                metadata={"chunk_id": f"c_{i}", "file_name": "a.md"},
                            )
                        ])
                except Exception as e:
                    errors.append(e)

            def reader():
                try:
                    for _ in range(40):
                        idx.search("turbine vibration", top_k=5)
                except Exception as e:
                    errors.append(e)

            t1 = threading.Thread(target=writer)
            t2 = threading.Thread(target=reader)
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            self.assertEqual(errors, [])
            self.assertTrue(idx_path.exists())
            self.assertFalse(idx_path.with_suffix(".json.tmp").exists())

            # Verify bounded LRU cache in BM25Manager preserves disk files
            mgr = BM25Manager()
            with patch("app.retrieval.bm25.BM25_FOLDER", tmp):
                for i in range(mgr._MAX_CACHED_SESSIONS + 5):
                    sid = f"{i:08x}-0000-0000-0000-000000000000"
                    mgr.get_index(sid)
                self.assertLessEqual(len(mgr._indexes), mgr._MAX_CACHED_SESSIONS)
                # Clean up manager entries added by this test
                with mgr._map_lock:
                    for i in range(mgr._MAX_CACHED_SESSIONS + 5):
                        mgr._indexes.pop(f"{i:08x}-0000-0000-0000-000000000000", None)


if __name__ == "__main__":
    unittest.main()
