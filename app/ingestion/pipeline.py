import gc
from pathlib import Path
from typing import List, Optional, Union
from uuid import uuid4

from app.core.constants import MAX_CHUNKS_PER_UPLOAD, UploadLimitError
from app.core.engineering import classify_engineering_domain
from app.core.logger import get_logger
from app.ingestion.loader import DocumentLoader
from app.ingestion.splitter import ChunkStrategy, DocumentSplitter
from app.retrieval.bm25 import BM25Index, BM25Manager
from app.vectorstore.pinecone import PineconeManager

logger = get_logger()


class IngestionPipeline:
    """
    Unified Ingestion Pipeline.
    
    Orchestrates:
    1. Multi-format structured document extraction (PDF, DOCX, PPTX, XLSX, CSV, TXT, MD).
    2. Engineering domain classification.
    3. Configurable character-bounded chunking (small=500, medium=1000, large=1500 chars).
    4. Dual indexing: Dense vector embedding into Pinecone and sparse indexing into BM25.
    """

    def __init__(self, chunk_strategy: Optional[ChunkStrategy] = None):
        self.loader = DocumentLoader()
        self.chunk_strategy = chunk_strategy or "medium"
        self.splitter = DocumentSplitter(strategy=self.chunk_strategy)
        self.vector_store = PineconeManager()
        self.bm25_index = BM25Index()
        self.bm25_manager = BM25Manager()

    def ingest(
        self,
        file_paths: Union[str, Path, List[Union[str, Path]]],
        chunk_strategy: Optional[ChunkStrategy] = None,
        session_id: Optional[str] = None,
        expires_at_epoch: Optional[int] = None,
        cleanup_existing: bool = True,
    ):
        if not isinstance(file_paths, list):
            file_paths = [file_paths]

        if chunk_strategy and chunk_strategy != self.chunk_strategy:
            splitter = DocumentSplitter(strategy=chunk_strategy)
            effective_strategy = chunk_strategy
        else:
            splitter = self.splitter
            effective_strategy = self.chunk_strategy

        bm25_idx = self.bm25_manager.get_index(session_id) if session_id else self.bm25_index

        all_documents = []
        processed_files = []
        document_ids = []
        disciplines_detected = []
        document_records = []

        logger.info(
            f"Starting ingestion of {len(file_paths)} file(s) with chunk_strategy='{effective_strategy}'"
            + (f" (session={session_id[:8]}...)" if session_id else "")
            + "."
        )

        for file_path in file_paths:
            file_path = Path(file_path)

            logger.info(f"Processing '{file_path.name}'")

            document_id = str(uuid4())
            documents = self.loader.load(file_path)

            # Analyze document for engineering domain & document type
            sample_content = " ".join(doc.page_content for doc in documents[:5])
            classification = classify_engineering_domain(sample_content, filename=file_path.name)
            disciplines_detected.append(classification["discipline_name"])
            logger.info(
                f"Classified '{file_path.name}' -> Discipline: {classification['discipline_name']} "
                f"({classification['discipline']}), DocType: {classification['doc_type']}"
            )

            # Attach metadata BEFORE splitting
            for document in documents:
                meta_update = {
                    "document_id": document_id,
                    "file_name": file_path.name,
                    "file_type": file_path.suffix.lower(),
                    "discipline": classification["discipline"],
                    "discipline_name": classification["discipline_name"],
                    "doc_type": classification["doc_type"],
                    "is_engineering": str(classification["is_engineering"]),
                }
                if session_id:
                    meta_update["session_id"] = session_id
                if expires_at_epoch is not None:
                    meta_update["expires_at"] = int(expires_at_epoch)
                document.metadata.update(meta_update)

            all_documents.extend(documents)
            processed_files.append(file_path.name)
            document_ids.append(document_id)
            document_records.append(
                {
                    "file_name": file_path.name,
                    "file_type": file_path.suffix.lower(),
                    "doc_type": classification["doc_type"],
                    "discipline": classification["discipline"],
                    "document_id": document_id,
                }
            )

            logger.info(f"Assigned document_id={document_id} to '{file_path.name}'")

        # Split documents into chunks and enforce safe chunk budget BEFORE touching Pinecone/BM25
        chunks = splitter.split(all_documents, session_id=session_id)
        if len(chunks) > MAX_CHUNKS_PER_UPLOAD:
            raise UploadLimitError(
                f"Document produced {len(chunks)} chunks (max {MAX_CHUNKS_PER_UPLOAD} per upload) "
                "to prevent server timeouts and memory exhaustion. Please upload a shorter section or fewer pages."
            )

        chunk_counts_by_doc: dict[str, int] = {}
        for chunk in chunks:
            did = str(chunk.metadata.get("document_id", ""))
            chunk_counts_by_doc[did] = chunk_counts_by_doc.get(did, 0) + 1
        for rec in document_records:
            rec["chunk_count"] = chunk_counts_by_doc.get(rec["document_id"], 0)

        # Clean previous vectors & BM25 entries ONLY after new files loaded, split, and passed validation
        # so a corrupt/oversized re-upload never destroys existing indexed content.
        if cleanup_existing:
            for fname in processed_files:
                try:
                    self.vector_store.delete_document_for_session(fname, session_id=session_id)
                    logger.info(f"Cleared previous vectors for '{fname}' from Pinecone.")
                except Exception as e:
                    logger.debug(f"Previous vector cleanup notice for '{fname}': {e}")

                try:
                    removed_bm25 = bm25_idx.remove_document_by_filename(fname)
                    if removed_bm25 > 0:
                        logger.info(f"Cleared {removed_bm25} stale BM25 chunk(s) for '{fname}'.")
                except Exception as e:
                    logger.debug(f"Previous BM25 cleanup notice for '{fname}': {e}")

        # Index into Pinecone (Dense)
        ids = self.vector_store.add_documents(chunks)

        # Index into BM25 (Sparse)
        bm25_count = bm25_idx.add_documents(chunks)

        logger.success(
            f"Ingestion completed. Files={len(processed_files)} "
            f"Documents={len(all_documents)} Chunks={len(chunks)} "
            f"(Dense vectors={len(ids)}, BM25 chunks={bm25_count})"
        )

        docs_count = len(all_documents)
        chunks_count = len(chunks)
        del all_documents, chunks
        gc.collect()

        return {
            "files": processed_files,
            "documents": docs_count,
            "chunks": chunks_count,
            "vector_ids": ids,
            "document_ids": document_ids,
            "document_records": document_records,
            "chunk_strategy": effective_strategy,
            "disciplines": list(dict.fromkeys(disciplines_detected)),
        }
