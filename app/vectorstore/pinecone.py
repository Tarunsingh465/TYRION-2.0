import gc
import json
from pathlib import Path
import threading
from typing import Optional, Sequence
from uuid import uuid4

from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings
from app.core.logger import get_logger
from app.ingestion.embedder import Embedder

logger = get_logger()

# Known embedding model dimensions to eliminate startup probe calls
KNOWN_MODEL_DIMENSIONS: dict[str, int] = {
    "models/gemini-embedding-001": 3072,
    "gemini-embedding-001": 3072,
    "models/text-embedding-004": 768,
    "text-embedding-004": 768,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}

CACHE_FILE_PATH = Path("data/.pinecone_dimension_cache.json")


class PineconeManager:
    """
    Singleton manager for Pinecone vector store connections.
    Reuses connection across loader, retriever, and RAG services.
    Eliminates startup network probe overhead via verified dimension caching.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return

        logger.info("Initializing Pinecone singleton...")

        self.client = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index_name = settings.PINECONE_INDEX_NAME
        self.model_name = settings.EMBEDDING_MODEL

        self.embedding = Embedder().get_embedding_model()

        # Resolve model dimension without making external probe requests
        self.dimension = self._resolve_model_dimension()

        # Verify index existence and validate dimension match
        self._ensure_index()

        self.index = self.client.Index(self.index_name)

        self.vector_store = PineconeVectorStore(
            index=self.index,
            embedding=self.embedding,
        )

        self._initialized = True
        logger.success(f"Connected to Pinecone index '{self.index_name}' (dimension={self.dimension})")

    def _load_cache(self) -> dict:
        if CACHE_FILE_PATH.exists():
            try:
                return json.loads(CACHE_FILE_PATH.read_text(encoding="utf-8"))
            except Exception as e:
                logger.debug(f"Failed to read dimension cache: {e}")
        return {}

    def _save_cache(self, cache_data: dict) -> None:
        try:
            CACHE_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_FILE_PATH.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
        except Exception as e:
            logger.debug(f"Failed to save dimension cache: {e}")

    def _resolve_model_dimension(self) -> int:
        """
        Determines the output dimension of the configured embedding model without making
        network calls during application startup. Checks cache, configuration, and known models.
        """
        cache = self._load_cache()
        cached_model = cache.get("model_name")
        cached_dim = cache.get("model_dimension")

        if cached_model == self.model_name and cached_dim:
            logger.debug(f"Resolved embedding dimension from local cache: {cached_dim} ({self.model_name})")
            return int(cached_dim)

        if settings.EMBEDDING_DIMENSION:
            dim = int(settings.EMBEDDING_DIMENSION)
            logger.debug(f"Resolved embedding dimension from settings: {dim}")
            return dim

        if self.model_name in KNOWN_MODEL_DIMENSIONS:
            dim = KNOWN_MODEL_DIMENSIONS[self.model_name]
            logger.debug(f"Resolved embedding dimension from known mapping: {dim}")
            return dim

        # Fallback only for unmapped/unknown models: one-time probe and cache
        logger.warning(
            f"Model '{self.model_name}' not found in known dimension registry. "
            "Executing one-time probe to determine dimensionality..."
        )
        probe_vec = self.embedding.embed_query("dimension probe")
        dim = len(probe_vec)
        logger.info(f"One-time probe detected dimension={dim}. Caching configuration.")
        return dim

    def _ensure_index(self):
        """
        Ensures index exists and verifies dimension compatibility between model and index.
        Raises ValueError if dimensions mismatch.
        """
        cache = self._load_cache()
        cached_index = cache.get("index_name")
        cached_index_dim = cache.get("index_dimension")
        cached_model = cache.get("model_name")

        # Fast-path: If cache confirms index and model match, skip remote listing
        if (
            cached_index == self.index_name
            and cached_model == self.model_name
            and cached_index_dim == self.dimension
        ):
            logger.debug(
                f"Index '{self.index_name}' and model '{self.model_name}' dimension "
                f"compatibility verified from cache ({self.dimension}-dim)."
            )
            return

        # Check existing index metadata remotely
        indexes = self.client.list_indexes().names()

        if self.index_name in indexes:
            logger.info(f"Index '{self.index_name}' exists in Pinecone. Validating dimensions...")
            desc = self.client.describe_index(self.index_name)
            index_dim = int(desc.dimension)

            if index_dim != self.dimension:
                raise ValueError(
                    f"Dimension mismatch error: Embedding model '{self.model_name}' produces "
                    f"{self.dimension}-dimensional vectors, but Pinecone index '{self.index_name}' "
                    f"is configured for {index_dim}-dimensional vectors. "
                    f"Resolution: Update EMBEDDING_MODEL in .env or recreate index '{self.index_name}' "
                    f"with dimension={self.dimension}."
                )

            # Update cache with verified dimension
            self._save_cache(
                {
                    "model_name": self.model_name,
                    "model_dimension": self.dimension,
                    "index_name": self.index_name,
                    "index_dimension": index_dim,
                    "metric": str(desc.metric),
                }
            )
            logger.success(f"Verified dimension compatibility: {self.dimension} == {index_dim}")
            return

        # Index does not exist: create it with verified dimension
        logger.info(f"Creating index '{self.index_name}' (dimension={self.dimension})...")
        self.client.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",
            ),
        )
        self._save_cache(
            {
                "model_name": self.model_name,
                "model_dimension": self.dimension,
                "index_name": self.index_name,
                "index_dimension": self.dimension,
                "metric": "cosine",
            }
        )
        logger.success(f"Index '{self.index_name}' created.")

    @staticmethod
    def _sanitize_metadata(meta: dict) -> dict:
        """Drop None values and coerce unsupported metadata values so Pinecone never rejects a batch."""
        clean: dict = {}
        for k, v in (meta or {}).items():
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                clean[str(k)] = v
            elif isinstance(v, list):
                clean[str(k)] = [str(item) for item in v if item is not None]
            else:
                clean[str(k)] = str(v)
        return clean

    def add_documents(
        self,
        documents: Sequence[Document],
        ids: Optional[Sequence[str]] = None,
        embed_batch_size: int = 50,
        upsert_batch_size: int = 25,
    ) -> list[str]:
        if not documents:
            return []

        docs_list = list(documents)
        if ids is None:
            extracted_ids = [doc.metadata.get("chunk_id") for doc in docs_list]
            if all(extracted_ids):
                doc_ids = [str(i) for i in extracted_ids]
            else:
                doc_ids = [str(uuid4()) for _ in docs_list]
        else:
            doc_ids = [str(i) for i in ids]
            if len(doc_ids) != len(docs_list):
                raise ValueError(
                    f"Mismatch between documents ({len(docs_list)}) and ids ({len(doc_ids)})."
                )

        # Embed in batches of 50 (few Google API calls) and upsert in sub-batches of 25
        # so every Pinecone HTTP payload stays well under Pinecone's 2 MB request limit
        # and peak RAM stays flat on 512 MB containers.
        if hasattr(self, "index") and hasattr(self.index, "upsert") and hasattr(self, "embedding"):
            text_key = getattr(getattr(self, "vector_store", None), "_text_key", "text") or "text"
            namespace = getattr(getattr(self, "vector_store", None), "_namespace", None) or None
            upserted_ids: list[str] = []

            for start in range(0, len(docs_list), max(1, embed_batch_size)):
                batch_docs = docs_list[start : start + embed_batch_size]
                batch_ids = doc_ids[start : start + embed_batch_size]
                texts = [d.page_content for d in batch_docs]
                vectors = self.embedding.embed_documents(texts)

                payload = []
                for vec_id, vec_vals, doc in zip(batch_ids, vectors, batch_docs):
                    meta = self._sanitize_metadata(doc.metadata)
                    meta[text_key] = doc.page_content
                    payload.append({"id": vec_id, "values": vec_vals, "metadata": meta})

                for sub_start in range(0, len(payload), max(1, upsert_batch_size)):
                    sub_batch = payload[sub_start : sub_start + upsert_batch_size]
                    if namespace:
                        self.index.upsert(vectors=sub_batch, namespace=namespace)
                    else:
                        self.index.upsert(vectors=sub_batch)

                upserted_ids.extend(batch_ids)
                del vectors, payload
                if len(docs_list) > embed_batch_size:
                    gc.collect()

            return upserted_ids

        return self.vector_store.add_documents(docs_list, ids=doc_ids)

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: dict | None = None,
    ):
        return self.vector_store.similarity_search(
            query,
            k=k,
            filter=filter,
        )

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        filter: dict | None = None,
    ):
        return self.vector_store.similarity_search_with_score(
            query,
            k=k,
            filter=filter,
        )

    def get_retriever(self, k: int = 5):
        return self.vector_store.as_retriever(
            search_kwargs={"k": k}
        )

    def delete(self, ids: Sequence[str]):
        self.vector_store.delete(ids=list(ids))

    def delete_document_for_session(
        self,
        file_name: str,
        session_id: Optional[str] = None,
    ) -> None:
        """Delete vectors for a single filename, strictly scoped to session_id when provided."""
        safe_name = Path(file_name).name
        if session_id:
            self.index.delete(
                filter={
                    "$and": [
                        {"session_id": {"$eq": session_id}},
                        {"file_name": {"$eq": safe_name}},
                    ]
                }
            )
            self.index.delete(
                filter={
                    "$and": [
                        {"session_id": {"$eq": session_id}},
                        {"source": {"$eq": safe_name}},
                    ]
                }
            )
        else:
            self.index.delete(filter={"file_name": {"$eq": safe_name}})
            self.index.delete(filter={"source": {"$eq": safe_name}})

    def delete_by_session(self, session_id: str) -> None:
        """Delete all Pinecone vectors belonging to a specific session."""
        if not session_id:
            return
        self.index.delete(filter={"session_id": {"$eq": session_id}})

    def delete_expired(self, before_epoch: int) -> None:
        """Delete all Pinecone vectors whose expires_at timestamp is earlier than before_epoch."""
        self.index.delete(filter={"expires_at": {"$lt": int(before_epoch)}})

    def get_index_stats(self) -> dict:
        """Return Pinecone index total vector count and per-namespace counts."""
        stats = self.index.describe_index_stats()
        raw_namespaces = getattr(stats, "namespaces", None)
        if raw_namespaces is None and isinstance(stats, dict):
            raw_namespaces = stats.get("namespaces", {})

        ns_counts: dict[str, int] = {}
        if raw_namespaces:
            for ns_name, ns_info in raw_namespaces.items():
                vec_count = getattr(ns_info, "vector_count", None)
                if vec_count is None and isinstance(ns_info, dict):
                    vec_count = ns_info.get("vector_count", 0)
                ns_counts[str(ns_name)] = int(vec_count or 0)

        total_count = getattr(stats, "total_vector_count", None)
        if total_count is None and isinstance(stats, dict):
            total_count = stats.get("total_vector_count", 0)

        return {
            "index_name": self.index_name,
            "total_vector_count": int(total_count or 0),
            "namespaces": ns_counts,
        }

    def wipe_all_vectors(self) -> dict:
        """
        Delete EVERY indexed vector across all namespaces in the Pinecone index.
        """
        stats_before = self.get_index_stats()
        cleared_namespaces: list[str] = []

        target_namespaces = list(stats_before["namespaces"].keys()) or [""]
        for ns in target_namespaces:
            try:
                if ns:
                    self.index.delete(delete_all=True, namespace=ns)
                else:
                    self.index.delete(delete_all=True)
                cleared_namespaces.append(ns or "(default)")
            except Exception as e:
                if "404" in str(e) or "namespace not found" in str(e).lower():
                    logger.debug(f"Namespace '{ns}' already empty during Pinecone wipe.")
                else:
                    raise

        logger.warning(
            f"Admin wiped all Pinecone vectors from index '{self.index_name}' "
            f"(previous total={stats_before['total_vector_count']}, namespaces={cleared_namespaces})."
        )
        return {
            "index_name": self.index_name,
            "deleted_vector_count": stats_before["total_vector_count"],
            "cleared_namespaces": cleared_namespaces,
        }

    def delete_all(self):
        self.wipe_all_vectors()
