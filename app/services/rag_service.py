from pathlib import Path
import threading

from app.core.config import settings
from app.core.constants import UPLOAD_FOLDER
from app.core.logger import get_logger
from app.core.security import safe_session_dir
from app.llm.chain import RAGChain
from app.llm.client import LLMClient
from app.retrieval.retriever import Retriever
from app.services.query_understanding import (
    EVALUATIVE_KEYWORDS,
    SUMMARY_KEYWORDS,
    build_search_query,
    classify_query_intent,
    detect_response_language,
    filter_substantive_history,
    get_language_instruction,
)
from app.vectorstore.pinecone import PineconeManager

logger = get_logger()


class RagService:

    def __init__(self):
        self.chain = RAGChain()
        self.retriever = Retriever()
        self.vectorstore = PineconeManager()
        self._thread_cache = threading.local()

    def _get_search_query(
        self,
        question: str,
        active_docs: list[str] | None = None,
        history: list[dict] | None = None,
    ) -> tuple[str, bool]:
        return build_search_query(question, active_docs=active_docs, history=history)

    def _check_relevance(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int = 5,
        session_id: str | None = None,
        history: list[dict] | None = None,
        retrieval_query: str | None = None,
    ):
        """
        Run a hybrid relevance check before invoking the full LLM chain.
        Evaluates dense similarity, BM25 sparse signals, document-overview /
        whole-detail intents, filename references, and conversation follow-ups.
        Returns (is_relevant, top_score, results).
        """
        base_dir = Path(UPLOAD_FOLDER)
        if session_id:
            try:
                upload_dir = safe_session_dir(base_dir, session_id)
            except ValueError:
                return False, 0.0, []
        else:
            upload_dir = base_dir

        active_docs = (
            [f.name for f in upload_dir.iterdir() if f.is_file() and not f.name.startswith(".")]
            if upload_dir.exists()
            else []
        )

        if not active_docs:
            logger.info("RagService: No active documents in knowledge base. Bypassing retrieval.")
            return False, 0.0, []

        clean_history = filter_substantive_history(history)
        eff_q = retrieval_query or question
        intent = classify_query_intent(eff_q, active_docs=active_docs, history=clean_history)
        is_summary = intent.is_overview
        search_query, is_broad_query = self._get_search_query(
            eff_q, active_docs=active_docs, history=clean_history
        )

        # 1. Check Dense candidates (fetch 2x top_k so RAGChain reuses pool with 0 duplicate Pinecone RPCs)
        pool_k = max(top_k * 2, 10)
        dense_results = self.retriever.retrieve_dense(
            query=search_query,
            k=pool_k,
            document_id=document_id,
            active_docs=active_docs,
            session_id=session_id,
        )

        # 2. Check BM25 candidates
        bm25_results = self.retriever.retrieve_bm25(
            query=search_query,
            k=pool_k,
            document_id=document_id,
            active_docs=active_docs,
            session_id=session_id,
        )

        if hasattr(self, "_thread_cache"):
            self._thread_cache.last_pool = (search_query, dense_results, bm25_results)

        corpus_fallback = []
        if not dense_results and not bm25_results and (
            intent.is_overview
            or intent.mentions_active_doc
            or intent.has_doc_signal
            or intent.is_candidate_eval
            or (intent.is_style_followup and bool(active_docs))
        ):
            overview_docs = self.retriever.get_corpus_overview_chunks(
                active_docs=active_docs,
                document_id=document_id,
                session_id=session_id,
                max_chunks=min(max(top_k, 5), 10),
            )
            corpus_fallback = [(doc, 0.5) for doc in overview_docs]

        top_dense_score = dense_results[0][1] if dense_results else 0.0
        top_bm25_score = bm25_results[0][1] if bm25_results else 0.0

        # Adaptive thresholding: Evaluative, Summary, Referential & Engineering queries use broader vocabulary
        effective_dense_threshold = (
            0.45 if is_summary else (0.50 if is_broad_query else settings.RAG_SIMILARITY_THRESHOLD)
        )
        effective_bm25_threshold = settings.BM25_SIMILARITY_THRESHOLD

        has_dense_match = top_dense_score >= effective_dense_threshold
        has_bm25_match = top_bm25_score >= effective_bm25_threshold
        has_any_chunks = bool(dense_results or bm25_results or corpus_fallback)

        # For summary/overview queries, active-filename mentions, candidate evaluations, or direct
        # document-referential analytical follow-ups (e.g. "According to the resume..."), pass grounded chunks to RAGChain.
        is_doc_meta_match = has_any_chunks and (
            is_summary
            or intent.mentions_active_doc
            or intent.has_doc_signal
            or intent.is_candidate_eval
        )

        is_relevant = has_dense_match or has_bm25_match or is_doc_meta_match
        top_score = top_dense_score if dense_results else (top_bm25_score if bm25_results else (0.5 if corpus_fallback else 0.0))

        logger.info(
            f"Relevance check: Dense top_score={top_dense_score:.4f} (threshold={effective_dense_threshold:.2f}, match={has_dense_match}), "
            f"BM25 top_score={top_bm25_score:.4f} (threshold={effective_bm25_threshold:.2f}, match={has_bm25_match}), "
            f"is_summary={is_summary}, doc_signal={intent.has_doc_signal} -> is_relevant={is_relevant}"
        )

        primary_results = (
            dense_results
            if (dense_results and has_dense_match)
            else (
                bm25_results
                if has_bm25_match
                else (dense_results or bm25_results or corpus_fallback)
            )
        )
        return is_relevant, top_score, primary_results

    def ask(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int = 5,
        history: list[dict] | None = None,
        mode: str = "hybrid",
        session_id: str | None = None,
        retrieval_query: str | None = None,
        native_language: str | None = None,
    ):
        rel_kwargs = {
            "document_id": document_id,
            "top_k": top_k,
            "session_id": session_id,
            "history": history,
        }
        if retrieval_query:
            rel_kwargs["retrieval_query"] = retrieval_query
        if hasattr(self, "_thread_cache"):
            self._thread_cache.last_pool = None
        is_relevant, top_score, results = self._check_relevance(question, **rel_kwargs)

        cached_pool = getattr(getattr(self, "_thread_cache", None), "last_pool", None)
        if hasattr(self, "_thread_cache"):
            self._thread_cache.last_pool = None

        if not is_relevant:
            return {
                "answer": None,
                "sources": [],
                "out_of_context": True,
                "similarity_score": top_score,
            }

        chain_kwargs = {
            "question": question,
            "document_id": document_id,
            "top_k": top_k,
            "history": history,
            "mode": mode,
            "session_id": session_id,
        }
        if retrieval_query:
            chain_kwargs["search_question"] = retrieval_query
        if native_language:
            chain_kwargs["native_language"] = native_language
        if cached_pool is not None:
            _, cached_dense, cached_bm25 = cached_pool
            chain_kwargs["precomputed_dense"] = cached_dense
            chain_kwargs["precomputed_bm25"] = cached_bm25
        response = self.chain.invoke(**chain_kwargs)

        sources = []
        for doc in response["documents"]:
            sources.append(
                {
                    "source": doc.metadata.get("source") or doc.metadata.get("file_name"),
                    "page": doc.metadata.get("page"),
                    "section": doc.metadata.get("section"),
                    "slide_number": doc.metadata.get("slide_number"),
                    "sheet_name": doc.metadata.get("sheet_name"),
                    "cell_anchor": doc.metadata.get("cell_anchor"),
                    "image_index": doc.metadata.get("image_index"),
                    "extraction_method": doc.metadata.get("extraction_method"),
                    "file_type": doc.metadata.get("file_type"),
                    "doc_type": doc.metadata.get("doc_type"),
                    "rrf_score": doc.metadata.get("rrf_score"),
                }
            )

        return {
            "answer": response["answer"],
            "sources": sources,
            "out_of_context": False,
            "similarity_score": top_score,
        }

    def answer_engineering_fallback(
        self,
        question: str,
        discipline: str = "general",
        history: list[dict] | None = None,
        native_language: str | None = None,
        english_query: str | None = None,
    ) -> dict:
        """
        Provides a concise, grounded engineering explanation when no documents match in the RAG store.
        Strictly follows user requirements:
        1. Specifies upfront that no documents were uploaded/found, answered from general engineering principles.
        2. Answers in a concise paragraph explaining the problem and key corrective measures.
        3. Asks user to upload relevant docs if they need a detailed/site-specific solution.
        """
        clean_history = filter_substantive_history(history)
        eff_q = english_query or question
        resp_lang = detect_response_language(question, history=clean_history)
        lang_inst = get_language_instruction(
            question,
            history=clean_history,
            native_language=native_language,
            english_query=eff_q,
        )
        history_snippet = ""
        if clean_history:
            recent = [
                f"{str(m.get('role', 'user')).capitalize()}: {str(m.get('content', ''))[:300]}"
                for m in clean_history[-2:]
                if m.get("content")
            ]
            if recent:
                history_snippet = "\nPrevious Conversation:\n" + "\n".join(recent) + "\n"

        is_issue = any(
            kw in eff_q.lower()
            for kw in [
                "why is", "why does", "heating", "failed", "failure", "crash",
                "error", "deadlock", "troubleshoot", "fix", "resolve", "slow",
                "overheating", "broken", "issue", "problem", "leak"
            ]
        )

        if is_issue:
            prompt = (
                f"You are an engineering specialist. In one short technical paragraph (3-4 sentences), "
                f"explain the engineering issue: '{question}'. "
                f"State the primary root cause and the immediate corrective measures to take. "
                f"Use bold for key terms. Do not include greetings or disclaimers."
            )
        else:
            prompt = (
                f"You are an engineering and technical specialist. In one short technical paragraph (3-4 sentences), "
                f"provide a direct, authoritative technical answer to: '{question}'. "
                f"Define the core concept, its foundational pillars, and primary engineering applications. "
                f"Use bold for key terms. Do not include greetings or disclaimers."
            )

        if history_snippet:
            prompt += history_snippet
        if native_language and resp_lang not in ("hinglish",):
            prompt += (
                f"\n\nStart with a 1-sentence note in {native_language} explaining that no uploaded document matched "
                f"and the answer comes from general engineering principles, then give the 3-4 sentence explanation "
                f"strictly in {native_language}."
            )
        if lang_inst:
            prompt += f"\n\n{lang_inst}"

        try:
            llm = LLMClient(temperature=0.2, max_tokens=2048).llm
            response = llm.invoke(prompt)
            content = getattr(response, "content", "")
            if not content:
                content = str(response)

            if resp_lang == "hinglish":
                answer = (
                    "ℹ️ **Note:** Uploaded knowledge base mein is query se related koi document nahi mila. "
                    "Ye answer general engineering principles ke base par diya gaya hai:\n\n"
                    f"{content.strip()}\n\n"
                    "📂 *Detailed ya equipment-specific solution ke liye sidebar se apna technical manual, datasheet, ya specification document upload kijiye.*"
                )
            elif native_language:
                answer = content.strip()
            else:
                answer = (
                    "ℹ️ **Note:** No relevant documents were found in the uploaded knowledge base for this query. "
                    "The following answer is provided from general engineering principles:\n\n"
                    f"{content.strip()}\n\n"
                    "📂 *For a detailed, component-specific, or manufacturer-compliant solution, "
                    "please upload the relevant equipment manual, datasheet, or specification document to the sidebar.*"
                )

            return {
                "answer": answer,
                "sources": [],
                "out_of_context": False,
                "fallback": True,
            }
        except Exception as e:
            logger.error(f"Error in engineering fallback generation: {e}")
            return {
                "answer": (
                    "ℹ️ **Note:** No relevant documents were found in the uploaded knowledge base for this query.\n\n"
                    "For this technical problem, inspect your physical hardware connections, thermal dissipation paths, "
                    "and operational limits. Please upload the relevant equipment manual or datasheet to receive a complete diagnosis."
                ),
                "sources": [],
            }
