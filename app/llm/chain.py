from langchain_core.output_parsers import StrOutputParser

from app.core.prompts import RAG_PROMPT
from app.llm.client import LLMClient
from app.retrieval.retriever import Retriever
from app.services.query_understanding import (
    EVALUATIVE_KEYWORDS,
    build_search_query,
    classify_query_intent,
    filter_substantive_history,
    get_language_instruction,
)


def _format_context_with_provenance(docs) -> str:
    """Format retrieved chunks with source filename, page/slide/sheet, and section headers."""
    blocks = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        src = meta.get("file_name") or meta.get("source") or "Document"
        header_parts = [f"Source: {src}"]
        if meta.get("page"):
            header_parts.append(f"Page {meta['page']}")
        elif meta.get("slide_number"):
            header_parts.append(f"Slide {meta['slide_number']}")
        if meta.get("sheet_name"):
            header_parts.append(f"Sheet: {meta['sheet_name']}")
        if meta.get("section"):
            header_parts.append(f"Section: {meta['section']}")
        blocks.append(f"[{' | '.join(header_parts)}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


class RAGChain:

    def __init__(self):
        self.retriever = Retriever()
        llm = LLMClient().llm

        self.chain = (
            RAG_PROMPT
            | llm
            | StrOutputParser()
        )

    def invoke(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int = 4,
        history: list[dict] | None = None,
        mode: str = "hybrid",
        session_id: str | None = None,
        search_question: str | None = None,
        native_language: str | None = None,
        precomputed_dense: list | None = None,
        precomputed_bm25: list | None = None,
    ):
        active_docs = self.retriever._get_active_documents(session_id=session_id)
        clean_history = filter_substantive_history(history)
        eff_q = search_question or question
        intent = classify_query_intent(eff_q, active_docs=active_docs, history=clean_history)
        search_query, _ = build_search_query(eff_q, active_docs=active_docs, history=clean_history)

        extra_pool_kwargs = {}
        if precomputed_dense is not None:
            extra_pool_kwargs["precomputed_dense"] = precomputed_dense
        if precomputed_bm25 is not None:
            extra_pool_kwargs["precomputed_bm25"] = precomputed_bm25

        use_overview = (
            mode == "hybrid"
            and document_id is None
            and (intent.is_overview or intent.has_doc_signal or intent.is_evaluative or intent.is_style_followup)
        )
        if use_overview:
            overview_limit = max(top_k, 12) if intent.is_overview else max(top_k, 8)
            docs = self.retriever.retrieve_overview(
                query=search_query,
                document_id=document_id,
                k=overview_limit,
                mode=mode,
                session_id=session_id,
                max_chunks=overview_limit,
                **extra_pool_kwargs,
            )
        else:
            docs = self.retriever.retrieve(
                query=search_query,
                document_id=document_id,
                k=top_k,
                mode=mode,
                session_id=session_id,
                **extra_pool_kwargs,
            )

        context = _format_context_with_provenance(docs)

        # Format recent substantive conversation turns cleanly for multi-turn follow-up understanding
        chat_history = "None."
        if clean_history:
            history_lines = []
            for msg in clean_history[-6:]:
                role = str(msg.get("role", "User")).capitalize()
                content = str(msg.get("content", "")).strip()
                if content:
                    compact = content[:600] + "..." if len(content) > 600 else content
                    history_lines.append(f"{role}: {compact}")
            if history_lines:
                chat_history = "\n".join(history_lines)

        language_instruction = get_language_instruction(
            question,
            history=clean_history,
            native_language=native_language,
            english_query=eff_q,
        )
        answer = self.chain.invoke(
            {
                "context": context,
                "chat_history": chat_history,
                "question": question,
                "language_instruction": language_instruction,
            }
        )

        return {
            "answer": answer,
            "documents": docs,
        }
