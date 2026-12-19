from pathlib import Path
from typing import Optional

from app.core.constants import UPLOAD_FOLDER
from app.core.engineering import is_engineering_query
from app.core.logger import get_logger
from app.core.security import safe_session_dir
from app.services.conversational_engine import (
    looks_like_external_factual_query,
    match_conversational_intent,
    match_post_retrieval_tone,
)
from app.services.greeting_service import GreetingService
from app.services.query_understanding import (
    UNUNDERSTOOD_GUARDRAIL_MESSAGE,
    detect_prompt_injection,
    detect_response_language,
    filter_substantive_history,
    is_pure_style_followup,
    is_unintelligible_query,
    is_ununderstood_guardrail_response,
    needs_multilingual_translation,
    translate_and_understand_query,
)
from app.services.rag_service import RagService
from app.services.session_service import SessionService
from app.services.supervisor_service import SupervisorService

logger = get_logger()


def get_active_documents(session_id: Optional[str] = None) -> list[str]:
    """Return active document filenames scoped strictly to session_id when provided."""
    base_dir = Path(UPLOAD_FOLDER)
    if session_id:
        try:
            upload_dir = safe_session_dir(base_dir, session_id)
        except ValueError:
            return []
    else:
        upload_dir = base_dir

    if not upload_dir.exists():
        return []
    return [f.name for f in upload_dir.iterdir() if f.is_file() and not f.name.startswith(".")]


def _is_full_abstention_response(answer: str) -> bool:
    """
    Return True only when the LLM genuinely abstained from the entire query as out-of-context.
    Preserves rich multi-point answers, partial caveats, AND honest negative-finding answers
    (e.g. "Statistics and probability are not mentioned in the resume; he only shows Web Dev skills.").
    """
    text = (answer or "").strip()
    if not text:
        return True
    low = text.lower()
    if "###" in text or "\n- " in text or "\n* " in text or "**" in text:
        return False

    analysis_cues = (
        "however", "instead", "although", "while ", "whereas", "but ", "verdict",
        "resume", "candidate", "skills", "experience", "projects", "best-fit", "best fit",
        "lekin", "halanki", "jabki", "magar", "isme", "isk", "role",
    )
    if len(text) >= 180 or any(cue in low for cue in analysis_cues):
        return False

    if low.startswith((
        "i couldn't find information about that",
        "i could not find information about that",
        "the provided documents do not contain information",
        "i cannot find information about that",
        "i can't find information about that",
        "is document mein iske baare mein koi jaankari nahi",
        "diye gaye documents mein iske baare mein koi jaankari nahi",
        "is topic ke baare mein diye gaye documents mein",
    )):
        return True

    not_found_triggers = [
        "couldn't find",
        "could not find",
        "cannot be found",
        "can't be found",
        "not found in the provided",
        "no information about",
        "does not contain information",
        "doesn't contain information",
        "koi jaankari nahi di gayi",
        "documents mein nahi mila",
        "documents mein nahi hai",
    ]
    return any(trigger in low for trigger in not_found_triggers)


class ChatService:

    def __init__(self):
        self.supervisor = SupervisorService()
        self.greeting_service = GreetingService()
        self.rag_service = RagService()
        self.session_service = SessionService()

        logger.info("Chat service initialized.")

    def _log_if_session(
        self,
        session_id: Optional[str],
        client_ip: Optional[str],
        question: str,
        result: dict,
        route: str,
    ) -> dict:
        if session_id:
            svc = getattr(self, "session_service", None) or SessionService()
            svc.log_query(
                session_id=session_id,
                ip_address=client_ip or "unknown",
                question=question,
                answer=result.get("answer"),
                sources=result.get("sources"),
                route=route,
            )
        return result

    def _call_check_relevance(
        self,
        question: str,
        document_id: str | None,
        top_k: int,
        session_id: str | None,
        history: list[dict] | None = None,
        retrieval_query: str | None = None,
    ):
        kwargs = {
            "question": question,
            "document_id": document_id,
            "top_k": top_k,
        }
        if session_id is not None:
            kwargs["session_id"] = session_id
        if history:
            kwargs["history"] = history
        if retrieval_query:
            kwargs["retrieval_query"] = retrieval_query
        return self.rag_service._check_relevance(**kwargs)

    def _call_engineering_fallback(
        self,
        question: str,
        discipline: str,
        history: list[dict] | None = None,
        native_language: str | None = None,
        english_query: str | None = None,
    ) -> dict:
        kwargs: dict = {"discipline": discipline}
        if history:
            kwargs["history"] = history
        if native_language:
            kwargs["native_language"] = native_language
        if english_query:
            kwargs["english_query"] = english_query
        return self.rag_service.answer_engineering_fallback(question, **kwargs)

    def _call_rag_ask(
        self,
        question: str,
        document_id: str | None,
        top_k: int,
        history: list[dict] | None,
        retrieval_mode: str,
        session_id: str | None,
        retrieval_query: str | None = None,
        native_language: str | None = None,
    ):
        kwargs: dict = {
            "question": question,
            "document_id": document_id,
            "top_k": top_k,
            "history": history,
            "mode": retrieval_mode,
        }
        if session_id is not None:
            kwargs["session_id"] = session_id
        if retrieval_query:
            kwargs["retrieval_query"] = retrieval_query
        if native_language:
            kwargs["native_language"] = native_language
        return self.rag_service.ask(**kwargs)

    def _try_conversational_fallback(
        self,
        question: str,
        history: list[dict] | None,
        session_id: Optional[str],
        client_ip: Optional[str],
    ) -> Optional[dict]:
        """
        Handle casual conversation, praise/appreciation, or user frustration AFTER document
        retrieval finds nothing relevant. Runs zero-token tone rules first, skips obvious
        external factual trivia at zero cost, and only falls back to a tiny capped LLM check
        (<=90 tokens) for unseen social/emotional phrasing.
        """
        tone_match = match_post_retrieval_tone(question)
        if tone_match:
            logger.info(
                f"Post-retrieval zero-token tone matched ({tone_match['id']}, tone={tone_match['tone']})."
            )
            return self._log_if_session(
                session_id,
                client_ip,
                question,
                {"answer": tone_match["response"], "sources": []},
                route=f"conversational_{tone_match['tone']}",
            )

        if looks_like_external_factual_query(question):
            return None

        llm_tone = self.greeting_service.classify_and_reply_conversational(
            question,
            history=history,
        )
        if llm_tone:
            logger.info(
                f"Post-retrieval low-token tone classifier matched (tone={llm_tone['tone']})."
            )
            return self._log_if_session(
                session_id,
                client_ip,
                question,
                {"answer": llm_tone["answer"], "sources": []},
                route=f"conversational_{llm_tone['tone']}",
            )

        return None

    def chat(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int = 5,
        history: list[dict] | None = None,
        retrieval_mode: str = "hybrid",
        session_id: str | None = None,
        client_ip: str | None = None,
    ):
        try:
            active_docs = (
                get_active_documents(session_id=session_id)
                if session_id is not None
                else get_active_documents()
            )
            has_documents = bool(active_docs)

            # 0. Guardrail check precedes conversational shortcuts so injections never pass
            if detect_prompt_injection(question):
                return self._log_if_session(
                    session_id,
                    client_ip,
                    question,
                    {
                        "answer": (
                            "I can't help with that request. "
                            "I can help with questions related "
                            "to the provided documents."
                        ),
                        "sources": [],
                    },
                    route="guardrail",
                )

            # 0b. Deterministic unintelligible / gibberish query guardrail (0 API calls)
            if is_unintelligible_query(question):
                logger.info("Unintelligible query caught by deterministic Tarun guardrail.")
                return self._log_if_session(
                    session_id,
                    client_ip,
                    question,
                    {
                        "answer": UNUNDERSTOOD_GUARDRAIL_MESSAGE,
                        "sources": [],
                        "out_of_context": True,
                    },
                    route="guardrail_language",
                )

            # 1. Zero-API conversational interceptor
            intent_match = match_conversational_intent(question, has_documents=has_documents)
            if intent_match:
                logger.info(
                    f"Zero-API intent matched ({intent_match['id']}) in <0.5ms. "
                    f"Returning local response with 0 external API calls."
                )
                return self._log_if_session(
                    session_id,
                    client_ip,
                    question,
                    {
                        "answer": intent_match["response"],
                        "sources": [],
                    },
                    route="zero_api",
                )

            # 1b. Multilingual query understanding + Tarun non-hallucination guardrail
            effective_q = question
            native_lang: Optional[str] = None
            if needs_multilingual_translation(question):
                ml = translate_and_understand_query(question)
                if not ml.understood:
                    logger.info(
                        f"Multilingual query not understood cleanly ({ml.detected_language}); returning Tarun guardrail."
                    )
                    return self._log_if_session(
                        session_id,
                        client_ip,
                        question,
                        {
                            "answer": UNUNDERSTOOD_GUARDRAIL_MESSAGE,
                            "sources": [],
                            "out_of_context": True,
                        },
                        route="guardrail_language",
                    )
                effective_q = ml.english_query or question
                if ml.detected_language:
                    dl_low = ml.detected_language.lower()
                    if dl_low == "hinglish":
                        native_lang = "Hinglish"
                    elif ml.is_native_non_english and dl_low != "english":
                        native_lang = ml.detected_language
                if detect_prompt_injection(effective_q):
                    return self._log_if_session(
                        session_id,
                        client_ip,
                        question,
                        {
                            "answer": (
                                "I can't help with that request. "
                                "I can help with questions related "
                                "to the provided documents."
                            ),
                            "sources": [],
                        },
                        route="guardrail",
                    )

            retrieval_q = effective_q if effective_q != question else None
            decision = self.supervisor.route(effective_q, has_documents=has_documents)

            logger.info(
                f"Processing route: {decision.route} for query: {question!r} "
                f"(active_documents={len(active_docs)})"
            )

            if decision.route == "greeting":
                return self._log_if_session(
                    session_id,
                    client_ip,
                    question,
                    self.greeting_service.reply(question),
                    route="greeting",
                )

            if decision.route == "guardrail":
                return self._log_if_session(
                    session_id,
                    client_ip,
                    question,
                    {
                        "answer": (
                            "I can't help with that request. "
                            "I can help with questions related "
                            "to the provided documents."
                        ),
                        "sources": [],
                    },
                    route="guardrail",
                )

            # If NO documents are currently uploaded in this session's knowledge base:
            clean_history = filter_substantive_history(history)
            if not has_documents:
                is_eng, disc, _ = is_engineering_query(effective_q)
                if is_eng:
                    logger.info(f"No documents uploaded. Handling engineering query ({disc}) via fallback.")
                    return self._log_if_session(
                        session_id,
                        client_ip,
                        question,
                        self._call_engineering_fallback(
                            question,
                            disc,
                            clean_history,
                            native_language=native_lang,
                            english_query=retrieval_q,
                        ),
                        route="engineering_fallback",
                    )

                if is_pure_style_followup(effective_q):
                    prev_user_q = next(
                        (m["content"] for m in reversed(clean_history) if str(m.get("role", "")).lower() == "user"),
                        "",
                    )
                    if prev_user_q:
                        prev_eng, prev_disc, _ = is_engineering_query(prev_user_q)
                        if prev_eng:
                            combined_eng_q = f"{prev_user_q} ({question})"
                            logger.info(f"Translating/continuing previous engineering fallback ({prev_disc}) in requested style.")
                            return self._log_if_session(
                                session_id,
                                client_ip,
                                question,
                                self._call_engineering_fallback(
                                    combined_eng_q,
                                    prev_disc,
                                    clean_history,
                                    native_language=native_lang,
                                    english_query=retrieval_q,
                                ),
                                route="engineering_fallback",
                            )
                    if detect_response_language(question, history=clean_history) == "hinglish":
                        return self._log_if_session(
                            session_id,
                            client_ip,
                            question,
                            {
                                "answer": (
                                    "⚠️ **No Documents Uploaded:** Abhi knowledge base khali hai. "
                                    "Pehle apna document sidebar ya chat se upload kijiye, ya koi engineering question puchiye — "
                                    "main aapko proper Hinglish mein explain kar dunga!"
                                ),
                                "sources": [],
                                "out_of_context": True,
                            },
                            route="no_documents",
                        )

                conv_reply = self._try_conversational_fallback(question, history, session_id, client_ip)
                if conv_reply is not None:
                    return conv_reply

                logger.info("No documents uploaded and non-engineering query. Rejecting out-of-domain request with 0 sources.")
                return self._log_if_session(
                    session_id,
                    client_ip,
                    question,
                    {
                        "answer": (
                            "⚠️ **No Documents Uploaded:** The knowledge base is currently empty. "
                            "Please upload a document to analyze its content, or ask an engineering, IT, or candidate-evaluation question."
                        ),
                        "sources": [],
                        "out_of_context": True,
                    },
                    route="no_documents",
                )

            if decision.route == "out_of_scope":
                is_relevant, top_score, _ = self._call_check_relevance(
                    question=question,
                    document_id=document_id,
                    top_k=top_k,
                    session_id=session_id,
                    history=history,
                    retrieval_query=retrieval_q,
                )
                if is_relevant:
                    logger.info(
                        f"Overriding out_of_scope route to RAG (found relevant content, score={top_score:.4f})"
                    )
                    result = self._call_rag_ask(
                        question=question,
                        document_id=document_id,
                        top_k=top_k,
                        history=history,
                        retrieval_mode=retrieval_mode,
                        session_id=session_id,
                        retrieval_query=retrieval_q,
                        native_language=native_lang,
                    )
                    if is_ununderstood_guardrail_response(result.get("answer", "")):
                        return self._log_if_session(
                            session_id,
                            client_ip,
                            question,
                            {
                                "answer": UNUNDERSTOOD_GUARDRAIL_MESSAGE,
                                "sources": [],
                                "out_of_context": True,
                            },
                            route="guardrail_language",
                        )
                    if result.get("sources"):
                        result["sources"] = [
                            s for s in result["sources"]
                            if Path(str(s.get("source") or "")).name in active_docs
                        ]
                    return self._log_if_session(session_id, client_ip, question, result, route="rag")

                is_eng, disc, _ = is_engineering_query(effective_q)
                if is_eng:
                    logger.info(f"Out-of-scope query recognized as engineering ({disc}). Using engineering fallback.")
                    return self._log_if_session(
                        session_id,
                        client_ip,
                        question,
                        self._call_engineering_fallback(
                            question,
                            disc,
                            clean_history,
                            native_language=native_lang,
                            english_query=retrieval_q,
                        ),
                        route="engineering_fallback",
                    )

                return self._log_if_session(
                    session_id,
                    client_ip,
                    question,
                    {
                        "answer": (
                            "⚠️ **Out-of-Domain Request:** The RAG system is not authorized to answer "
                            "questions unrelated to your uploaded documents or technical engineering domains. "
                            "Please upload a document to analyze or ask an engineering, IT, or candidate-evaluation question."
                        ),
                        "sources": [],
                        "out_of_context": True,
                    },
                    route="out_of_scope",
                )

            if decision.route == "rag":
                result = self._call_rag_ask(
                    question=question,
                    document_id=document_id,
                    top_k=top_k,
                    history=history,
                    retrieval_mode=retrieval_mode,
                    session_id=session_id,
                    retrieval_query=retrieval_q,
                    native_language=native_lang,
                )

                if is_ununderstood_guardrail_response(result.get("answer", "")):
                    return self._log_if_session(
                        session_id,
                        client_ip,
                        question,
                        {
                            "answer": UNUNDERSTOOD_GUARDRAIL_MESSAGE,
                            "sources": [],
                            "out_of_context": True,
                        },
                        route="guardrail_language",
                    )

                if result.get("out_of_context"):
                    is_eng, disc, _ = is_engineering_query(effective_q)
                    if is_eng:
                        logger.info(
                            f"Out-of-context RAG query recognized as engineering ({disc}). Using engineering fallback."
                        )
                        return self._log_if_session(
                            session_id,
                            client_ip,
                            question,
                            self._call_engineering_fallback(
                                question,
                                disc,
                                clean_history,
                                native_language=native_lang,
                                english_query=retrieval_q,
                            ),
                            route="engineering_fallback",
                        )

                    conv_reply = self._try_conversational_fallback(question, history, session_id, client_ip)
                    if conv_reply is not None:
                        return conv_reply

                    doc_names = f" (`{', '.join(active_docs)}`)" if active_docs else ""
                    return self._log_if_session(
                        session_id,
                        client_ip,
                        question,
                        {
                            "answer": (
                                "⚠️ **Out-of-Domain Request:** The RAG system is not authorized to answer "
                                "questions unrelated to your uploaded documents or technical engineering domains. "
                                f"The query was not found in your uploaded document(s){doc_names}. "
                                "Please ask a question related to your uploaded documents, or ask an engineering, IT, or candidate-evaluation question."
                            ),
                            "sources": [],
                            "out_of_context": True,
                        },
                        route="out_of_context",
                    )

                if _is_full_abstention_response(result.get("answer", "")):
                    is_eng, disc, _ = is_engineering_query(effective_q)
                    if is_eng:
                        logger.info(
                            f"LLM indicated context-miss for engineering query ({disc}). Using engineering fallback."
                        )
                        return self._log_if_session(
                            session_id,
                            client_ip,
                            question,
                            self._call_engineering_fallback(
                                question,
                                disc,
                                clean_history,
                                native_language=native_lang,
                                english_query=retrieval_q,
                            ),
                            route="engineering_fallback",
                        )
                    else:
                        conv_reply = self._try_conversational_fallback(question, history, session_id, client_ip)
                        if conv_reply is not None:
                            return conv_reply

                        logger.info("LLM indicated context-miss for non-engineering query. Returning out-of-domain message without sources.")
                        return self._log_if_session(
                            session_id,
                            client_ip,
                            question,
                            {
                                "answer": (
                                    "⚠️ **Out-of-Domain Request:** The RAG system is not authorized to answer "
                                    "questions unrelated to your uploaded documents or technical engineering domains. "
                                    "Please ask a question related to your uploaded documents, or ask an engineering question."
                                ),
                                "sources": [],
                                "out_of_context": True,
                            },
                            route="out_of_context",
                        )

                if result.get("sources"):
                    result["sources"] = [
                        s for s in result["sources"]
                        if Path(str(s.get("source") or "")).name in active_docs
                    ]

                return self._log_if_session(session_id, client_ip, question, result, route="rag")

            logger.error(f"Unexpected route: {decision.route}")

            return self._log_if_session(
                session_id,
                client_ip,
                question,
                {
                    "answer": "Unable to process the request.",
                    "sources": [],
                },
                route="unexpected",
            )
        except Exception as e:
            err_str = str(e)
            if "402" in err_str or "credits" in err_str.lower() or "payment" in err_str.lower():
                logger.error(f"OpenRouter credit limit reached: {e}")
                return {
                    "answer": (
                        "⚠️ **OpenRouter Credit Limit Reached (Error 402)**\n\n"
                        "Your OpenRouter API account has run out of credits to complete this request.\n\n"
                        "**How to resolve this:**\n"
                        "1. Go to [https://openrouter.ai/settings/credits](https://openrouter.ai/settings/credits) and top up your account balance.\n"
                        "2. Or update your `OPENROUTER_API_KEY` in your `.env` file with an active key."
                    ),
                    "sources": [],
                }
            if "429" in err_str or "rate limit" in err_str.lower() or "resource_exhausted" in err_str.lower():
                logger.error(f"Upstream API rate limit reached: {e}")
                return {
                    "answer": (
                        "⚠️ **API Rate Limit Exceeded (Error 429)**\n\n"
                        "The upstream inference provider rate limit has been temporarily exceeded. "
                        "Please wait a few seconds before submitting your next question."
                    ),
                    "sources": [],
                }
            logger.error(f"Unhandled error in chat service: {e}")
            raise e
