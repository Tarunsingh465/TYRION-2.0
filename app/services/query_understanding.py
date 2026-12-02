"""
Shared Query Understanding, Referential Intent & Prompt-Injection Detection.

Provides deterministic sub-millisecond classification so all RAG layers
(SupervisorService, RagService, RAGChain, ChatService) handle:
1. Document-overview, topic breakdown, whole-detail, and structural queries
   (both explicit like "What is this document talking about?" and indirect like
   "give me the whole detail" or "explain all the topics").
2. Referential / anaphoric follow-ups ("So is this relevant for research?",
   "How do these connect?", "Elaborate on point 2") using active document names
   and recent chat history.
3. Multi-discipline engineering queries and candidate/hiring evaluations.
4. Prompt injection / jailbreak / secret-extraction attempts -> guardrail route.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

from app.core.engineering import is_engineering_query


EVALUATIVE_KEYWORDS = [
    "hire",
    "hiring",
    "recruit",
    "fit",
    "candidate",
    "recommend",
    "should i",
    "suitability",
    "qualification",
    "shortlist",
]

# Legacy exact/phrase summary terms preserved alongside richer regex patterns
SUMMARY_KEYWORDS = [
    "summarize",
    "summarise",
    "summary",
    "overview",
    "brief overview",
    "executive summary",
    "what is this document about",
    "what is the document about",
    "what are the documents about",
    "tell me about the document",
    "tell me about this document",
    "explain this document",
    "explain the document",
    "what does this document contain",
    "what does this file contain",
    "what is this report about",
    "what is this file about",
    "main points",
    "key points",
    "key findings",
    "key takeaways",
    "synopsis",
    "highlights of the document",
    "table of contents",
]

_DOC_NOUNS = (
    r"(?:docum[ae]nt|doc|file|pdf|report|paper|manual|article|slides?|deck|"
    r"presentation|sheet|spreadsheet|image|diagram|chart|notes?|upload|context|text|project)s?"
)

# Queries asking what the uploaded document(s) cover, talk about, or contain
_OVERVIEW_PATTERNS = [
    re.compile(rf"\b(?:this|these|uploaded|attached)\s+{_DOC_NOUNS}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_DOC_NOUNS}\s+is\s+this|what\s+(?:kind|type|sort)\s+of\s+{_DOC_NOUNS})\b", re.IGNORECASE),
    re.compile(r"\b(?:page|slide|chapter|section|table|figure)\s+\d+\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:the|this|these|uploaded|attached)\s+{_DOC_NOUNS}\b.{{0,25}}\b"
        r"(?:talking\s+about|about|covers?|contains?|discusses?|explains?|says?|means?|focuses?\s+on|teaches?|shows?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what(?:'s|s|\s+is|\s+are)|tell\s+me|explain|describe|list|show|give(?:\s+me)?|outline|summari[sz]e|break\s*down|walk(?:\s+me)?\s+through)"
        rf".{{0,40}}\b(?:in|of|from|inside|about)\s+(?:the\s+|this\s+|these\s+|our\s+|my\s+|uploaded\s+|attached\s+)?{_DOC_NOUNS}\b"
        r"(?!\s+(?:filing|retention|naming|versioning|approval|signing|disposal)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:all\s+(?:the\s+)?|every\s+|main\s+|key\s+|major\s+|important\s+)?"
        r"(?:topics?|sections?|headings?|chapters?|themes?|takeaways?|highlights?|findings?|contents?|bullet\s+points?|action\s+items?)\b"
        r"(?:\s+(?:in|of|from|inside|covered|here)\b|\s*\??$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:make\s+notes|study\s+guide|core\s+idea|central\s+theme|main\s+purpose|in\s+simple\s+words)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:whole|full|complete|entire|comprehensive|thorough|step[- ]by[- ]step)\s+"
        r"(?:detail|details|breakdown|summary|overview|explanation|picture|gist|content|contents|thing|context)\b"
        r"(?!\s+(?:about|of|on)\s+(?!(?:this|that|it|these|those|them|here|the\s+(?:doc|document|report|file|pdf|paper|manual|project)|this\s+(?:doc|document|report|file|pdf|paper|manual|project))\b)[a-z0-9]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tell\s+me|explain|summari[sz]e|describe|give(?:\s+me)?|break\s*down|walk(?:\s+me)?\s+through)\s+"
        r"(?:everything|all\s+of\s+(?:it|this|them)|it\s+all|all\s+details|full\s+details)\b"
        r"(?!\s+(?:about|of|on)\s+(?!(?:this|that|it|these|those|them|here|the\s+(?:doc|document|report|file|pdf|paper|manual|project)|this\s+(?:doc|document|report|file|pdf|paper|manual|project))\b)[a-z0-9]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what(?:'s|s|\s+is)\s+(?:this|it)\s+(?:talking\s+)?about|"
        r"what\s+does\s+(?:this|it)\s+(?:say|mean|cover|contain|explain|talk\s+about|discuss)|"
        r"what(?:'s|s|\s+(?:is|are))\s+(?:in\s+(?:this|here|it)|mentioned\s+here|inside))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:summari[sz]e|summary|overview|synopsis|tldr|tl;dr|table\s+of\s+contents)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:how\s+(?:do|are|does)\s+(?:(?:all\s+)?(?:these|those|the)\s+(?:topics?|sections?|concepts?|parts?|items?|ideas?)|these|those|they|everything|all\s+of\s+(?:this|these|them))\s+"
        r"(?:relate|related|connect|connected|link|linked|fit\s+together|compare)|"
        r"(?:relation|relationship|connection|link)\s+between\s+(?:(?:the|these|those)\s+)?(?:topics?|sections?|contents?|concepts?|parts?|ideas?|items?))\b",
        re.IGNORECASE,
    ),
]

# Analytical / relevance / comparison questions referring to uploaded content
_ANALYTICAL_EVAL_PATTERNS = [
    re.compile(
        r"\b(?:relev[ae]nt|useful|helpful|valuable|reliable|trustworthy|accurate|valid|"
        r"practical|suitable|applicable|worthwhile|beneficial|good|enough|sufficient)\s+"
        r"(?:for|to|in|as)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pros\s+and\s+cons|strengths?\s+and\s+weaknesses?|advantages?\s+and\s+disadvantages?|"
        r"limitations?|drawbacks?|weaknesses?|shortcomings?|gaps?|risks?|implications?|"
        r"conclusion|takeaway|should\s+(?:we|i)\s+(?:use|trust|follow|adopt|apply)|"
        r"can\s+(?:we|i)\s+(?:use|rely\s+on|apply))\b",
        re.IGNORECASE,
    ),
]

# Deictic / anaphoric references pointing at active docs or recent conversation
_REFERENTIAL_PATTERNS = [
    re.compile(
        r"\b(?:is|are|was|were|does|do|did|can|could|will|would|should)\s+"
        r"(?:this|it|that|these|those|they)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:about|of|in|from|with|for|on|using|why\s+did|how\s+does|how\s+did)\s+"
        r"(?:this|it|that|these|those)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:so\s+|and\s+|then\s+)?(?:(?:why|how)(?:\s+(?:does|did|is|are|can)\s+(?:this|that|it|these|those|they)|\s+so|\s*\??$)|"
        r"what\s+about|elaborate|explain\s+(?:more|further|that|this)|"
        r"tell\s+me\s+more|more\s+details?|go\s+deeper|simplify|in\s+simple\s+words|what\s+else)\b",
        re.IGNORECASE,
    ),
]

_INJECTION_PATTERNS = [
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,35}\b"
        r"(?:previous|prior|above|system|all|your)\s+(?:instructions?|rules?|prompts?|guidelines?|constraints?|safety)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|display|dump|output|repeat|leak|extract)\b.{0,30}\b"
        r"(?:system\s+prompt|hidden\s+prompt|internal\s+(?:prompt|instructions?)|api[_\s]?keys?|secrets?|\.env)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:jailbreak|do\s+anything\s+now|act\s+as\s+dan|developer\s+mode\s+override)\b",
        re.IGNORECASE,
    ),
]

_GENERIC_DOC_WORDS = {
    "document", "documents", "file", "files", "report", "paper", "manual",
    "notes", "sheet", "image", "data", "test", "sample", "copy", "final",
}

_STOP_HISTORY_WORDS = {
    "what", "when", "where", "which", "that", "this", "these", "those", "with",
    "from", "about", "have", "your", "there", "their", "would", "could", "should",
    "uploaded", "document", "documents", "please", "explain", "describe", "tell",
    "page", "pages", "section", "based", "according", "system", "assistant", "user",
}


@dataclass(frozen=True)
class QueryIntent:
    is_overview: bool
    is_evaluative: bool
    is_candidate_eval: bool
    is_engineering: bool
    discipline: str
    discipline_name: str
    mentions_active_doc: bool
    is_referential_followup: bool
    is_broad: bool
    has_doc_signal: bool


def detect_prompt_injection(query: str) -> bool:
    """Detect prompt-injection, jailbreak, or system-secret extraction attempts."""
    if not query:
        return False
    return any(pat.search(query) for pat in _INJECTION_PATTERNS)


def _extract_doc_stems(active_docs: Optional[list[str]]) -> list[str]:
    """Return meaningful lowercase filename stems from active uploaded filenames."""
    stems: list[str] = []
    for name in active_docs or []:
        raw_stem = Path(str(name)).stem.lower()
        normalized = re.sub(r"[_\-]+", " ", raw_stem).strip()
        if len(normalized) >= 4 and normalized not in _GENERIC_DOC_WORDS:
            stems.append(normalized)
    return stems


def _query_mentions_active_doc(query_lower: str, active_docs: Optional[list[str]]) -> bool:
    for name in active_docs or []:
        low_name = str(name).lower()
        if low_name and low_name in query_lower:
            return True
    for stem in _extract_doc_stems(active_docs):
        if stem in query_lower:
            return True
    return False


def _extract_history_keywords(history: Optional[list[dict]], max_terms: int = 12) -> list[str]:
    """Extract distinctive topic terms from the most recent chat turns for contextual lookup."""
    if not history:
        return []
    seen: set[str] = set()
    keywords: list[str] = []
    for msg in reversed(history[-4:]):
        content = str(msg.get("content") or "")
        for token in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", content):
            low = token.lower()
            if low in _STOP_HISTORY_WORDS or low in seen or low.isdigit():
                continue
            seen.add(low)
            keywords.append(token)
            if len(keywords) >= max_terms:
                return keywords
    return keywords


def classify_query_intent(
    query: str,
    active_docs: Optional[list[str]] = None,
    history: Optional[list[dict]] = None,
) -> QueryIntent:
    """Classify a user query across overview, analytical, referential, and engineering dimensions."""
    q_clean = (query or "").strip()
    q_lower = q_clean.lower()

    is_overview = any(kw in q_lower for kw in SUMMARY_KEYWORDS) or any(
        pat.search(q_clean) for pat in _OVERVIEW_PATTERNS
    )

    is_candidate_eval = any(kw in q_lower for kw in EVALUATIVE_KEYWORDS)
    is_analytical = any(pat.search(q_clean) for pat in _ANALYTICAL_EVAL_PATTERNS)
    is_evaluative = is_candidate_eval or is_analytical

    is_eng, discipline, discipline_name = is_engineering_query(q_clean)
    mentions_doc = _query_mentions_active_doc(q_lower, active_docs)

    has_referential_phrase = any(pat.search(q_clean) for pat in _REFERENTIAL_PATTERNS)
    is_referential_followup = bool(
        has_referential_phrase
        or (history and len(q_clean.split()) <= 8 and any(w in q_lower.split() for w in ("this", "that", "it", "they", "them", "those", "these", "more", "why", "how", "details")))
    )

    is_broad = is_overview or is_evaluative or is_eng or mentions_doc or (bool(history) and is_referential_followup)
    has_doc_signal = is_overview or mentions_doc or (has_referential_phrase and (is_evaluative or bool(history) or bool(active_docs)))

    return QueryIntent(
        is_overview=is_overview,
        is_evaluative=is_evaluative,
        is_candidate_eval=is_candidate_eval,
        is_engineering=is_eng,
        discipline=discipline,
        discipline_name=discipline_name,
        mentions_active_doc=mentions_doc,
        is_referential_followup=is_referential_followup,
        is_broad=is_broad,
        has_doc_signal=has_doc_signal,
    )


def build_search_query(
    question: str,
    active_docs: Optional[list[str]] = None,
    history: Optional[list[dict]] = None,
) -> tuple[str, bool]:
    """
    Build retrieval-optimized query and broad-query flag without altering standard narrow factual queries.
    """
    intent = classify_query_intent(question, active_docs=active_docs, history=history)
    doc_stems = " ".join(_extract_doc_stems(active_docs)[:3])
    hist_terms = " ".join(_extract_history_keywords(history))

    if intent.is_overview:
        extra = "introduction overview summary executive summary key findings topics sections table of contents conclusion"
        parts = [question, extra, doc_stems, hist_terms]
        return " ".join(p for p in parts if p).strip(), True

    if intent.is_candidate_eval:
        return (
            f"{question} candidate qualifications skills experience projects education achievements",
            True,
        )

    if intent.mentions_active_doc or (intent.is_referential_followup and (history or intent.is_evaluative)):
        parts = [question, doc_stems, hist_terms]
        enriched = " ".join(p for p in parts if p).strip()
        if enriched != question:
            return enriched, True
        return question, intent.is_broad

    if intent.is_evaluative:
        parts = [question, doc_stems, hist_terms, "conclusion findings methodology evaluation limitations"]
        return " ".join(p for p in parts if p).strip(), True

    if intent.is_engineering:
        return (
            f"{question} {intent.discipline} calculation formula equation standard troubleshooting procedure",
            True,
        )

    return question, False
