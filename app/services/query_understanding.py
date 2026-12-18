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
from typing import Literal, Optional

from app.core.engineering import is_engineering_query


ResponseLanguage = Literal["hinglish", "hindi", "default"]

HINGLISH_RESPONSE_INSTRUCTION = (
    "RESPONSE LANGUAGE REQUIREMENT (ROMANIZED HINGLISH — STRICT):\n"
    "- Write your entire answer in natural, conversational **Hinglish** using ONLY the **Roman / Latin script (English alphabet A-Z, a-z)**.\n"
    "- STRICTLY FORBIDDEN: Do NOT use Devanagari / Hindi Unicode script (e.g., NEVER write यह, है, इंजीनियरिंग, डॉक्यूमेंट, और) anywhere in your answer.\n"
    "- Keep ALL English nouns, technical terms, tools, headings, metrics, frameworks, and document titles in normal English spelling, connected smoothly with natural Hindi grammar in Roman script.\n"
    "- Match this exact style: \"Haa, ye Document ek engineering ka example hai. Isme key topics, technical skills, aur system architecture clearly explain kiye gaye hain.\"\n"
    "- Stay 100% faithful to the retrieved document excerpts and preserve Markdown formatting and source citations (`[Source | Page]`)."
)

HINDI_RESPONSE_INSTRUCTION = (
    "RESPONSE LANGUAGE REQUIREMENT (HINDI):\n"
    "- Answer clearly in Hindi while preserving exact technical terms, tool names, numbers, and source citations (`[Source | Page]`) accurately from the provided context."
)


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
    re.compile(
        rf"\b(?:ye|yeh|is|iss)\s+{_DOC_NOUNS}\s+"
        r"(?:kya\s+hai|kis\s+(?:baare|bare)\s+(?:me|mein|mai)|ke\s+(?:baare|bare)\s+(?:me|mein|mai)|"
        r"k(?:a|e|i)\s+(?:summary|overview|topics?|details?)|(?:explain|samjhao|smjhao|batao|btao))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:poora|pura|sara|sab|saare)\s+(?:detail|details|topics?|points?|syllabus|summary|overview)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:explain|tell\s+me\s+about|what(?:\s+is|\s+are|'s)?\s+(?:in|inside|covered\s+in)|"
        r"list(?:\s+all)?|topics?\s+(?:in|of)|samjhao|batao)\b.{0,25}\b(?:module|unit)\s*\d+\b",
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
    "hinglish", "hindi", "english", "batao", "samjhao", "simple", "words",
}

_ERROR_HISTORY_PREFIXES = (
    "⚠️ **out-of-domain request",
    "⚠️ out-of-domain request",
    "out-of-domain request",
    "⚠️ **no documents uploaded",
    "⚠️ **api rate limit exceeded",
    "⚠️ **openrouter credit limit",
    "i couldn't find information about that in the provided documents",
)

_EXPLICIT_HINGLISH_RE = re.compile(
    r"\b(?:hinglish|hinglis|hinglsh|roman\s+hindi|hindi\s+english\s+mix|hindi\s+in\s+english|english\s+letters?\s+m(?:e|ein|ai))\b",
    re.IGNORECASE,
)
_EXPLICIT_HINDI_RE = re.compile(
    r"(?:\b(?:in|into|to)\s+(?:pure\s+|shudh\s+)?hindi\b|\bhindi\s+(?:script|devanagari|me|mein|mai)\b)",
    re.IGNORECASE,
)
_EXPLICIT_ENGLISH_RE = re.compile(
    r"(?:\b(?:in|into|to)\s+(?:pure\s+|simple\s+)?english\b|\benglish\s+(?:me|mein|mai)\b)",
    re.IGNORECASE,
)
_HINGLISH_LEXICON_RE = re.compile(
    r"\b(?:batao|bataiye|btao|samjhao|samjha|smjhao|chahiye|karo|kijiye|karna|"
    r"kya|kyu|kyon|kaise|kaisa|kaisi|kaun|kitna|kitne|kitni|kahan|"
    r"matlab|baare|bare|isme|ismein|iska|iske|iski|isko|isse|unke|unka|unki|"
    r"yeh|woh|haa|haan|nahi|nhi|aur|abhi|pehle|sirf|poora|pura|saare|sara)\b",
    re.IGNORECASE,
)
_HINGLISH_FRAME_RE = re.compile(
    r"\b(?:(?:ye|yeh|is|iss)\s+(?:document|doc|file|pdf|report|paper|syllabus|resume|project)|"
    r"(?:kya|kaisa|kaisi|kaun)\s+hai|(?:baare|bare)\s+(?:me|mein|mai)|"
    r"ek\s+[a-z0-9_-]+\s+(?:ka|ki|ke)\s+[a-z0-9_-]+\s+hai)\b",
    re.IGNORECASE,
)

_STYLE_CLAUSE_PATTERNS = [
    re.compile(
        r"\b(?:in|into|to)\s+(?:(?:very|more|simple|easy|plain|proper|pure|roman|short|brief|detailed|bullet(?:ed)?)\s+)*"
        r"(?:hinglish|hinglis|hindi|english|bullets?|bullet\s+points?|points?|words?|terms?|short|brief)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:hinglish|hinglis|hindi|english|short|brief|detail|details|bullet\s+points?|points?)\s+"
        r"(?:me|mein|mai|ke\s+roop\s+me(?:in)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tell\s+me|give\s+me|reply|answer|respond|explain|describe|translate|convert|rewrite|rephrase|"
        r"talk|speak|write|elaborate|simplify|samjhao|smjhao|batao|btao|bataiye|likho|karo|kijiye|batana)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:please|pls|plz|kindly|can\s+you|could\s+you|would\s+you|now|ab|isko|isse|ye|yeh|"
        r"this|that|it|the\s+same|same|answer|response|reply|output|yaar|bhai|bro|friend)\b",
        re.IGNORECASE,
    ),
]


def is_error_or_refusal_message(content: str) -> bool:
    """Return True when a chat history message is a system refusal or API error banner."""
    low = (content or "").strip().lower()
    if not low:
        return True
    return any(low.startswith(prefix) or (prefix == "out-of-domain request" and prefix in low[:45]) for prefix in _ERROR_HISTORY_PREFIXES)


def filter_substantive_history(history: Optional[list[dict]]) -> list[dict]:
    """Strip refusal/error banners from history while keeping genuine Q&A turns intact."""
    if not history:
        return []
    cleaned: list[dict] = []
    for msg in history:
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant" and is_error_or_refusal_message(content):
            continue
        cleaned.append({"role": msg.get("role", "user"), "content": content})
    return cleaned


def is_pure_style_followup(query: str) -> bool:
    """
    Return True when a query is purely a language/style/format follow-up without a new external topic
    (e.g., 'Explain in hinglish', 'Hinglish mein batao', 'Translate that into Hinglish', 'In simple words').
    """
    q_clean = (query or "").strip()
    if not q_clean:
        return False

    has_modifier = bool(
        _EXPLICIT_HINGLISH_RE.search(q_clean)
        or _EXPLICIT_HINDI_RE.search(q_clean)
        or _EXPLICIT_ENGLISH_RE.search(q_clean)
        or re.search(r"\b(?:simple\s+words|bullet\s+points?|hinglish\s+me(?:in)?|short\s+me(?:in)?)\b", q_clean, re.IGNORECASE)
    )
    if not has_modifier:
        return False

    residual = q_clean
    for pat in _STYLE_CLAUSE_PATTERNS:
        residual = pat.sub(" ", residual)
    residual_tokens = re.findall(r"[a-zA-Z0-9]+", residual)
    return len(residual_tokens) == 0


def detect_response_language(
    query: str,
    history: Optional[list[dict]] = None,
) -> ResponseLanguage:
    """
    Detect desired response language:
    - 'hinglish': Explicit Hinglish request OR natural Romanized Hinglish phrasing
                  OR short continuation immediately following a Hinglish turn.
    - 'hindi': Explicit request for Hindi script when not written in Romanized Hinglish.
    - 'default': Standard English response.
    """
    q = (query or "").strip()
    if not q:
        return "default"

    # Explicit English overrides history
    if _EXPLICIT_ENGLISH_RE.search(q) and not _EXPLICIT_HINGLISH_RE.search(q):
        return "default"

    if _EXPLICIT_HINGLISH_RE.search(q):
        return "hinglish"

    hinglish_hits = _HINGLISH_LEXICON_RE.findall(q)
    if len(hinglish_hits) >= 2 or _HINGLISH_FRAME_RE.search(q):
        return "hinglish"

    if _EXPLICIT_HINDI_RE.search(q):
        # If user wrote the request in Hinglish ("hindi me batao", "hindi mein samjhao"),
        # prefer Romanized Hinglish unless Devanagari/script was specifically requested.
        if re.search(r"\b(?:script|devanagari|shudh|unicode)\b", q, re.IGNORECASE):
            return "hindi"
        if re.search(r"\b(?:me|mein|mai|batao|samjhao|karo|do)\b", q, re.IGNORECASE):
            return "hinglish"
        return "hindi"

    # Preserve Hinglish mode on immediate style/short follow-ups (e.g., "aur detail?", "more details")
    if history and (is_pure_style_followup(q) or len(q.split()) <= 5):
        for msg in reversed(history[-4:]):
            if str(msg.get("role", "")).lower() == "user":
                prev_q = str(msg.get("content") or "").strip()
                if prev_q:
                    return detect_response_language(prev_q, history=None)
                break

    return "default"


def get_language_instruction(
    query: str,
    history: Optional[list[dict]] = None,
) -> str:
    """Return strict LLM prompt instruction block matching the detected response language."""
    lang = detect_response_language(query, history=history)
    if lang == "hinglish":
        return HINGLISH_RESPONSE_INSTRUCTION
    if lang == "hindi":
        return HINDI_RESPONSE_INSTRUCTION
    return ""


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
    is_style_followup: bool = False
    response_language: ResponseLanguage = "default"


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
    """Extract distinctive topic terms from the most recent substantive chat turns."""
    substantive = filter_substantive_history(history)
    if not substantive:
        return []
    seen: set[str] = set()
    keywords: list[str] = []
    for msg in reversed(substantive[-4:]):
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
    """Classify a user query across overview, analytical, referential, style, and engineering dimensions."""
    q_clean = (query or "").strip()
    q_lower = q_clean.lower()
    substantive_history = filter_substantive_history(history)
    resp_lang = detect_response_language(q_clean, history=substantive_history)
    style_followup = is_pure_style_followup(q_clean)

    is_overview = any(kw in q_lower for kw in SUMMARY_KEYWORDS) or any(
        pat.search(q_clean) for pat in _OVERVIEW_PATTERNS
    ) or (style_followup and bool(active_docs) and not substantive_history)

    is_candidate_eval = any(kw in q_lower for kw in EVALUATIVE_KEYWORDS)
    is_analytical = any(pat.search(q_clean) for pat in _ANALYTICAL_EVAL_PATTERNS)
    is_evaluative = is_candidate_eval or is_analytical

    is_eng, discipline, discipline_name = is_engineering_query(q_clean)
    mentions_doc = _query_mentions_active_doc(q_lower, active_docs)

    has_referential_phrase = any(pat.search(q_clean) for pat in _REFERENTIAL_PATTERNS)
    is_referential_followup = bool(
        style_followup
        or has_referential_phrase
        or (substantive_history and len(q_clean.split()) <= 8 and any(w in q_lower.split() for w in ("this", "that", "it", "they", "them", "those", "these", "more", "why", "how", "details", "aur")))
    )

    is_broad = is_overview or is_evaluative or is_eng or mentions_doc or style_followup or (bool(substantive_history) and is_referential_followup)
    has_doc_signal = is_overview or mentions_doc or (style_followup and (bool(active_docs) or bool(substantive_history))) or (has_referential_phrase and (is_evaluative or bool(substantive_history) or bool(active_docs)))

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
        is_style_followup=style_followup,
        response_language=resp_lang,
    )


def build_search_query(
    question: str,
    active_docs: Optional[list[str]] = None,
    history: Optional[list[dict]] = None,
) -> tuple[str, bool]:
    """
    Build retrieval-optimized query and broad-query flag without altering standard narrow factual queries.
    """
    substantive_history = filter_substantive_history(history)
    intent = classify_query_intent(question, active_docs=active_docs, history=substantive_history)
    doc_stems = " ".join(_extract_doc_stems(active_docs)[:3])
    hist_terms = " ".join(_extract_history_keywords(substantive_history))

    if intent.is_style_followup:
        parts = [
            hist_terms,
            doc_stems,
            "summary overview key points topics" if intent.is_overview or not hist_terms else "",
        ]
        enriched = " ".join(p for p in parts if p).strip()
        return (enriched or question), True

    # Strip trailing style modifiers ("in hinglish", "hinglish me") from query text before retrieval
    retrieval_q = question
    if intent.response_language in ("hinglish", "hindi"):
        cleaned_q = question
        for pat in _STYLE_CLAUSE_PATTERNS[:2]:
            cleaned_q = pat.sub(" ", cleaned_q)
        cleaned_q = re.sub(r"\s+", " ", cleaned_q).strip()
        if cleaned_q:
            retrieval_q = cleaned_q

    if intent.is_overview:
        extra = "introduction overview summary executive summary key findings topics sections table of contents conclusion"
        parts = [retrieval_q, extra, doc_stems, hist_terms]
        return " ".join(p for p in parts if p).strip(), True

    if intent.is_candidate_eval:
        return (
            f"{retrieval_q} candidate qualifications skills experience projects education achievements",
            True,
        )

    if intent.mentions_active_doc or (intent.is_referential_followup and (substantive_history or intent.is_evaluative)):
        parts = [retrieval_q, doc_stems, hist_terms]
        enriched = " ".join(p for p in parts if p).strip()
        if enriched != retrieval_q:
            return enriched, True
        return retrieval_q, intent.is_broad

    if intent.is_evaluative:
        parts = [retrieval_q, doc_stems, hist_terms, "conclusion findings methodology evaluation limitations"]
        return " ".join(p for p in parts if p).strip(), True

    if intent.is_engineering:
        return (
            f"{retrieval_q} {intent.discipline} calculation formula equation standard troubleshooting procedure",
            True,
        )

    return retrieval_q, intent.is_broad
