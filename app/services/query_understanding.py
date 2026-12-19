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
import threading
import unicodedata
from typing import Literal, Optional

from app.core.engineering import is_engineering_query


ResponseLanguage = Literal["hinglish", "hindi", "default"]

UNUNDERSTOOD_GUARDRAIL_MESSAGE = (
    "Please use English — I'm not able to understand the query due to my guardrails defined by Tarun."
)

ENGLISH_RESPONSE_INSTRUCTION = (
    "RESPONSE LANGUAGE REQUIREMENT (ENGLISH — STRICT):\n"
    "- Answer strictly in clear, natural English.\n"
    "- Do NOT mix in Hindi or Hinglish words, even if earlier chat turns used Hinglish or the user's phrasing includes Hinglish words.\n"
    f"- GUARDRAIL FALLBACK: If you cannot understand the query reliably without guessing or hallucinating, output EXACTLY: \"{UNUNDERSTOOD_GUARDRAIL_MESSAGE}\""
)

HINGLISH_RESPONSE_INSTRUCTION = (
    "RESPONSE LANGUAGE REQUIREMENT (ROMANIZED HINGLISH — STRICT):\n"
    "- The user asked in Hinglish (or explicitly requested Hinglish). Write your entire answer in natural, conversational **Hinglish** using ONLY the **Roman / Latin script (English alphabet A-Z, a-z)**.\n"
    "- STRICTLY FORBIDDEN: Do NOT use Devanagari / Hindi Unicode script (e.g., NEVER write यह, है, इंजीनियरिंग, डॉक्यूमेंट, और) anywhere in your answer.\n"
    "- Keep ALL English nouns, technical terms, tools, headings, metrics, frameworks, and document titles in normal English spelling, connected smoothly with natural Hindi grammar in Roman script.\n"
    "- Match this natural Hinglish style:\n"
    "  * \"Haa, ye Document ek engineering ka example hai. Isme key topics, technical skills, aur system architecture clearly explain kiye gaye hain.\"\n"
    "  * \"Nahi, pure Data Scientist role ke liye ye strong fit nahi hai. Resume mein Statistics aur Probability mention nahi hain; candidate ka main strength Web Development aur LLM API integration mein hai.\"\n"
    "- Stay 100% faithful to the retrieved document excerpts and preserve Markdown formatting and source citations (`[Source | Page]`).\n"
    f"- GUARDRAIL FALLBACK: If you cannot understand the query reliably without guessing or hallucinating, output EXACTLY: \"{UNUNDERSTOOD_GUARDRAIL_MESSAGE}\""
)

HINDI_RESPONSE_INSTRUCTION = (
    "RESPONSE LANGUAGE REQUIREMENT (HINDI):\n"
    "- Answer clearly in Hindi while preserving exact technical terms, tool names, numbers, and source citations (`[Source | Page]`) accurately from the provided context.\n"
    f"- GUARDRAIL FALLBACK: If you cannot understand the query reliably without guessing or hallucinating, output EXACTLY: \"{UNUNDERSTOOD_GUARDRAIL_MESSAGE}\""
)

SIMPLE_LANGUAGE_INSTRUCTION = (
    "SIMPLIFICATION & JARGON EXPLANATION REQUIREMENT:\n"
    "- Explain the content in clear, everyday, beginner-friendly language without losing factual accuracy.\n"
    "- Identify technical terms, acronyms, abbreviations, and specialized jargon used in the retrieved document excerpts and explain what each jargon/acronym means in plain, simple words (either inline on first mention or in a short **Key Terms & Jargon Explained** section), staying grounded in the document context and verified domain meanings."
)


def build_native_language_instruction(language_name: str) -> str:
    """Return strict prompt instructions forcing the LLM to answer only in the user's native language."""
    clean_lang = (language_name or "the user's language").strip()
    return (
        f"RESPONSE LANGUAGE REQUIREMENT ({clean_lang.upper()} — STRICT):\n"
        f"- Answer ONLY in **{clean_lang}** (the user's native language and natural script).\n"
        "- Do NOT switch into English prose (keep only exact document identifiers, technical acronyms/codes, and `[Source | Page]` citations intact).\n"
        "- Stay 100% grounded in the provided document excerpts without fabricating facts.\n"
        f"- GUARDRAIL FALLBACK: If you cannot understand the user's query or language reliably without guessing or hallucinating, output EXACTLY: \"{UNUNDERSTOOD_GUARDRAIL_MESSAGE}\""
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
    "suitable",
    "qualification",
    "qualified",
    "qualify",
    "eligible",
    "shortlist",
    "resume",
    "cv",
    "good choice",
    "right choice",
    "data scientist",
    "role",
    "position",
    "weakness",
    "missing",
    "lack",
    "lacks",
    "doesn't know",
    "does not know",
    "dont know",
    "don't know",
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
    r"presentation|sheet|spreadsheet|image|diagram|chart|notes?|upload|context|text|project|"
    r"resume|cv|curriculum\s+vitae|profile|syllabus|invoice|contract|"
    r"specification|datasheet|policy|handbook|bio|portfolio)s?"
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
        r"\b(?:make\s+notes|study\s+guide|core\s+idea|central\s+theme|main\s+purpose|"
        r"(?:in\s+)?(?:simple|easy|plain|layman(?:'s)?|basic)\s+(?:language|words?|terms?|english|way)|"
        r"without\s+jargon|explain\s+jargons?)\b",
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
        r"(?:this|it|that|these|those|they|he|she)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\baccording\s+to\s+(?:the|this|these|his|her|their|our)\s+\w+",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:about|of|in|from|with|for|on|using|why\s+did|how\s+does|how\s+did|how\s+is)\s+"
        r"(?:this|it|that|these|those|he|him|she|her|candidate|applicant)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:he|him|his|she|her|candidate|applicant|isko|isse|iska|iski|iske)\b.{0,35}\b"
        r"(?:know|knows|eligible|qualif\w*|fit|hire|hiring|become|be|work|skills?|role|job|scientist|engineer|developer|resume|cv)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:so\s+|and\s+|then\s+|but\s+|toh\s+)?(?:(?:why|how)(?:\s+(?:does|did|is|are|can)\s+(?:this|that|it|these|those|they|he|she)|\s+so|\s*\??$)|"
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
    "please use english — i'm not able to understand the query",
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
    r"\b(?:toh|kya|kyu|kyun|kyunki|kyon|kyonki|kaise|kaisa|kaisi|kaun|kitna|kitne|kitni|kahan|kidhar|"
    r"isko|iska|iske|iski|isme|ismein|isse|unko|unka|unke|unki|unhe|inko|inka|inke|inki|inhe|"
    r"yeh|woh|haa|haan|nahi|nhi|naahi|aur|lekin|magar|"
    r"chahiye|chahte|chahie|sakte|sakti|sakta|saktein|skte|skta|skti|"
    r"kare|karen|karega|karegi|karo|kijiye|karna|karke|krke|krna|"
    r"batao|bataiye|btao|bta|samjhao|samjha|smjhao|samajh|matlab|baare|baarein|bare|"
    r"poora|pura|saara|sara|saare|abhi|pehle|phir|fir|agar|tabhi|"
    r"hoga|hogi|honge|hona|hain|milega|milegi|milta|lagta|lagti|aata|aati|pata|"
    r"raha|rahi|rahe|gaya|gayi|gaye|diya|diye|liya|liye|rakha|rakhi|wala|wali|wale|"
    r"bahut|bohot|thoda|thodi|zyada|jyada|accha|acha|bura|sahi|galat|badhiya|badiya|"
    r"theek|thik|bilkul|zaroor|shayad|waise|yaani|jisme|jiska|jiske|jiski|kiske|kiska|kisko|kisme|"
    r"apne|apna|apni|humare|hamara|hamari|aisa|aisi|aise|waisa|jabki|halanki|"
    r"banna|banega|banegi|bana|padega|padegi|seekha|seekhe|sikha|sikhe|jaise|mera|meri|mere|banda)\b",
    re.IGNORECASE,
)
_HINGLISH_FRAME_RE = re.compile(
    r"(?:\b(?:ye|yeh|is|iss)\s+(?:document|doc|file|pdf|report|paper|syllabus|resume|cv|project|banda|candidate)\b|"
    r"\b(?:kr|kar)\s+(?:sakte|skte|sakta|sakti|do|de|lo|liya|raha|rahi|rahe|rha|rhi|rhe)\b|"
    r"\b(?:kya|kaisa|kaisi|kaun|hoga|hogi|sahi|galat|theek|thik)\s+(?:hai|hain|tha|thi|the)\b|"
    r"\b(?:ke|ki|ka)\s+(?:liye|liya|baare|bare|example|matlab|role|skills?|projects?|tarah|wajah)\b|"
    r"\b(?:me|mein|mai)\s+(?:hai|hain|batao|samjhao|likho|explain|hota|hoti|aata|aati)\b|"
    r"\bek\s+[a-z0-9_-]+(?:\s+[a-z0-9_-]+){0,2}\s+(?:ka|ki|ke)\s+[a-z0-9_-]+(?:\s+hai)?\b)",
    re.IGNORECASE,
)

_STYLE_CLAUSE_PATTERNS = [
    re.compile(
        r"\b(?:in|into|to)\s+(?:(?:very|more|simple|easy|plain|proper|pure|roman|short|brief|detailed|layman(?:'s)?|beginner(?:[- ]friendly)?|bullet(?:ed)?)\s+)*"
        r"(?:hinglish|hinglis|hindi|english|language|bullets?|bullet\s+points?|points?|words?|terms?|way|manner|short|brief)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:hinglish|hinglis|hindi|english|short|brief|detail|details|simple|bullet\s+points?|points?)\s+"
        r"(?:me|mein|mai|ke\s+roop\s+me(?:in)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:with\s+|and\s+|also\s+)?(?:explain(?:ing)?\s+)?(?:all\s+|the\s+)?jargons?\b",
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

_SIMPLE_LANGUAGE_RE = re.compile(
    r"(?:\b(?:in\s+)?(?:simple|easy|plain|layman(?:'s)?|basic|beginner(?:[- ]friendly)?|non[- ]technical)\s+"
    r"(?:language|words?|terms?|english|hinglish|way|manner|explanation)\b"
    r"|\b(?:explain\s+(?:simply|like\s+i'?m\s+5|eli5)|simplify|without\s+jargon|jargons?\s+explained|explain\s+(?:the\s+)?jargons?|aasaan\s+(?:bhasha|words?)|simple\s+me(?:in)?)\b)",
    re.IGNORECASE,
)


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
    (e.g., 'Explain in hinglish', 'Explain in simple language', 'Hinglish mein batao', 'In simple words').
    """
    q_clean = (query or "").strip()
    if not q_clean:
        return False

    has_modifier = bool(
        _EXPLICIT_HINGLISH_RE.search(q_clean)
        or _EXPLICIT_HINDI_RE.search(q_clean)
        or _EXPLICIT_ENGLISH_RE.search(q_clean)
        or _SIMPLE_LANGUAGE_RE.search(q_clean)
        or re.search(r"\b(?:bullet\s+points?|hinglish\s+me(?:in)?|short\s+me(?:in)?)\b", q_clean, re.IGNORECASE)
    )
    if not has_modifier:
        return False

    residual = q_clean
    for pat in _STYLE_CLAUSE_PATTERNS:
        residual = pat.sub(" ", residual)
    residual_tokens = re.findall(r"[a-zA-Z0-9]+", residual)
    return len(residual_tokens) == 0


def wants_simple_explanation(query: str) -> bool:
    """Return True when the user requests simple/plain language or jargon explanations."""
    return bool(query and _SIMPLE_LANGUAGE_RE.search(query))


def is_hinglish_query(query: str) -> bool:
    """
    Detect whether the current query is written in Romanized Hinglish or explicitly requests Hinglish.
    Follows the current query strictly (never bleeds from history onto English questions).
    """
    q = (query or "").strip()
    if not q:
        return False

    if _EXPLICIT_ENGLISH_RE.search(q) and not _EXPLICIT_HINGLISH_RE.search(q):
        return False

    if _EXPLICIT_HINGLISH_RE.search(q):
        return True

    # Non-Latin scripts (e.g. Hindi Devanagari) belong to their native language, not Romanized Hinglish
    if any(ord(ch) > 127 and unicodedata.category(ch)[0] == "L" for ch in q):
        return False

    distinct_hits = {m.lower() for m in _HINGLISH_LEXICON_RE.findall(q)}
    frame_hits = _HINGLISH_FRAME_RE.findall(q)
    if len(distinct_hits) >= 2:
        return True
    if len(distinct_hits) >= 1 and len(frame_hits) >= 1:
        return True
    if len(frame_hits) >= 2:
        return True
    return False


def detect_response_language(
    query: str,
    history: Optional[list[dict]] = None,
) -> ResponseLanguage:
    """
    Determine desired response language strictly from the current query:
    - 'hinglish': When the user asks in Romanized Hinglish OR explicitly requests Hinglish.
    - 'hindi': ONLY when the user explicitly requests Hindi script/language ('in hindi').
    - 'default': Standard English (automatically switches back to English for English queries,
                 even right after an earlier Hinglish conversation turn).
    """
    q = (query or "").strip()
    if not q:
        return "default"

    if _EXPLICIT_ENGLISH_RE.search(q) and not _EXPLICIT_HINGLISH_RE.search(q):
        return "default"

    if is_hinglish_query(q):
        return "hinglish"

    if _EXPLICIT_HINDI_RE.search(q):
        return "hindi"

    return "default"


def get_language_instruction(
    query: str,
    history: Optional[list[dict]] = None,
    native_language: Optional[str] = None,
    english_query: Optional[str] = None,
) -> str:
    """Return strict LLM prompt instruction block matching requested language and simplification mode."""
    lang = detect_response_language(query, history=history)
    nl_low = (native_language or "").strip().lower()
    parts: list[str] = []
    if lang == "hinglish" or (lang == "default" and nl_low == "hinglish" and not (_EXPLICIT_ENGLISH_RE.search(query or ""))):
        parts.append(HINGLISH_RESPONSE_INSTRUCTION)
    elif lang == "hindi":
        parts.append(HINDI_RESPONSE_INSTRUCTION)
    elif nl_low not in ("", "default", "english", "hinglish"):
        parts.append(build_native_language_instruction(native_language))
    else:
        parts.append(ENGLISH_RESPONSE_INSTRUCTION)

    if wants_simple_explanation(query) or (english_query and wants_simple_explanation(english_query)):
        parts.append(SIMPLE_LANGUAGE_INSTRUCTION)

    return "\n\n".join(parts)


# ==============================================================================
# Multilingual Understanding, Translation & Unintelligible Query Guardrail
# ==============================================================================

_UNICODE_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0900, 0x097F, "Hindi"),
    (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Punjabi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Oriya"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0400, 0x04FF, "Russian"),
    (0x3040, 0x30FF, "Japanese"),
    (0xAC00, 0xD7AF, "Korean"),
    (0x4E00, 0x9FFF, "Chinese"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0370, 0x03FF, "Greek"),
    (0x0590, 0x05FF, "Hebrew"),
]

_NON_ENGLISH_LATIN_MARKERS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[¿¡]|(?:\b(?:qué|cuáles|cuales|cómo|dónde|quién|cuánto|explica|resumen|habilidades|proyectos|este\s+documento)\b)", re.IGNORECASE), "Spanish"),
    (re.compile(r"(?:\b(?:qu'est[- ]ce|quels|quelles|comment|pourquoi|résumé|compétences|expliquez|ce\s+document)\b)|[œç]", re.IGNORECASE), "French"),
    (re.compile(r"(?:\b(?:was\s+ist|welche|warum|erkläre|zusammenfassung|fähigkeiten|dieses\s+dokument)\b)|ß", re.IGNORECASE), "German"),
    (re.compile(r"(?:\b(?:quais|qual\s+[ée]|sobre\s+o|o\s+que\s+[ée]|resumo|explique|este\s+documento)\b)|[ãõ]", re.IGNORECASE), "Portuguese"),
    (re.compile(r"(?:\b(?:che\s+cos['’]?[èe]|cosa\s+[èe]|spiega|riassunto|questo\s+documento)\b)", re.IGNORECASE), "Italian"),
]

_MULTILINGUAL_OVERVIEW_FALLBACK_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?:सारांश|किस\s*बारे|क्या\s*है|विषय|मुख्य\s*बिंदु|पूरा\s*विवरण|संक्षेप)"), "Summarize all main topics in this document"),
    (re.compile(r"(?:\bresumen\b|de\s+qué\s+trata|qué\s+es\s+esto|temas\s+principales)", re.IGNORECASE), "Summarize all main topics in this document"),
    (re.compile(r"(?:\brésumé\b|de\s+quoi\s+parle|qu'est[- ]ce\s+que\s+c'est)", re.IGNORECASE), "Summarize all main topics in this document"),
    (re.compile(r"(?:\bzusammenfassung\b|worum\s+geht\s+es|was\s+ist\s+das)", re.IGNORECASE), "Summarize all main topics in this document"),
    (re.compile(r"(?:\bresumo\b|sobre\s+o\s+que\s+[ée]|o\s+que\s+[ée]\s+isso)", re.IGNORECASE), "Summarize all main topics in this document"),
    (re.compile(r"(?:\briassunto\b|di\s+cosa\s+parla|cos['’]?[èe])", re.IGNORECASE), "Summarize all main topics in this document"),
]

_KEYBOARD_SMASH_RE = re.compile(r"(?:asdfg|qwert|zxcvb|hjkl|poiuy|lkjhg|mnbvc)", re.IGNORECASE)
_COMMON_ENGLISH_HINTS_RE = re.compile(
    r"\b(?:"
    r"the|a|an|is|are|was|were|be|been|being|have|has|had|do|does|did|"
    r"will|would|shall|should|can|could|may|might|must|"
    r"of|in|to|for|with|on|at|from|by|about|as|into|like|through|after|over|between|out|before|under|"
    r"i|me|my|we|our|you|your|he|him|his|she|her|it|its|they|them|their|"
    r"this|that|these|those|what|which|who|whom|whose|where|when|why|how|"
    r"all|any|both|each|few|more|most|other|some|such|no|not|only|same|so|than|too|very|"
    r"and|but|if|or|because|until|while|"
    r"hi|hello|hey|thanks|thank|good|bad|great|ok|okay|yes|please|help|"
    r"summarize|summary|explain|describe|list|find|show|give|check|compare|analyze|evaluate|define|"
    r"document|doc|pdf|file|report|resume|cv|page|section|module|topic|topics|details|"
    r"skills|experience|education|project|projects|candidate|engineering|pump|motor|valve|heat|exchanger|"
    r"temperature|pressure|flow|rate|efficiency|error|issue|problem|cause|solution|steps|table|row|cost|price|total"
    r")\b",
    re.IGNORECASE,
)
_TRANSLATION_CACHE: dict[str, "MultilingualAnalysis"] = {}
_TRANSLATION_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class MultilingualAnalysis:
    understood: bool
    detected_language: str
    english_query: str
    is_native_non_english: bool = False


def is_unintelligible_query(query: str) -> bool:
    """
    Fast deterministic filter for gibberish, keyboard smashes, corrupted mojibake,
    or pure punctuation queries that cannot be understood reliably.
    """
    q = (query or "").strip()
    if not q:
        return True
    if q.count("\ufffd") >= 2:
        return True

    # Must contain at least one letter or digit (any Unicode script)
    alnum_chars = [ch for ch in q if unicodedata.category(ch)[0] in ("L", "N")]
    if not alnum_chars:
        return True

    # Single repeated character spam (e.g., "aaaaaaa", "xxxxxx", "1111111")
    compact = "".join(alnum_chars).lower()
    if len(compact) >= 6 and len(set(compact)) <= 2:
        return True

    # Pure lowercase Latin keyboard smash / unpronounceable consonant strings
    if all(ord(c) < 128 for c in q):
        words = re.findall(r"[A-Za-z]+", q)
        if words:
            if any(_KEYBOARD_SMASH_RE.search(w) and w.islower() and len(w) >= 6 for w in words):
                return True
            if all(
                w.islower() and len(w) >= 7 and not any(v in w for v in "aeiouy")
                for w in words
            ):
                return True

    return False


def detect_query_script_language(query: str) -> Optional[str]:
    """Deterministically identify non-English script or unambiguous Latin-language markers."""
    q = (query or "").strip()
    if not q:
        return None

    counts: dict[str, int] = {}
    for ch in q:
        cp = ord(ch)
        if cp < 128:
            continue
        for start, end, lang_name in _UNICODE_SCRIPT_RANGES:
            if start <= cp <= end:
                counts[lang_name] = counts.get(lang_name, 0) + 1
                break
    if counts:
        return max(counts, key=lambda k: counts[k])

    for pat, lang_name in _NON_ENGLISH_LATIN_MARKERS:
        if pat.search(q):
            return lang_name
    return None


def needs_multilingual_translation(query: str) -> bool:
    """Return True when query likely uses a non-English language requiring translation for retrieval."""
    q = (query or "").strip()
    if not q:
        return False

    # Pure non-ASCII characters (ignoring common punctuation/currency symbols like ₹, °, ², —, ’)
    has_non_ascii_letters = any(
        ord(ch) > 127 and unicodedata.category(ch)[0] == "L"
        for ch in q
    )
    if has_non_ascii_letters:
        return True

    if any(pat.search(q) for pat, _ in _NON_ENGLISH_LATIN_MARKERS):
        return True

    # Romanized Hinglish phrasing also benefits from English retrieval translation
    if is_hinglish_query(q) and not _EXPLICIT_HINGLISH_RE.search(q):
        return True

    # Pure ASCII multi-word text lacking common English words may be an unaccented non-English language or gibberish
    ascii_words = re.findall(r"[A-Za-z]{2,}", q)
    if len(ascii_words) >= 2 and not _COMMON_ENGLISH_HINTS_RE.search(q) and not _EXPLICIT_HINGLISH_RE.search(q):
        return True

    return False


def _deterministic_multilingual_fallback(query: str, script_lang: Optional[str]) -> MultilingualAnalysis:
    """Fallback when LLM translator is unavailable or unconfigured."""
    if is_hinglish_query(query) and not script_lang:
        for pat, en_equiv in _MULTILINGUAL_OVERVIEW_FALLBACK_MAP:
            if pat.search(query):
                return MultilingualAnalysis(
                    understood=True,
                    detected_language="Hinglish",
                    english_query=en_equiv,
                    is_native_non_english=False,
                )
        q_low = query.lower()
        en_parts: list[str] = []
        if any(w in q_low for w in ("hire", "rakh", "lena", "ban", "banega", "role", "job", "fit")):
            en_parts.append("hire candidate resume skills qualifications suitability")
        if any(w in q_low for w in ("resume", "cv")):
            en_parts.append("resume")
        ascii_keep = [
            w for w in re.findall(r"[A-Za-z0-9_-]{2,}", query)
            if not _HINGLISH_LEXICON_RE.fullmatch(w) and w.lower() not in {"ye", "ka", "ki", "ke", "ko", "se", "me", "kr", "h", "ek", "hai"}
        ]
        en_text = " ".join([*ascii_keep, *en_parts]).strip() or query
        return MultilingualAnalysis(
            understood=True,
            detected_language="Hinglish",
            english_query=en_text,
            is_native_non_english=False,
        )

    for pat, en_equiv in _MULTILINGUAL_OVERVIEW_FALLBACK_MAP:
        if pat.search(query):
            ascii_tokens = " ".join(re.findall(r"[A-Za-z0-9_-]{2,}", query))
            en_text = f"{en_equiv} {ascii_tokens}".strip()
            return MultilingualAnalysis(
                understood=True,
                detected_language=script_lang or "Native",
                english_query=en_text,
                is_native_non_english=bool(script_lang),
            )

    if script_lang:
        ascii_tokens = re.findall(r"[A-Za-z0-9_-]{2,}", query)
        if ascii_tokens:
            return MultilingualAnalysis(
                understood=True,
                detected_language=script_lang,
                english_query=" ".join(ascii_tokens),
                is_native_non_english=True,
            )

    return MultilingualAnalysis(
        understood=False,
        detected_language=script_lang or "Unknown",
        english_query="",
        is_native_non_english=True,
    )


def translate_and_understand_query(
    query: str,
    translator_llm=None,
) -> MultilingualAnalysis:
    """
    Analyze and translate a non-English user query to English for retrieval while identifying
    its native language, or return understood=False if the query/language cannot be understood.
    """
    q = (query or "").strip()
    if is_unintelligible_query(q):
        return MultilingualAnalysis(understood=False, detected_language="Unknown", english_query="")

    if not needs_multilingual_translation(q):
        return MultilingualAnalysis(
            understood=True,
            detected_language="English",
            english_query=q,
            is_native_non_english=False,
        )

    if translator_llm is None:
        with _TRANSLATION_CACHE_LOCK:
            cached = _TRANSLATION_CACHE.get(q)
            if cached is not None:
                return cached

    script_lang = detect_query_script_language(q)

    # Check if usable LLM credentials exist (or explicit mock LLM supplied)
    llm = translator_llm
    if llm is None:
        try:
            from app.core.config import settings
            from langchain_openai import ChatOpenAI

            key = (settings.active_llm_api_key or "").strip()
            if key and not key.startswith(("nvapi-your", "your-", "sk-or-your")):
                kwargs = {}
                if "nvidia" in settings.active_llm_base_url:
                    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                llm = ChatOpenAI(
                    model=settings.LLM_MODEL,
                    api_key=key,
                    base_url=settings.active_llm_base_url,
                    temperature=0.0,
                    max_tokens=120,
                    request_timeout=12,
                    **kwargs,
                )
        except Exception:
            llm = None

    result: Optional[MultilingualAnalysis] = None
    if llm is not None:
        prompt = (
            "You are a strict multilingual query analyzer for a document QA system.\n"
            "Inspect the user query below:\n"
            "1. If the query is gibberish, nonsensical, corrupted text, or in a language/dialect you CANNOT clearly understand -> output EXACTLY:\n"
            "STATUS:UNUNDERSTOOD\n"
            "2. Otherwise output strictly these 3 lines:\n"
            "STATUS:OK\n"
            "LANG:<English name of the query language, e.g. Hindi, Spanish, French, Tamil, German, Hinglish, English>\n"
            "EN:<faithful English translation preserving all proper nouns, technical terms, numbers, and document intent>\n\n"
            f"Query: {q[:500]}"
        )
        try:
            resp = llm.invoke(prompt)
            raw = (getattr(resp, "content", None) or str(resp or "")).strip()
            upper = raw.upper()
            if "STATUS:UNUNDERSTOOD" in upper:
                result = MultilingualAnalysis(
                    understood=False,
                    detected_language=script_lang or "Unknown",
                    english_query="",
                    is_native_non_english=True,
                )
            elif "STATUS:OK" in upper:
                lang_match = re.search(r"^LANG:\s*(.+)$", raw, re.IGNORECASE | re.MULTILINE)
                en_match = re.search(r"^EN:\s*(.+)$", raw, re.IGNORECASE | re.MULTILINE)
                detected = (lang_match.group(1).strip() if lang_match else (script_lang or "English"))
                en_text = (en_match.group(1).strip() if en_match else "")
                if en_text:
                    if _EXPLICIT_ENGLISH_RE.search(q) and not _EXPLICIT_HINGLISH_RE.search(q):
                        effective_lang = "English"
                    elif is_hinglish_query(q):
                        effective_lang = "Hinglish"
                    elif detected.lower() == "hinglish":
                        effective_lang = "Hinglish"
                    else:
                        effective_lang = detected
                    is_non_eng = effective_lang.lower() not in ("english", "hinglish", "default")
                    result = MultilingualAnalysis(
                        understood=True,
                        detected_language=effective_lang,
                        english_query=en_text,
                        is_native_non_english=is_non_eng,
                    )
        except Exception:
            result = None

    if result is None:
        result = _deterministic_multilingual_fallback(q, script_lang)

    if translator_llm is None:
        with _TRANSLATION_CACHE_LOCK:
            if len(_TRANSLATION_CACHE) >= 256:
                _TRANSLATION_CACHE.clear()
            _TRANSLATION_CACHE[q] = result

    return result


def is_ununderstood_guardrail_response(answer: str) -> bool:
    """Detect if the LLM returned the Tarun ununderstood-query guardrail marker/phrase."""
    low = (answer or "").strip().lower()
    if not low:
        return False
    return (
        "guardrails defined by tarun" in low
        or "ununderstood_query" in low
        or "not able to understand the query due to my guardrails" in low
    )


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
    wants_simple_language: bool = False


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
        if ("resume" in low_name or "cv" in low_name) and re.search(r"\b(?:resume|cv)\b", query_lower):
            return True
        for tok in re.split(r"[\s_\-.]+", Path(str(name)).stem.lower()):
            if len(tok) >= 4 and tok not in _GENERIC_DOC_WORDS and re.search(rf"\b{re.escape(tok)}\b", query_lower):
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
    mentions_doc_noun_or_pronoun = bool(
        active_docs
        and re.search(r"\b(?:resume|cv|according\s+to\s+the)\b", q_clean, re.IGNORECASE)
    )
    is_referential_followup = bool(
        style_followup
        or has_referential_phrase
        or mentions_doc_noun_or_pronoun
        or (substantive_history and len(q_clean.split()) <= 8 and any(w in q_lower.split() for w in ("this", "that", "it", "they", "them", "those", "these", "he", "him", "his", "she", "her", "more", "why", "how", "details", "aur", "isko", "iska", "iski")))
    )

    is_broad = is_overview or is_evaluative or is_eng or mentions_doc or style_followup or mentions_doc_noun_or_pronoun or (bool(substantive_history) and is_referential_followup)
    has_doc_signal = (
        is_overview
        or mentions_doc
        or mentions_doc_noun_or_pronoun
        or (style_followup and (bool(active_docs) or bool(substantive_history)))
        or (has_referential_phrase and (is_evaluative or is_eng or bool(substantive_history) or bool(active_docs)))
    )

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
        wants_simple_language=wants_simple_explanation(q_clean),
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

    # Strip style/language modifiers ("in hinglish", "in simple language") before retrieval
    retrieval_q = question
    if intent.response_language in ("hinglish", "hindi") or intent.wants_simple_language:
        cleaned_q = question
        for pat in _STYLE_CLAUSE_PATTERNS[:3]:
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
