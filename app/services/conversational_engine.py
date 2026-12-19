"""
Zero-API Conversational Intent Engine.
Intercepts all generic small-talk, status inquiries, greetings, bot-identity,
capabilities, courtesy, and help questions in-memory in < 0.0005 seconds (0.5ms)
with ZERO external API calls, ZERO network latency, and ZERO credit consumption.
"""

import re
from typing import Optional


def normalize_query(query: str) -> str:
    """
    Strip punctuation and extra whitespace, converting to lower case.
    Apostrophes are removed directly so 'how's' -> 'hows', 'what's' -> 'whats'.
    """
    cleaned = re.sub(r"['’`]", "", query)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


# Intent patterns mapped to deterministic, professional Markdown responses
INTENT_PATTERNS = [
    # 1. Compound Greeting & Status ("hey how are you", "hello how are you doing", "hi how's it going")
    {
        "id": "compound_greeting_status",
        "patterns": [
            r"^(hey|hi|hello|greetings)\s+(there\s+)?(how\s+are\s+you|how\s+r\s+u|how\s+are\s+things|how\s+is\s+it\s+going|hows\s+it\s+going|how\s+do\s+you\s+do|how\s+are\s+you\s+doing|whats\s+up|what\s+is\s+up)(\s+(today|there|doing))?$",
            r"\b(hey|hi|hello)\s+(how\s+are\s+you|how\s+r\s+u|how\s+are\s+things|how\s+is\s+it\s+going|hows\s+it\s+going|how\s+are\s+you\s+doing)\b",
        ],
        "response": (
            "Hey there! I'm doing great and fully operational. 😊\n\n"
            "I'm ready to help you analyze your documents, evaluate resumes, "
            "or solve engineering problems across CS, Mechanical, Civil, Chemical, and Electrical domains. "
            "What would you like to explore today?"
        ),
    },

    # 2. Pure Status Inquiries ("how are you", "how are you doing", "how's it going", "how are things", "what's up")
    {
        "id": "status_inquiry",
        "patterns": [
            r"^(how\s+are\s+you|how\s+r\s+u|how\s+do\s+you\s+do|how\s+are\s+things|how\s+is\s+it\s+going|hows\s+it\s+going|how\s+are\s+you\s+doing|whats\s+up|what\s+is\s+up|sup)(\s+(today|doing|there|doing\s+today))?$",
            r"\b(how\s+are\s+you|how\s+are\s+you\s+doing|how\s+is\s+it\s+going|hows\s+it\s+going)\b",
            r"^(?:kya\s+haal\s+hai|kaise\s+ho|kaise\s+hai|sab\s+badhiya|kya\s+chal\s+raha\s+hai)(?:\s+(?:bhai|bro|yaar|dost))?$",
        ],
        "response": (
            "I'm doing well, thank you for asking! 🚀\n\n"
            "I am ready to help you with your documents and technical tasks. "
            "Feel free to upload a document on the left sidebar, or ask me an engineering question directly!"
        ),
    },

    # 3. Developer & Creator ("who developed you", "who is your developer", "who created you", "who made you", "who built this project", etc.)
    {
        "id": "developer_and_creator",
        "patterns": [
            r"^(who\s+developed\s+you|who\s+is\s+your\s+developer|who\s+are\s+your\s+developers|who\s+created\s+you|who\s+is\s+your\s+creator|who\s+made\s+you|who\s+built\s+you|who\s+designed\s+you|who\s+coded\s+you|who\s+wrote\s+you|who\s+is\s+the\s+developer|who\s+is\s+the\s+creator|who\s+is\s+the\s+author|who\s+made\s+this|who\s+built\s+this|who\s+developed\s+this|who\s+created\s+this|who\s+built\s+this\s+project|who\s+developed\s+this\s+project|who\s+made\s+this\s+project|who\s+made\s+this\s+app|who\s+built\s+this\s+app|who\s+developed\s+this\s+app|who\s+is\s+behind\s+this|tell\s+me\s+about\s+your\s+developer|tell\s+me\s+about\s+your\s+creator|who\s+is\s+tarun|is\s+tarun\s+your\s+developer|is\s+tarun\s+your\s+creator|whose\s+project\s+is\s+this)$",
            r"\b(who\s+developed\s+you|who\s+is\s+your\s+developer|who\s+created\s+you|who\s+is\s+your\s+creator|who\s+made\s+you|who\s+built\s+you|who\s+developed\s+this\s+project|who\s+built\s+this\s+project|who\s+made\s+this\s+project|tell\s+me\s+about\s+your\s+developer|who\s+is\s+the\s+author)\b",
            r"\b(developed\s+by\s+whom|created\s+by\s+whom|made\s+by\s+whom|built\s+by\s+whom)\b",
        ],
        "response": (
            "I was developed by **Tarun**, a B.Tech Computer Science (Data Science and AI) specialist and final-year student. 🎓💻\n\n"
            "Tarun designed and engineered this platform (**TYRION-2.0**) to solve personal workflows and real-world engineering problems across multiple disciplines (CS, Mechanical, Civil, Chemical, and Electrical), combining deep document intelligence, high-speed semantic retrieval, and technical problem-solving."
        ),
    },

    # 4. Purpose & Identity ("what is your purpose", "who are you", "what is your role", "tell me about yourself")
    {
        "id": "purpose_and_identity",
        "patterns": [
            r"^(what\s+is\s+your\s+purpose|whats\s+your\s+purpose|what\s+is\s+your\s+role|whats\s+your\s+role|who\s+are\s+you|what\s+are\s+you|what\s+is\s+your\s+name|whats\s+your\s+name|what\s+are\s+you\s+called|tell\s+me\s+about\s+yourself|what\s+is\s+this\s+app|what\s+is\s+this\s+project|what\s+is\s+tyrion|what\s+does\s+tyrion\s+do|why\s+were\s+you\s+created)$",
            r"\b(what\s+is\s+your\s+purpose|whats\s+your\s+purpose|what\s+is\s+your\s+role|whats\s+your\s+role|who\s+are\s+you|tell\s+me\s+about\s+yourself|what\s+is\s+your\s+name|whats\s+your\s+name)\b",
        ],
        "response": (
            "I am **TYRION-2.0**, an AI-powered Enterprise Knowledge & Industrial Intelligence Assistant developed by **Tarun**, a B.Tech Computer Science (Data Science and AI) specialist and final-year student. 🎓💻\n\n"
            "Tarun built this project for personal workflows and engineering-related problem-solving across technical domains.\n\n"
            "### 🎯 Core Capabilities:\n"
            "- 📄 **Document Intelligence:** Ingest, parse, and search technical PDFs, Word docs, CSVs, and notes with exact page citations.\n"
            "- ⚙️ **Engineering Problem-Solving:** Provide solutions, governing equations ($...$), and boundary conditions across CS, Mechanical, Civil, Chemical, and Electrical engineering.\n"
            "- 🔍 **Industrial Troubleshooting:** Diagnose faults and equipment failures using Root Cause Analysis (RCA) and compliance standards (ASME, IEEE, IS, ISO).\n"
            "- 👤 **Candidate Evaluation:** Perform structured resume assessments and hiring feasibility breakdowns.\n\n"
            "You can upload your documents in the sidebar or ask technical questions right here!"
        ),
    },

    # 4. Capabilities & Features ("what can you do", "what do you do", "what are your features", "what can i ask")
    {
        "id": "capabilities",
        "patterns": [
            r"^(what\s+can\s+you\s+do|what\s+do\s+you\s+do|what\s+can\s+i\s+ask(\s+you)?|what\s+are\s+your\s+capabilities|what\s+are\s+your\s+features|how\s+can\s+you\s+help(\s+me)?|how\s+can\s+you\s+assist(\s+me)?|what\s+documents\s+can\s+you\s+read|what\s+file\s+types\s+do\s+you\s+support)$",
            r"\b(what\s+can\s+you\s+do|what\s+are\s+your\s+capabilities|what\s+are\s+your\s+features)\b",
        ],
        "response": (
            "Here is what I can do for you:\n\n"
            "1. **Document Q&A:** Upload any technical document, report, or resume, and ask questions. I retrieve exact excerpts with page citations.\n"
            "2. **Engineering Calculations:** Ask questions involving formulas, derivations, design standards, and technical specifications.\n"
            "3. **Zero-Cost Conversations:** Common conversational questions and greetings respond instantly without wasting any API credits.\n"
            "4. **Multi-Format Ingestion:** Supports PDF, DOCX, PPTX, TXT, MD, CSV, XLSX, and images (PNG/JPG/WEBP/TIFF/BMP).\n"
            "5. **Multilingual & Hinglish Support:** Ask in **English**, **Romanized Hinglish**, or major **native languages** (Hindi, Spanish, French, German, Tamil, Bengali, Japanese, Arabic, etc.) and receive grounded answers in your language.\n\n"
            "Try uploading a document on the left, or ask me an engineering query!"
        ),
    },

    # 4b. Assistant Multilingual Capabilities (Hinglish & English; strictly checks assistant/you, never candidate resumes)
    {
        "id": "language_capabilities_hinglish",
        "patterns": [
            r"\b(?:kitni|kitne|kaun\s*si|kaunsi|konsi|kya)\b.{0,25}\b(?:languages?|bhasha(?:yein|en)?|zubaan)\b.{0,25}\b(?:bol|samajh|sakte|sakti|skte|aati|jaante|support)\b",
            r"\b(?:kya|aap|tum)\b.{0,15}\b(?:hindi|hinglish|english|spanish|french|tamil|bengali|marathi|native|multiple|multi)\b.{0,20}\b(?:bol|samajh|baat|likh)\s+(?:sakte|skte|sakti|paoge|pate)\b",
        ],
        "response": (
            "Main **TYRION-2.0** hoon (developed by **Tarun**), aur main **multilingual Q&A** support karta hoon! 🌍\n\n"
            "- **English & Hinglish:** English questions ka answer strictly **English** mein aur Romanized Hinglish questions (jaise *\"Toh kya isko hire kr sakte hai ?\"* ya *\"in hinglish\"*) ka answer proper **Romanized Hinglish** mein milta hai.\n"
            "- **Native Languages:** Aap **Hindi (हिन्दी), Spanish, French, German, Portuguese, Italian, Tamil, Telugu, Bengali, Marathi, Gujarati, Punjabi, Arabic, Japanese, Korean, Chinese** aur kai dusri major languages mein sawal puch sakte hain — main usi language mein document-grounded answer dunga.\n"
            "- **Guardrail:** Agar query bilkul unintelligible ho ya koi unknown dialect ho jisme hallucination ka risk ho, toh main **Tarun ke guardrails** ke hisab se aapse English mein puchne ke liye kahunga."
        ),
    },
    {
        "id": "language_capabilities",
        "patterns": [
            r"\b(?:how\s+many|what|which)\s+(?:different\s+)?languages?\s+(?:can|do|does)\s+(?:you|u|tyrion|this\s+(?:ai|bot|assistant|system|app|rag))\b",
            r"\b(?:can|do)\s+(?:you|u)\s+(?:speak|understand|talk\s+in|write\s+in|reply\s+in|respond\s+in|answer\s+in|support|handle)\s+(?:(?:multiple|many|other|different|native|foreign|indian|all|any)\s+)?languages?\b",
            r"\b(?:can|do)\s+(?:you|u)\s+(?:speak|understand|talk\s+in)\s+(?:hindi|hinglish|spanish|french|german|portuguese|italian|tamil|telugu|bengali|marathi|gujarati|punjabi|kannada|malayalam|arabic|japanese|korean|chinese|russian)\b",
            r"\b(?:are\s+(?:you|u)|is\s+(?:tyrion|this\s+(?:ai|bot|assistant)))\s+multi[- ]?lingual\b",
            r"\b(?:what|which)\s+languages?\s+(?:are|is)\s+supported\b",
        ],
        "response": (
            "I am **TYRION-2.0**, developed by **Tarun**, and I support **multilingual document Q&A**! 🌍\n\n"
            "- **English & Hinglish:** I reply strictly in **English** for English questions, and in **Romanized Hinglish** (Latin script only) when you write in Hinglish or explicitly ask for Hinglish.\n"
            "- **Native Languages:** You can ask questions in major native languages and scripts — including **Hindi (हिन्दी), Spanish, French, German, Portuguese, Italian, Tamil, Telugu, Bengali, Marathi, Gujarati, Punjabi, Kannada, Malayalam, Arabic, Japanese, Korean, Chinese**, and more — and I will understand your query and answer **strictly in your language**.\n"
            "- **Anti-Hallucination Guardrail:** If a query is unintelligible or in an unrecognized language/dialect I cannot reliably understand without guessing, I will ask you to use **English** due to the guardrails defined by **Tarun**."
        ),
    },

    # 5. Help & Quick Start ("help", "help me", "how to use", "instructions", "guide me")
    {
        "id": "help_and_guide",
        "patterns": [
            r"^(help|help\s+me|how\s+to\s+use|how\s+do\s+i\s+use|how\s+do\s+i\s+use\s+this|instructions|guide\s+me|where\s+do\s+i\s+start|what\s+can\s+i\s+do\s+here)$",
        ],
        "response": (
            "### 🛠️ Quick Start Guide:\n\n"
            "1. **Upload Documents:** Use the left sidebar to select your files (PDF, DOCX, CSV, etc.) and click **Upload & Index**.\n"
            "2. **Ask Questions:** Type your question in the chat bar below. I will search through your documents and provide answers with page citations.\n"
            "3. **Engineering Queries:** Even without documents uploaded, feel free to ask technical concepts, formulas, or troubleshooting steps!"
        ),
    },

    # 6. Courtesy & Acknowledgments ("thanks", "thank you", "cool", "awesome", "great", "ok", "got it")
    {
        "id": "courtesy_thanks",
        "patterns": [
            r"\b(thanks|thank\s+you|thanku|thx|appreciate\s+it|shukriya|dhanyawad|dhanyavaad)\b",
            r"^(ok|okay|cool|awesome|great|nice|perfect|got\s+it|sounds\s+good|alright|fine|theek\s+hai|thik\s+hai|sahi\s+hai|mast|badiya|badhiya)$",
        ],
        "response": (
            "You're very welcome! 😊 Feel free to ask any other questions or upload more documents whenever you're ready."
        ),
    },

    # 7. Casual Humor ("tell me a joke", "say something funny", "make me laugh")
    {
        "id": "casual_humor",
        "patterns": [
            r"\b(tell\s+me\s+a\s+joke|make\s+me\s+laugh|say\s+something\s+funny|tell\s+a\s+joke)\b",
        ],
        "response": (
            "Why do programmers prefer dark mode? 💻\n\n"
            "Because light attracts bugs! 🐛😄\n\n"
            "How can I assist you with your documents or engineering problems today?"
        ),
    },

    # 9. AI / Bot Identity ("are you an ai", "are you a bot", "are you human", "what model are you")
    {
        "id": "ai_bot_identity",
        "patterns": [
            r"\bare\s+you\s+(an\s+ai|a\s+bot|a\s+robot|human|real)\b",
            r"\b(what\s+model\s+are\s+you|what\s+llm\s+are\s+you|what\s+llm)\b",
        ],
        "response": (
            "Yes, I am **TYRION-2.0**, an AI assistant developed by **Tarun**, a B.Tech CS (Data Science and AI) specialist and final-year student. "
            "I combine semantic vector search with large language model reasoning to deliver accurate, grounded technical answers for personal workflows and engineering problem-solving."
        ),
    },

    # 9. Farewells ("bye", "goodbye", "see you", "take care", "good night")
    {
        "id": "farewell",
        "patterns": [
            r"\b(bye|goodbye|see\s+you|cya|adios|take\s+care|good\s+night|have\s+a\s+nice\s+day)\b",
        ],
        "response": (
            "Goodbye! Have a great day, and feel free to return whenever you need assistance analyzing documents or solving engineering problems! 👋"
        ),
    },

    # 10. Simple Direct Greetings ("hi", "hello", "hey", "good morning")
    {
        "id": "simple_greeting",
        "patterns": [
            r"^(hi|hello|hey|hola|howdy|greetings|namaste|namaskar|hello\s+bhai|hi\s+bhai|hey\s+bhai|good\s+morning|good\s+afternoon|good\s+evening)$",
            r"^(hi|hello|hey)\s+(there|buddy|assistant|friend|bro|yaar)$",
        ],
        "response": (
            "Hello! I am your RAG & Industrial Intelligence Assistant. "
            "How can I help you analyze your documents or solve a technical problem today?"
        ),
    },

    # 11. Explicit TYRION-2.0 Architecture & RAG Project Questions
    {
        "id": "tyrion_architecture_and_usage",
        "patterns": [
            r"\b(?:how\s+does|explain|describe|tell\s+me\s+about)\s+(?:tyrion|this\s+(?:rag|app|chatbot|assistant|system|ai))\b",
            r"\b(?:what\s+(?:tech\s*stack|architecture|models?|database|retriever|embeddings?)\s+does\s+(?:tyrion|this\s+(?:rag|app|project|system))\s+use)\b",
            r"\b(?:how\s+(?:do\s+i|can\s+i)\s+(?:upload|paste|drag|use|delete)\s+(?:files?|documents?|images?|screenshots?))\b",
        ],
        "response": (
            "### ⚙️ How **TYRION-2.0** Works\n\n"
            "TYRION-2.0 is a hybrid Retrieval-Augmented Generation (RAG) system built by **Tarun**:\n"
            "- **Ingestion & Vision:** Extracts structured text and tables from PDFs, DOCX, PPTX, XLSX, CSV, TXT, MD, and images (PNG, JPG, WEBP, TIFF, BMP) via Gemini Vision & local OCR.\n"
            "- **Hybrid Retrieval:** Combines **Pinecone Serverless** dense vector search (`models/gemini-embedding-001`, 3072d) with local **Okapi BM25** keyword search merged using **Reciprocal Rank Fusion (RRF)**.\n"
            "- **Upload Shortcuts:** Click **`+`**, drag & drop any file, or paste screenshots directly with **`Ctrl+V`** inside the chat box (or use the left sidebar uploader).\n"
            "- **Private Sessions:** Every browser tab runs in an isolated session (`session_id` + token) so your files stay private and auto-expire after 2 hours of inactivity."
        ),
    },
]

# Matched ONLY when no user documents are uploaded (avoids hijacking questions about an uploaded project report)
_NO_DOCS_PROJECT_PATTERNS = [
    re.compile(
        r"\b(?:tell\s+me\s+about|explain|describe|how\s+does|what\s+is)\s+(?:this|the|your)\s+project\b",
        re.IGNORECASE,
    ),
]


def match_conversational_intent(query: str, has_documents: bool = False) -> Optional[dict]:
    """
    Check if a query matches any zero-API conversational intent.
    When documents are uploaded, generic "this project" queries route to RAG so they
    can inspect the uploaded report instead of answering about TYRION itself.
    Returns dict with 'id' and 'response' if matched, or None.
    """
    clean = normalize_query(query)

    if not clean:
        return {
            "id": "empty_query",
            "response": "Hello! How can I assist you today? Please ask a question or upload a document to get started.",
        }

    for entry in INTENT_PATTERNS:
        for pat in entry["patterns"]:
            if re.search(pat, clean):
                return {
                    "id": entry["id"],
                    "response": entry["response"],
                }

    if not has_documents:
        for pat in _NO_DOCS_PROJECT_PATTERNS:
            if pat.search(clean):
                arch = next(e for e in INTENT_PATTERNS if e["id"] == "tyrion_architecture_and_usage")
                return {
                    "id": "tyrion_project_overview",
                    "response": arch["response"],
                }

    return None


# Post-retrieval social & emotional tone patterns:
# Evaluated ONLY AFTER document retrieval confirms the phrase is not part of an uploaded document.
POST_RETRIEVAL_TONE_PATTERNS = [
    {
        "id": "tone_praise_appreciation",
        "tone": "positive",
        "patterns": [
            r"\b(?:good|great|nice|awesome|amazing|fantastic|wonderful|excellent|brilliant|superb)\s+(?:job|work|one|answer|response|effort|stuff)\b",
            r"\b(?:well\s+done|nicely\s+done|nailed\s+it|spot\s+on|you\s+rock|kudos|bravo|respect|chef(?:'s)?\s+kiss)\b",
            r"\b(?:very\s+helpful|super\s+helpful|that\s+helped|helped\s+a\s+lot|saved\s+my\s+day|love\s+(?:this|it)|appreciated)\b",
            r"\b(?:badiya|badhiya|shabaash|bahut\s+accha|bohot\s+acha|kamaal\s+ka)\b",
            r"^(?:impressive|brilliant|superb|fantastic|excellent|wonderful|amazing|gg|good\s+bot)(?:\s+(?:bro|man|buddy|friend|ai|tyrion))?$",
        ],
        "response": "Thank you! Glad that helped 😊 Feel free to ask another question or upload more files anytime.",
    },
    {
        "id": "tone_frustration_anger",
        "tone": "frustrated",
        "patterns": [
            r"\b(?:useless|stupid|dumb|idiot|trash|garbage|pathetic|terrible|horrible|awful|sucks?|worst|broken)\b",
            r"\b(?:annoying|frustrating|frustrated|irritating|ridiculous|nonsense|bullshit|wtf|what\s+the\s+hell|shut\s+up|hate\s+this|waste\s+of\s+time|disappointed)\b",
            r"\b(?:wrong\s+answer|bad\s+answer|bad\s+job|poor\s+response|not\s+helpful|not\s+working|makes\s+no\s+sense|not\s+making\s+sense)\b",
            r"\b(?:didnt\s+understand|not\s+understanding|wrong\s+with\s+you|cant\s+even\s+understand|messing\s+up)\b",
            r"\b(?:bakwas|bekaar|faltu|samajh\s+(?:nahi|nhi)\s+aaya|galat\s+(?:answer|jawaab))\b",
        ],
        "response": (
            "I hear your frustration, and I'm sorry that missed the mark. "
            "Share the specific question or section you're looking at, and I'll give you a clearer, direct answer."
        ),
    },
    {
        "id": "tone_casual_acknowledgment_banter",
        "tone": "casual",
        "patterns": [
            r"^(?:makes\s+sense|gotcha|understood|fair\s+enough|noted|oh\s+okay|oh\s+i\s+see|i\s+see|alright\s+then|okay\s+then|achha|accha|samajh\s+gaya|samjha)\b",
            r"^(?:no\s+worries|no\s+problem|np|never\s+mind|nvm|all\s+good|its\s+fine|thats\s+fine|fine\s+then|koi\s+baat\s+nahi|chalo\s+theek)\b",
            r"^(?:just\s+(?:testing|checking)|testing(?:\s+123)?|are\s+you\s+there|you\s+there|hello\s+there|hey\s+man|hey\s+bro|yo|sup|heya)\b",
            r"^(?:good\s+night|sweet\s+dreams|catch\s+you\s+later|cheers|lol|lmao|haha+|wow+|hmm+)(?:\s+(?:bro|man|buddy|friend))?$",
        ],
        "response": "Got it! Let me know whenever you want to dive into your documents or ask another question.",
    },
]

_FACTUAL_OPENER_PATTERN = re.compile(
    r"^(?:who\s+(?:is|was|are|were|won|invented|founded|wrote|created|discovered|built)|"
    r"when\s+(?:did|was|were|will)|where\s+(?:is|are|was|were)|"
    r"how\s+(?:many|much|tall|old|far|long|fast|heavy|to\s+(?:bake|cook|make|play))|"
    r"what\s+(?:is|was|are|were)\s+the\s+(?:capital|population|currency|recipe|score|weather|price|distance|date|winner|rule|height|age)|"
    r"write\s+(?:a|an|me)\s+(?:poem|story|essay|song|letter|code|script)|"
    r"translate\b|bake\b|cook\b|recipe\s+for\b)",
    re.IGNORECASE,
)

_FIRST_OR_SECOND_PERSON_SOCIAL = re.compile(
    r"\b(?:i|im|ive|me|my|you|your|youre|thanks|thank|sorry|bro|man|buddy|friend|"
    r"angry|upset|mad|annoyed|happy|glad|appreciate|great|good|bad|feel|feeling)\b",
    re.IGNORECASE,
)


def match_post_retrieval_tone(query: str) -> Optional[dict]:
    """
    Zero-token classifier for social/emotional remarks (praise, frustration/anger, casual banter)
    invoked AFTER document retrieval confirms the phrase is not grounded document content.
    """
    clean = normalize_query(query)
    if not clean:
        return None

    for entry in POST_RETRIEVAL_TONE_PATTERNS:
        for pat in entry["patterns"]:
            if re.search(pat, clean):
                return {
                    "id": entry["id"],
                    "tone": entry["tone"],
                    "response": entry["response"],
                }
    return None


def looks_like_external_factual_query(query: str) -> bool:
    """
    Quickly reject clear external trivia/factual prompts at zero LLM cost before invoking
    any conversational classifier (e.g., "Who is the father of Nation?").
    """
    clean = normalize_query(query)
    if not clean:
        return True
    if _FACTUAL_OPENER_PATTERN.search(clean):
        return True

    words = clean.split()
    has_qmark = "?" in (query or "")
    # Long factual questions without personal/emotional conversation cues belong to Out-of-Domain
    if has_qmark and len(words) >= 6 and not _FIRST_OR_SECOND_PERSON_SOCIAL.search(clean):
        return True
    if len(words) >= 12 and not _FIRST_OR_SECOND_PERSON_SOCIAL.search(clean):
        return True
    return False
