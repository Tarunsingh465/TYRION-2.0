# 📊 TYRION-2.0 Unified Benchmark & V2 Evaluation Report

**Experiment ID**: `EXP-V2-1796205194` | **Phase**: `4.0-v2` | **Git Commit**: `8a9c721`
**Executed (UTC)**: `2026-12-02T09:53:14.294890+00:00` | **Host**: `Windows 10 (AMD64, 4 logical cores)`
**Embedding Model**: `models/gemini-embedding-001` | **Vector Index**: Pinecone Serverless (`cosine`)

---

## 1. Executive Summary

This report supersedes legacy Phase 3.1 evaluation snapshots with a fresh full-system benchmark covering:
1. **Calibrated Industrial Information Retrieval (`N=50`):** 35 Development queries + 15 Held-Out Test queries across 10 industrial specifications using canonical deterministic chunk IDs (`{file_name}_{strategy}_{index}`).
2. **Optimal Threshold Selection ($\tau^* = 0.65$):** Development-split grid calibration over $\tau \in [0.50, 0.75]$ selects $\tau^* = 0.65$ with zero parameter leakage onto the Held-Out Test split.
3. **End-to-End V2 Production Feature Suite (`N=36` checks):** Automated verification of Vector/Scanned PDF extraction (`pypdfium2` + Gemini `RECITATION` -> NVIDIA NIM VL failover + SHA-256 disk caching), Document-Overview & indirect *"whole detail"* / referential follow-ups, Post-Retrieval Tone-Aware Conversation (*"Good Job"*, frustration de-escalation, zero-token trivia guard), Security Guardrails & Session Isolation, and UI Metadata Contracts—achieving **36/36 (100.0%) pass rate** at **0 API tokens**.

---

## 2. Similarity Threshold Calibration (Dev Split, $N=35$)

| Candidate Cutoff ($\tau$) | Answerable Hit Rate@5 | Unanswerable CAR | Unanswerable FRR | Retrieval Precision | Balanced F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.50** | 100.0% | 0.0% | 100.0% | 74.3% | 0.0000 |
| **0.55** | 100.0% | 11.1% | 88.9% | 76.5% | 0.2000 |
| **0.60** | 100.0% | 88.9% | 11.1% | 96.3% | 0.9412 |
| **0.65** ⭐ | 100.0% | 100.0% | 0.0% | 100.0% | 1.0000 |
| **0.70** | 100.0% | 100.0% | 0.0% | 100.0% | 1.0000 |
| **0.75** | 88.5% | 100.0% | 0.0% | 100.0% | 0.9388 |

---

## 3. Retrieval Benchmark: Development Split ($N=35$)

| Pipeline | Hit Rate@5 [95% CI] | Precision@5 | Recall@5 | MRR | nDCG@5 | Correct Abstention (CAR) | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Semantic (Pinecone, τ=0.65)** | **1.0000** [1.00, 1.00] | 0.2000 | 1.0000 | 0.9808 | 0.9858 | 100.0% (FRR 0.0%) | 861.98 ms |
| **BM25 Sparse (Medium)** | **0.7308** [0.54, 0.88] | 0.1462 | 0.7308 | 0.6538 | 0.6740 | 100.0% (FRR 0.0%) | 0.15 ms |
| **Hybrid RRF (Dense + BM25, k=60, τ=0.65)** | **1.0000** [1.00, 1.00] | 0.2000 | 1.0000 | 0.7756 | 0.8338 | 100.0% (FRR 0.0%) | 862.49 ms |

---

## 4. Generalization Benchmark: Held-Out Test Split ($N=15$)

| Pipeline | Hit Rate@5 [95% CI] | Precision@5 | Recall@5 | MRR | nDCG@5 | Correct Abstention (CAR) | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Semantic (Pinecone, τ=0.65)** | **1.0000** [1.00, 1.00] | 0.2000 | 1.0000 | 0.9545 | 0.9664 | 100.0% (FRR 0.0%) | 861.98 ms |
| **BM25 Sparse (Medium)** | **0.7273** [0.45, 0.91] | 0.1455 | 0.7273 | 0.6818 | 0.6937 | 100.0% (FRR 0.0%) | 0.13 ms |
| **Hybrid RRF (Dense + BM25, k=60, τ=0.65)** | **1.0000** [1.00, 1.00] | 0.2000 | 1.0000 | 0.7348 | 0.8021 | 100.0% (FRR 0.0%) | 862.47 ms |

---

## 5. Granular Stage Latency Decomposition (ms)

| Pipeline | Query Prep (Local) | Embedding (Cloud) | Pinecone (Cloud) | BM25 (Local) | RRF Fusion (Local) | Total Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Semantic (Pinecone, τ=0.65)** | 0.002 | 689.58 | 172.40 | 0.000 | 0.000 | 861.98 |
| **BM25 Sparse (Medium)** | 0.001 | 0.00 | 0.00 | 0.153 | 0.000 | 0.15 |
| **Hybrid RRF (Dense + BM25, k=60, τ=0.65)** | 0.000 | 689.58 | 172.40 | 0.133 | 0.373 | 862.49 |

---

## 6. Chunk Size Sensitivity (Dev Split)

| Preset | Precision@5 | Recall@5 | Hit Rate@5 | MRR | nDCG@5 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small** | 0.1154 | 0.5769 | 0.5769 | 0.4244 | 0.4631 | 0.07 ms |
| **Medium** | 0.1462 | 0.7308 | 0.7308 | 0.6538 | 0.6740 | 0.17 ms |
| **Large** | 0.1846 | 0.9231 | 0.9231 | 0.8205 | 0.8471 | 0.14 ms |

---

## 7. V2 Feature Suite Evaluation (36/36 Passed · 0 Tokens)

### Per-Pillar Summary
| Capability Pillar | Checks | Passed | Pass Rate | Mean Latency | API Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multimodal & Scanned PDF Vision** | 6 | 6 | 100.0% | 105.81 ms | 0 |
| **Query Understanding & Referential Routing** | 10 | 10 | 100.0% | 0.77 ms | 0 |
| **Cross-Page Synthesis & Answer Preservation** | 4 | 4 | 100.0% | 30.40 ms | 0 |
| **Tone-Aware Conversation & Trivia Safety** | 6 | 6 | 100.0% | 8.81 ms | 0 |
| **Security Guardrails & Multi-Tenant Isolation** | 6 | 6 | 100.0% | 424.21 ms | 0 |
| **Frontend Contracts & Metadata API** | 4 | 4 | 100.0% | 202.45 ms | 0 |

### Complete Check Matrix
| Check ID | Pillar | Feature Evaluated | Verdict | Latency | Verification Outcome |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `V2-VIS-01` | Multimodal & Scanned PDF Vision | Vector-Outlined PDF Full-Page Rendering | ✅ PASS | 334.03 ms | pypdfium2 rendered 0-text vector PDF page cleanly -> scanned_page_vision |
| `V2-VIS-02` | Multimodal & Scanned PDF Vision | Gemini RECITATION -> NVIDIA NIM VL Failover | ✅ PASS | 63.06 ms | Gemini RECITATION detected in 1 call -> immediate NIM VL failover |
| `V2-VIS-03` | Multimodal & Scanned PDF Vision | SHA-256 Vision Disk Cache Persistence | ✅ PASS | 4.38 ms | Binary normalized_jpeg_bytes stripped; disk JSON SHA-256 cache hit verified |
| `V2-VIS-04` | Multimodal & Scanned PDF Vision | Image Magic-Byte Validation & Spoof Blocking | ✅ PASS | 0.02 ms | Valid PNG accepted; disguised PE/MZ binary rejected |
| `V2-VIS-05` | Multimodal & Scanned PDF Vision | Proportional Image Resolution Downscaling | ✅ PASS | 229.97 ms | 3000x1500 image downscaled proportionally to 2048x1024 |
| `V2-VIS-06` | Multimodal & Scanned PDF Vision | Per-Upload Vision API Budget Enforcement | ✅ PASS | 3.40 ms | Per-upload (5) & daily budget guardrails block runaway API spend |
| `V2-QU-01` | Query Understanding & Referential Routing | Overview: 'What is this document talking about ?' | ✅ PASS | 3.79 ms | Assertion passed |
| `V2-QU-02` | Query Understanding & Referential Routing | Overview: 'Explain all the topics in the Document ?' | ✅ PASS | 0.37 ms | Assertion passed |
| `V2-QU-03` | Query Understanding & Referential Routing | Syllabus Module: 'List all the topics in Module 1' | ✅ PASS | 0.33 ms | Assertion passed |
| `V2-QU-04` | Query Understanding & Referential Routing | Indirect Request: 'give me the whole detail' | ✅ PASS | 0.29 ms | Assertion passed |
| `V2-QU-05` | Query Understanding & Referential Routing | Cross-Section Relation: 'How do these sections relate to each other?' | ✅ PASS | 0.34 ms | Assertion passed |
| `V2-QU-06` | Query Understanding & Referential Routing | Referential + Typo: 'So is this relevent for research ?' | ✅ PASS | 0.91 ms | Assertion passed |
| `V2-QU-07` | Query Understanding & Referential Routing | Active Filename Reference: 'Tell me about the AI report' | ✅ PASS | 0.37 ms | Assertion passed |
| `V2-QU-08` | Query Understanding & Referential Routing | Page Locator Query: 'What is on page 2?' | ✅ PASS | 0.41 ms | Assertion passed |
| `V2-QU-09` | Query Understanding & Referential Routing | Negative Control: Narrow Policy Query Stays Standard (tau=0.65) | ✅ PASS | 0.57 ms | Assertion passed |
| `V2-QU-10` | Query Understanding & Referential Routing | Negative Control: External Person Not Misclassified as Doc Overview | ✅ PASS | 0.34 ms | Assertion passed |
| `V2-SYN-01` | Cross-Page Synthesis & Answer Preservation | Sequential Cross-Page Overview Retrieval | ✅ PASS | 6.69 ms | All 7 pages returned in chronological reading order |
| `V2-SYN-02` | Cross-Page Synthesis & Answer Preservation | Stratified Sampling on Multi-Page Corpora | ✅ PASS | 3.22 ms | 40-page corpus evenly sampled 10 chunks spanning Page 1 through Page 40 |
| `V2-SYN-03` | Cross-Page Synthesis & Answer Preservation | Partial-Caveat Grounded Answer Preservation | ✅ PASS | 111.58 ms | Grounded answer with secondary caveat preserved intact |
| `V2-SYN-04` | Cross-Page Synthesis & Answer Preservation | Doc-Aware 'This Project' Intent Switching | ✅ PASS | 0.13 ms | 'this project' answers about TYRION when empty and routes to RAG when docs exist |
| `V2-TONE-01` | Tone-Aware Conversation & Trivia Safety | Post-Retrieval Praise Detection ('Good Job') | ✅ PASS | 12.01 ms | Searched doc -> out_of_context -> warm 1-line appreciation at 0 LLM tokens |
| `V2-TONE-02` | Tone-Aware Conversation & Trivia Safety | Doc-First Priority When Praise Exists in Doc | ✅ PASS | 11.60 ms | Document match prioritized before conversational fallback |
| `V2-TONE-03` | Tone-Aware Conversation & Trivia Safety | Calm Frustration / Anger De-escalation | ✅ PASS | 14.94 ms | User anger met calmly without defensiveness at 0 LLM tokens |
| `V2-TONE-04` | Tone-Aware Conversation & Trivia Safety | Casual Conversation & Banter Handling | ✅ PASS | 1.15 ms | Casual acknowledgment matched deterministically (tone=casual) |
| `V2-TONE-05` | Tone-Aware Conversation & Trivia Safety | Zero-Token Off-Domain Trivia Blocking | ✅ PASS | 12.36 ms | External trivia blocked at 0 tokens with Out-of-Domain refusal |
| `V2-TONE-06` | Tone-Aware Conversation & Trivia Safety | Capped Unseen Emotional Classifier Flow | ✅ PASS | 0.79 ms | Unseen social emotion parsed cleanly via capped fallback classifier |
| `V2-SEC-01` | Security Guardrails & Multi-Tenant Isolation | Prompt-Injection & Jailbreak Guardrail | ✅ PASS | 14.10 ms | Prompt injection & key-leak attempt blocked at guardrail route |
| `V2-SEC-02` | Security Guardrails & Multi-Tenant Isolation | Session Credential Enforcement (HTTP 401) | ✅ PASS | 169.06 ms | Unauthorized / spoofed session token rejected with HTTP 401 |
| `V2-SEC-03` | Security Guardrails & Multi-Tenant Isolation | Strict Cross-Session Document Isolation | ✅ PASS | 1560.02 ms | Visitor B sees 0 documents uploaded by Visitor A |
| `V2-SEC-04` | Security Guardrails & Multi-Tenant Isolation | OWASP Response Security Headers | ✅ PASS | 8.05 ms | nosniff & X-Frame-Options: DENY security headers active |
| `V2-SEC-05` | Security Guardrails & Multi-Tenant Isolation | Path Traversal Rejection | ✅ PASS | 29.16 ms | Path traversal filename rejected safely |
| `V2-SEC-06` | Security Guardrails & Multi-Tenant Isolation | Disallowed Extension Backend Block (HTTP 400) | ✅ PASS | 764.88 ms | Unsupported .exe backend upload blocked with HTTP 400 |
| `V2-UI-01` | Frontend Contracts & Metadata API | Persistent Document & Chunking Metadata API | ✅ PASS | 806.35 ms | GET /api/v1/documents returned document_details + active chunking config |
| `V2-UI-02` | Frontend Contracts & Metadata API | Fixed Bottom Chat Input & Sidebar CSS Contract | ✅ PASS | 0.54 ms | Pinned chat input CSS & sidebar metadata classes verified |
| `V2-UI-03` | Frontend Contracts & Metadata API | Ctrl+V Image Paste & Any-File Dropzone Contract | ✅ PASS | 1.11 ms | Chat bar + button, any-file dropzone, and Ctrl+V timestamp rename verified |
| `V2-UI-04` | Frontend Contracts & Metadata API | Canonical Chunk Provenance Metadata | ✅ PASS | 1.80 ms | Deterministic chunking metadata preserved cleanly |

---

## 8. Qualitative Answer Pilot ($N=6$) & Error Taxonomy Summary

| Question ID | Category | Faithfulness | Relevance | Citations | Audit Verdict |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **EVAL-001** | Factual lookup | High (1.0) | High (1.0) | ✅ Valid | PASS — Verbatim alignment on 3.8:1 ratio and 18,500 RPM. |
| **EVAL-009** | Technical explanation | High (1.0) | High (1.0) | ✅ Valid | PASS — Complete ASME BPVC formula and variable definitions present. |
| **EVAL-014** | Troubleshooting | High (1.0) | High (1.0) | ✅ Valid | PASS — Accurately identifies shield ground loops and common-mode noise. |
| **EVAL-019** | Maintenance | High (1.0) | High (1.0) | ✅ Valid | PASS — Captures < 5.0 uS/cm conductivity and 60-70C temperature. |
| **EVAL-023** | Comparison | Partial (0.50) — Tube allowable pressure drop (0.85 bar) contradicts ground truth (0.45 bar); ungrounded calculated values and sheet name. | High (1.0) | ❌ Invalid | FAIL / REVISED PARTIAL (Audited): Tube-side allowable drop reported as 0.85 bar (ground truth is 0.45 bar in Thermal_Design); cited non-existent sheet 'Thermal_Rating' Rows 8-12. Original recorded verdict was PASS due to human reviewer checking only shell side (16 bar, 0.65 drop). |
| **EVAL-028** | Unanswerable questions | High (1.0) | High (1.0) | ✅ Valid | PASS — Correctly abstains: state quantum physics not in industrial corpus. |

- **IR Retrieval Failures Across Dev + Test Splits:** `10` total (`Hybrid RRF: 0`, `Dense Semantic: 0`, `BM25 Sparse alone: 10`)
- **V2 Feature Suite Failures:** `0 / 36`
- See [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) and [evaluation/results/EXPERIMENT_RESULTS.json](evaluation/results/EXPERIMENT_RESULTS.json) for per-question diagnostics and CSV exports.
