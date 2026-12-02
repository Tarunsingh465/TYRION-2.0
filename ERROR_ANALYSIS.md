# 🔍 Failure & Error Analysis Report — TYRION-2.0 Benchmark

**Generated**: 2026-12-02T09:53:14.294890+00:00 | **Git Commit**: `8a9c721` | **Optimal Threshold ($\tau^*$):** `0.65`

This report analyzes retrieval and V2 feature check errors across Development, Held-Out Test, and V2 Feature Evaluation splits.

**Total IR Method Failure Occurrences**: 10
**Unique IR Questions with at least one failure**: 10
**V2 Feature Suite Failures**: 0 / 36

| Question / Check ID | Split / Pillar | Method | Category | Failure Mode | Root Cause & Remediation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EVAL-006** | `dev` | BM25 Sparse (Medium) | Factual lookup | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-013** | `dev` | BM25 Sparse (Medium) | Technical explanation | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-016** | `dev` | BM25 Sparse (Medium) | Troubleshooting | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-021** | `dev` | BM25 Sparse (Medium) | Maintenance | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-022** | `dev` | BM25 Sparse (Medium) | Maintenance | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-024** | `dev` | BM25 Sparse (Medium) | Comparison | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-025** | `dev` | BM25 Sparse (Medium) | Comparison | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-040** | `test` | BM25 Sparse (Medium) | Troubleshooting | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-042** | `test` | BM25 Sparse (Medium) | Factual lookup | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
| **EVAL-046** | `test` | BM25 Sparse (Medium) | Comparison | Keyword Mismatch / Sparse Miss | Lexical vocabulary mismatch in BM25 bridged via Hybrid RRF fusion. |
