"""
Tests for Unified V2 Evaluation Suite, Overwritten Results Artifacts,
Markdown Report Integrity, and Removal of Legacy Phase 3.1 Duplicate Files.
"""

import json
import unittest
from pathlib import Path

from app.evaluation.v2_suite import V2FeatureBenchmarkSuite


class TestV2EvaluationSuiteAndArtifacts(unittest.TestCase):
    """Verifies V2 end-to-end feature suite and freshly overwritten evaluation artifacts."""

    def test_v2_feature_benchmark_suite_passes_all_pillars_zero_tokens(self):
        """All 6 V2 capability pillars must pass at zero paid API token cost."""
        summary = V2FeatureBenchmarkSuite().run_all()
        self.assertGreaterEqual(summary["total_checks"], 36)
        self.assertEqual(summary["failed_checks"], 0, f"Failed V2 checks: {[c for c in summary['checks'] if not c['passed']]}")
        self.assertEqual(summary["passed_checks"], summary["total_checks"])
        self.assertAlmostEqual(summary["overall_pass_rate"], 1.0)
        self.assertEqual(summary["total_api_tokens_used"], 0)

    def test_overwritten_evaluation_results_and_markdown_report(self):
        """Verify fresh V2 results overwritten on disk, MD report generated cleanly, and legacy phase artifacts removed."""
        results_json = Path("evaluation/results/EXPERIMENT_RESULTS.json")
        results_csv = Path("evaluation/results/EXPERIMENT_RESULTS.csv")
        v2_csv = Path("evaluation/results/V2_FEATURE_EVALUATION.csv")
        diag_csv = Path("evaluation/results/hybrid_diagnostics.csv")
        report_md = Path("RAG_EVALUATION_REPORT.md")
        error_md = Path("ERROR_ANALYSIS.md")

        for p in (results_json, results_csv, v2_csv, diag_csv, report_md, error_md):
            self.assertTrue(p.exists(), f"Expected overwritten artifact missing: {p}")

        # Legacy duplicate reports / phase 3.1.2 diagnostics must stay removed
        self.assertFalse(Path("PHASE_3_1_3_VERIFICATION_AND_NUMBERS_REPORT.md").exists())
        self.assertFalse(Path("EVALUATION_METHODOLOGY.md").exists())
        self.assertFalse(Path("evaluation/results/phase_3_1_2_hybrid_diagnostics.csv").exists())

        data = json.loads(results_json.read_text(encoding="utf-8"))
        meta = data["metadata"]
        self.assertEqual(meta["phase"], "4.0-v2")
        self.assertGreaterEqual(meta["total_questions"], 50)
        self.assertIn("v2_feature_suite", data)
        self.assertGreaterEqual(data["v2_feature_suite"]["total_checks"], 36)
        self.assertEqual(data["v2_feature_suite"]["failed_checks"], 0)

        md_text = report_md.read_text(encoding="utf-8")
        self.assertIn("V2 Feature Suite Evaluation", md_text)
        self.assertIn(meta["experiment_id"], md_text)
        self.assertNotIn("\tau", md_text, "LaTeX \\tau must not be corrupted by an unescaped tab character.")


if __name__ == "__main__":
    unittest.main()
