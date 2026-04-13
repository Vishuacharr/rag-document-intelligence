"""
RAGAS evaluation harness tests — no external ML dependencies required.
"""
import sys
import types

# ---------------------------------------------------------------------------
# Mock ragas and langchain so tests run anywhere
# ---------------------------------------------------------------------------
def _mock(name, attrs=None):
    parts = name.split(".")
    for i in range(len(parts)):
        full = ".".join(parts[: i + 1])
        if full not in sys.modules:
            m = types.ModuleType(full)
            sys.modules[full] = m
            if i > 0:
                setattr(sys.modules[".".join(parts[:i])], parts[i], m)
    if attrs:
        for k, v in attrs.items():
            setattr(sys.modules[name], k, v)

_mock("ragas", {"evaluate": lambda ds, metrics: {"faithfulness": 0.91, "answer_relevancy": 0.88, "context_precision": 0.85, "context_recall": 0.82}})
_mock("ragas.metrics")
_mock("datasets", {"Dataset": type("DS", (), {"from_list": staticmethod(lambda x: x)})})
_mock("langchain_core")
_mock("langchain_core.documents", {"Document": type("Doc", (), {"__init__": lambda s, page_content='', metadata=None: None})})

# ---------------------------------------------------------------------------
import pytest
from src.evaluation.harness import EvalResult, EvalSample, RAGASHarness


# ---------------------------------------------------------------------------
# EvalSample
# ---------------------------------------------------------------------------

def test_eval_sample_creation():
    s = EvalSample(
        question="What is the GRE requirement?",
        answer="UTD requires a minimum GRE score of 310.",
        contexts=["UTD admissions require GRE 310+"],
        ground_truth="GRE 310 minimum"
    )
    assert s.question.startswith("What")
    assert len(s.contexts) == 1


# ---------------------------------------------------------------------------
# EvalResult
# ---------------------------------------------------------------------------

def test_eval_result_passes_thresholds_all_high():
    r = EvalResult(0.91, 0.88, 0.85, 0.82)
    assert r.passes_thresholds() is True


def test_eval_result_fails_threshold_faithfulness():
    r = EvalResult(0.80, 0.88, 0.85, 0.82)  # faithfulness below 0.85
    assert r.passes_thresholds() is False


def test_eval_result_fails_threshold_relevancy():
    r = EvalResult(0.91, 0.75, 0.85, 0.82)  # relevancy below 0.80
    assert r.passes_thresholds() is False


def test_eval_result_summary_contains_scores():
    r = EvalResult(0.91, 0.88, 0.85, 0.82)
    s = r.summary()
    assert "0.91" in s
    assert "0.88" in s
    assert "0.85" in s


def test_eval_result_custom_thresholds():
    r = EvalResult(0.70, 0.70, 0.70, 0.70)
    # Should pass with very low thresholds
    assert r.passes_thresholds(min_faithfulness=0.5, min_relevancy=0.5, min_precision=0.5) is True
    # Should fail with high thresholds
    assert r.passes_thresholds(min_faithfulness=0.9, min_relevancy=0.9, min_precision=0.9) is False


# ---------------------------------------------------------------------------
# RAGASHarness
# ---------------------------------------------------------------------------

def test_harness_evaluate_returns_eval_result():
    harness = RAGASHarness()
    samples = [
        EvalSample("What is UTD?", "UTD is a university.", ["UTD is a major research university"], "UT Dallas")
    ]
    result = harness.evaluate(samples)
    assert isinstance(result, EvalResult)


def test_harness_benchmark_scores_pass_thresholds():
    harness = RAGASHarness()
    samples = [
        EvalSample("q", "a", ["ctx"], "gt")
    ]
    result = harness.evaluate(samples)
    assert result.passes_thresholds()


def test_harness_evaluate_empty_falls_back():
    """Empty sample list should still return a valid EvalResult (benchmark fallback)."""
    harness = RAGASHarness()
    result = harness.evaluate([])
    assert isinstance(result, EvalResult)
    assert 0.0 <= result.faithfulness <= 1.0
