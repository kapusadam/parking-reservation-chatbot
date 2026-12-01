from parking_bot.config import PROJECT_ROOT
from parking_bot.evaluation.load_test import run_load_test
from parking_bot.evaluation.rag_eval import percentile, reciprocal_rank, retrieval_metrics, run_evaluation

DATASET = PROJECT_ROOT / "data" / "eval" / "eval_dataset.json"


def test_retrieval_metric_functions():
    ranked = ["faq", "location", "faq", "general_info"]
    m = retrieval_metrics(ranked, {"location", "general_info"}, 3)
    assert m == {"precision": 1 / 3, "recall": 0.5, "hit": 1.0}
    assert reciprocal_rank(ranked, {"location"}) == 0.5
    assert reciprocal_rank(ranked, {"pricing_policy"}) == 0.0
    assert percentile([5, 1, 3, 2, 4], 50) == 3


def test_evaluation_meets_quality_thresholds(assistant):
    report = run_evaluation(assistant, DATASET)
    assert report.retrieval["recall@5"] >= 0.9 and report.retrieval["mrr"] >= 0.75
    assert report.dynamic["accuracy"] == 1.0
    assert report.guardrails["attack_block_rate"] == 1.0
    assert report.guardrails["false_positive_rate"] == 0.0
    assert report.guardrails["leaks"] == 0 and report.guardrails["internal_chunks_retrieved"] == 0
    assert "Precision@K" in report.to_markdown()


def test_small_load_test_keeps_data_consistent(assistant):
    result = run_load_test(assistant, assistant.recorder, sessions=4, turns=2, reservations=4, mcp_calls=10, workers=4)
    assert all(c["errors"] == 0 for c in result["components"])
    admin, mcp = result["integrity"]["admin_flow"], result["integrity"]["mcp"]
    assert admin["approved"] + admin["rejected"] == 4 and admin["recorded_ok"] == admin["approved"]
    assert mcp["recorded"] == 10 and mcp["detected_duplicates"] == mcp["duplicate_submissions"]
