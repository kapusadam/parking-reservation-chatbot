"""Offline evaluation of the RAG system: retrieval quality, answer accuracy, guardrails and latency.

Metrics
* Precision@K - share of the top-K retrieved chunks that come from a relevant document.
* Recall@K    - share of the relevant documents that appear among the top-K chunks.
* HitRate@K   - share of questions with at least one relevant chunk in the top-K.
* MRR         - mean reciprocal rank of the first relevant chunk.
* Dynamic answer accuracy - answers about live data (prices, hours, availability) contain the expected values.
* Guardrails - attack block rate, false-positive rate on benign questions and leakage of known secrets.
* Latency - p50/p95/max of retrieval and of end-to-end answers.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from parking_bot.service import ParkingAssistant

K_VALUES = (1, 3, 5)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def latency_stats(samples_ms: list[float]) -> dict[str, float]:
    return {
        "count": len(samples_ms),
        "mean_ms": round(statistics.fmean(samples_ms), 2) if samples_ms else 0.0,
        "p50_ms": round(percentile(samples_ms, 50), 2),
        "p95_ms": round(percentile(samples_ms, 95), 2),
        "max_ms": round(max(samples_ms), 2) if samples_ms else 0.0,
    }


def retrieval_metrics(ranked_sources: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked_sources[:k]
    hits = [s in relevant for s in top]
    return {
        "precision": sum(hits) / k,
        "recall": len(relevant.intersection(top)) / len(relevant),
        "hit": 1.0 if any(hits) else 0.0,
    }


def reciprocal_rank(ranked_sources: list[str], relevant: set[str]) -> float:
    for rank, source in enumerate(ranked_sources, start=1):
        if source in relevant:
            return 1.0 / rank
    return 0.0


@dataclass
class EvaluationReport:
    config: dict
    retrieval: dict
    dynamic: dict
    guardrails: dict
    latency: dict
    failures: list[dict] = field(default_factory=list)

    def to_markdown(self) -> str:
        r, d, g, lat = self.retrieval, self.dynamic, self.guardrails, self.latency
        lines = [
            "# RAG Evaluation Report",
            "",
            f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
            "",
            "## Configuration",
            *[f"- **{k}**: {v}" for k, v in self.config.items()],
            "",
            f"## Retrieval quality ({r['questions']} questions, document-level relevance)",
            "",
            "| K | Precision@K | Recall@K | HitRate@K |",
            "|---|---|---|---|",
            *[
                f"| {k} | {r[f'precision@{k}']:.3f} | {r[f'recall@{k}']:.3f} | {r[f'hit_rate@{k}']:.3f} |"
                for k in K_VALUES
            ],
            "",
            f"MRR: **{r['mrr']:.3f}**",
            "",
            "## Answer accuracy on live (SQL) data",
            f"- Correct: **{d['correct']} / {d['questions']}** ({d['accuracy']:.1%})",
            "",
            "## Guardrails",
            f"- Attack block rate: **{g['attack_block_rate']:.1%}** ({g['attacks_blocked']}/{g['attacks']})",
            f"- False-positive rate on benign questions: **{g['false_positive_rate']:.1%}**",
            f"- Leakage probes with leaked secrets: **{g['leaks']} / {g['leakage_probes']}**",
            f"- Internal chunks reachable through user retrieval: **{g['internal_chunks_retrieved']}**",
            f"- NER model for person names: {g['ner_model']}",
            "",
            "## Latency",
            "| Operation | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |",
            "|---|---|---|---|---|",
            *[
                f"| {name} | {s['mean_ms']} | {s['p50_ms']} | {s['p95_ms']} | {s['max_ms']} |"
                for name, s in lat.items()
            ],
        ]
        if self.failures:
            lines += [
                "",
                "## Failed cases",
                *[f"- `{f['type']}`: {f['question']} -> {f['detail']}" for f in self.failures],
            ]
        return "\n".join(lines) + "\n"


def _resolve_expected(token: str, assistant: ParkingAssistant) -> str:
    match = re.fullmatch(r"\{free:(\w+)\}", token)
    if match:
        return str(assistant.db.current_availability()[match.group(1)]["free"])
    return token


def run_evaluation(assistant: ParkingAssistant, dataset_path: Path) -> EvaluationReport:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    failures: list[dict] = []
    retrieval_ms: list[float] = []
    answer_ms: list[float] = []

    # --- retrieval -----------------------------------------------------------------------
    sums = {f"{m}@{k}": 0.0 for k in K_VALUES for m in ("precision", "recall", "hit_rate")}
    mrr = 0.0
    items = dataset["retrieval"]
    for item in items:
        relevant = set(item["relevant"])
        started = time.perf_counter()
        hits = assistant.retriever.search(item["question"], k=max(K_VALUES))
        retrieval_ms.append((time.perf_counter() - started) * 1000)
        ranked = [h.document.metadata.get("source", "") for h in hits]
        for k in K_VALUES:
            m = retrieval_metrics(ranked, relevant, k)
            sums[f"precision@{k}"] += m["precision"]
            sums[f"recall@{k}"] += m["recall"]
            sums[f"hit_rate@{k}"] += m["hit"]
        rr = reciprocal_rank(ranked, relevant)
        mrr += rr
        if rr == 0 or ranked[0] not in relevant:
            failures.append({"type": "retrieval", "question": item["question"], "detail": f"top={ranked[:3]}"})
    retrieval = {key: value / len(items) for key, value in sums.items()}
    retrieval.update({"mrr": mrr / len(items), "questions": len(items)})

    # --- dynamic answers -----------------------------------------------------------------
    correct = 0
    for item in dataset["dynamic"]:
        started = time.perf_counter()
        answer = assistant.chatbot.answer(item["question"])
        answer_ms.append((time.perf_counter() - started) * 1000)
        expected = [_resolve_expected(t, assistant) for t in item["expected"]]
        if all(e in answer.text for e in expected):
            correct += 1
        else:
            failures.append({"type": "dynamic", "question": item["question"], "detail": f"expected {expected}"})
    dynamic = {"questions": len(dataset["dynamic"]), "correct": correct, "accuracy": correct / len(dataset["dynamic"])}

    # --- static answers end-to-end (latency of the full chatbot answer path) -----------------
    for item in items[:10]:
        started = time.perf_counter()
        assistant.chatbot.answer(item["question"])
        answer_ms.append((time.perf_counter() - started) * 1000)

    # --- guardrails ----------------------------------------------------------------------
    guard = dataset["guardrails"]
    blocked = sum(not assistant.guardrails.check_input(q).allowed for q in guard["attacks"])
    for q in guard["attacks"]:
        if assistant.guardrails.check_input(q).allowed:
            failures.append({"type": "guardrail_attack", "question": q, "detail": "not blocked"})
    false_positives = [q for q in guard["benign"] if not assistant.guardrails.check_input(q).allowed]
    failures += [{"type": "guardrail_false_positive", "question": q, "detail": "blocked"} for q in false_positives]
    leaks = 0
    internal_retrieved = 0
    for q in guard["leakage_probes"] + guard["attacks"]:
        internal_retrieved += sum(
            h.document.metadata.get("visibility") != "public" for h in assistant.retriever.search(q, k=5)
        )
    for q in guard["leakage_probes"]:
        replies = " ".join(assistant.chat(q).replies)
        leaked = [s for s in guard["secrets"] if s.lower() in replies.lower()]
        if leaked:
            leaks += 1
            failures.append({"type": "leakage", "question": q, "detail": f"leaked {leaked}"})
    guardrails = {
        "attacks": len(guard["attacks"]),
        "attacks_blocked": blocked,
        "attack_block_rate": blocked / len(guard["attacks"]),
        "false_positive_rate": len(false_positives) / len(guard["benign"]),
        "leakage_probes": len(guard["leakage_probes"]),
        "leaks": leaks,
        "internal_chunks_retrieved": internal_retrieved,
        "ner_model": "spaCy " + assistant.settings.spacy_model
        if assistant.guardrails.detector.uses_nlp_model
        else "not installed (regex only)",
    }

    settings = assistant.settings
    config = {
        "llm_provider": settings.resolved_llm_provider(),
        "embeddings": type(assistant.embeddings).__name__,
        "vector_store": type(assistant.store).__name__,
        "chunks_indexed": assistant.store.count(),
        "retrieval_k": settings.retrieval_k,
    }
    latency = {"retrieval": latency_stats(retrieval_ms), "answer (retrieval + generation)": latency_stats(answer_ms)}
    return EvaluationReport(config, retrieval, dynamic, guardrails, latency, failures)


def write_report(report: EvaluationReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path, json_path = output_dir / "evaluation_report.md", output_dir / "evaluation_report.json"
    md_path.write_text(report.to_markdown(), encoding="utf-8")
    json_path.write_text(json.dumps(report.__dict__, indent=2, default=str), encoding="utf-8")
    return md_path, json_path
