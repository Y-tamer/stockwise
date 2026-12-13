"""Evaluate generated RAG answers using DeepEval with Gemini Flash as judge."""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
load_dotenv(PROJECT_ROOT / ".env")

# DeepEval's native Gemini integration uses GOOGLE_API_KEY by default. Accept
# GEMINI_API_KEY too, and alias it for the existing production model if needed.
_configured_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if _configured_key:
    os.environ.setdefault("GOOGLE_API_KEY", _configured_key)

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import GeminiModel  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

from LLM.agent import agent  # noqa: E402
from RAG.retriever import retrieve_documents  # noqa: E402


DEFAULT_THRESHOLDS = {
    "faithfulness": 0.7,
    "answer_relevancy": 0.7,
    "contextual_precision": 0.7,
    "contextual_recall": 0.7,
    "contextual_relevancy": 0.7,
    "answer_correctness": 0.7,
}
METRIC_LABELS = {
    "faithfulness": "FaithfulnessMetric",
    "answer_relevancy": "AnswerRelevancyMetric",
    "contextual_precision": "ContextualPrecisionMetric",
    "contextual_recall": "ContextualRecallMetric",
    "contextual_relevancy": "ContextualRelevancyMetric",
    "answer_correctness": "GEval (Answer Correctness)",
}
MIN_JUDGE_REQUEST_INTERVAL_SECONDS = 15.0
_last_metric_started = 0.0
_daily_quota_error: str | None = None


def _thresholds() -> dict[str, float]:
    values = {}
    for key, default in DEFAULT_THRESHOLDS.items():
        env_name = f"DEEPEVAL_THRESHOLD_{key.upper()}"
        raw = os.getenv(env_name)
        value = default if raw is None or not raw.strip() else float(raw)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{env_name} must be between 0 and 1")
        values[key] = value
    return values


def _answer_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type", "text") == "text"
        )
    return str(content)


def _measure_metric(metric, key: str, test_case: LLMTestCase, judge: GeminiModel, thresholds: dict[str, float]):
    global _daily_quota_error, _last_metric_started
    if _daily_quota_error is not None:
        raise RuntimeError(_daily_quota_error)
    delay = MIN_JUDGE_REQUEST_INTERVAL_SECONDS - (time.perf_counter() - _last_metric_started)
    if delay > 0:
        time.sleep(delay)
    _last_metric_started = time.perf_counter()
    try:
        metric.measure(test_case)
    except Exception as error:
        error_text = str(error).lower()
        if "429" not in error_text and "resource_exhausted" not in error_text:
            if "503" not in error_text or "unavailable" not in error_text:
                raise
            time.sleep(15)
            metric = _make_metrics(judge, thresholds)[key]
            metric.measure(test_case)
            return metric
        if "per day" in error_text:
            _daily_quota_error = str(error)
            raise
        time.sleep(60)
        metric = _make_metrics(judge, thresholds)[key]
        _last_metric_started = time.perf_counter()
        metric.measure(test_case)
    return metric


def _make_metrics(judge: GeminiModel, thresholds: dict[str, float]) -> dict:
    return {
        "faithfulness": FaithfulnessMetric(
            threshold=thresholds["faithfulness"], model=judge, include_reason=True, async_mode=False
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=thresholds["answer_relevancy"], model=judge, include_reason=True, async_mode=False
        ),
        "contextual_precision": ContextualPrecisionMetric(
            threshold=thresholds["contextual_precision"], model=judge, include_reason=True, async_mode=False
        ),
        "contextual_recall": ContextualRecallMetric(
            threshold=thresholds["contextual_recall"], model=judge, include_reason=True, async_mode=False
        ),
        "contextual_relevancy": ContextualRelevancyMetric(
            threshold=thresholds["contextual_relevancy"], model=judge, include_reason=True, async_mode=False
        ),
        "answer_correctness": GEval(
            name="Answer Correctness",
            criteria=(
                "Assess whether the actual answer is factually correct and complete for the question "
                "when compared with the expected answer. Ignore stylistic differences; penalize "
                "contradictions, unsupported specifics, and omissions of important expected facts."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            threshold=thresholds["answer_correctness"],
            model=judge,
            async_mode=False,
        ),
    }


def _evaluate_case(item: dict, judge: GeminiModel, thresholds: dict[str, float]) -> dict:
    started = time.perf_counter()
    retrieval_started = time.perf_counter()
    documents = retrieve_documents(item["question"])
    retrieval_seconds = time.perf_counter() - retrieval_started
    contexts = [document.page_content for document in documents]
    context_details = [
        {
            "source": Path(str(document.metadata.get("source", "document.pdf"))).name,
            "page_label": document.metadata.get("page_label"),
            "text": document.page_content,
        }
        for document in documents
    ]

    generation_started = time.perf_counter()
    config = {
        "configurable": {
            "thread_id": f"deepeval-{item['id']}-{time.time_ns()}"
        }
    }
    response = agent.invoke(
        {"messages": [{"role": "user", "content": item["question"]}]},
        config=config,
    )
    actual_output = _answer_text(response["messages"][-1].content)
    generation_seconds = time.perf_counter() - generation_started

    test_case = LLMTestCase(
        input=item["question"],
        actual_output=actual_output,
        expected_output=item["expected_answer"],
        retrieval_context=contexts,
        context=contexts,
    )

    metric_results = {}
    metric_seconds = 0.0
    for key, metric in _make_metrics(judge, thresholds).items():
        metric_started = time.perf_counter()
        try:
            metric = _measure_metric(metric, key, test_case, judge, thresholds)
            score = float(metric.score) if metric.score is not None else None
            success = bool(metric.success) if metric.success is not None else None
            metric_results[key] = {
                "deepeval_metric": METRIC_LABELS[key],
                "score": score,
                "threshold": thresholds[key],
                "success": success,
                "reason": metric.reason,
                "error": None,
            }
        except Exception as error:
            metric_results[key] = {
                "deepeval_metric": METRIC_LABELS[key],
                "score": None,
                "threshold": thresholds[key],
                "success": None,
                "reason": None,
                "error": f"{type(error).__name__}: {error}",
            }
        elapsed = time.perf_counter() - metric_started
        metric_results[key]["evaluation_seconds"] = elapsed
        metric_seconds += elapsed

    completed = all(result["score"] is not None for result in metric_results.values())
    passed = completed and all(result["success"] is True for result in metric_results.values())
    failed_metrics = [
        key for key, result in metric_results.items()
        if result["success"] is not True
    ]
    return {
        "id": item["id"],
        "question": item["question"],
        "actual_output": actual_output,
        "expected_output": item["expected_answer"],
        "relevant_pages": item.get("relevant_pages", []),
        "retrieved_context": context_details,
        "retrieved_pages": [detail["page_label"] for detail in context_details],
        "metrics": metric_results,
        "completed": completed,
        "passed": passed,
        "failed_metrics": failed_metrics,
        "retrieval_seconds": retrieval_seconds,
        "generation_seconds": generation_seconds,
        "evaluation_seconds": metric_seconds,
        "case_total_seconds": time.perf_counter() - started,
    }


def run(limit: int | None = None, output_path: Path | None = None) -> dict:
    global _daily_quota_error, _last_metric_started
    _daily_quota_error = None
    _last_metric_started = 0.0
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY or GOOGLE_API_KEY in the environment or project .env file. "
            "This evaluation uses Gemini and does not require OPENAI_API_KEY."
        )
    dataset = json.loads((ROOT / "dataset.json").read_text(encoding="utf-8"))
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        dataset = dataset[:limit]

    thresholds = _thresholds()
    judge_name = os.getenv("DEEPEVAL_MODEL", "gemini-3.5-flash-lite")
    judge = GeminiModel(model=judge_name, api_key=api_key)

    rows = []
    for item in dataset:
        try:
            rows.append(_evaluate_case(item, judge, thresholds))
        except Exception as error:
            rows.append({
                "id": item["id"],
                "question": item["question"],
                "expected_output": item["expected_answer"],
                "relevant_pages": item.get("relevant_pages", []),
                "completed": False,
                "passed": False,
                "failed_metrics": list(METRIC_LABELS),
                "error": f"{type(error).__name__}: {error}",
                "metrics": {},
            })

    aggregate = {}
    for key in METRIC_LABELS:
        scores = [row["metrics"][key]["score"] for row in rows
                  if row.get("metrics", {}).get(key, {}).get("score") is not None]
        aggregate[key] = {
            "deepeval_metric": METRIC_LABELS[key],
            "mean_score": sum(scores) / len(scores) if scores else None,
            "scored_cases": len(scores),
            "threshold": thresholds[key],
        }

    completed_count = sum(row.get("completed", False) for row in rows)
    passed_count = sum(row.get("passed", False) for row in rows)
    evaluation_times = [row["evaluation_seconds"] for row in rows if "evaluation_seconds" in row]
    total_times = [row["case_total_seconds"] for row in rows if "case_total_seconds" in row]
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judge": {"provider": "Google Gemini", "model": judge_name},
        "thresholds": thresholds,
        "summary": {
            "cases_requested": len(dataset),
            "completed_evaluations": completed_count,
            "successful_evaluations": passed_count,
            "failed_evaluations": len(rows) - passed_count,
            "evaluation_errors": sum(
                bool(row.get("error"))
                or any(metric.get("error") for metric in row.get("metrics", {}).values())
                for row in rows
            ),
            "average_evaluation_time_seconds": (
                sum(evaluation_times) / len(evaluation_times) if evaluation_times else None
            ),
            "average_case_total_seconds": sum(total_times) / len(total_times) if total_times else None,
        },
        "aggregate_deepeval_scores": aggregate,
        "failed_test_cases": [
            {
                "id": row["id"],
                "question": row["question"],
                "failed_metrics": row.get("failed_metrics", []),
                "reasons": {
                    key: metric.get("reason") or metric.get("error")
                    for key, metric in row.get("metrics", {}).items()
                    if metric.get("success") is not True
                },
                "error": row.get("error"),
            }
            for row in rows if not row.get("passed", False)
        ],
        "rows": rows,
        "retrieval_metrics_note": (
            "DeepEval answer/context scores are separate from Recall@K, Precision@K, MRR, and NDCG. "
            "Those retrieval metrics are saved by run_retrieval_benchmark.py."
        ),
        "note": "Scores are Gemini-judged estimates on this dataset; inspect per-case reasons and use human review for consequential conclusions.",
    }
    destination = output_path or (
        ROOT / ("deepeval_smoke_results.json" if limit is not None else "deepeval_results.json")
    )
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = (
        output_path.with_suffix(".md")
        if output_path is not None
        else ROOT / ("smoke_accuracy_report.md" if limit is not None else "accuracy_report.md")
    )
    report_path.write_text(_accuracy_report(result), encoding="utf-8")
    return result


def _accuracy_report(result: dict) -> str:
    metric_keys = list(METRIC_LABELS)
    rows = result["rows"]
    lines = [
        "# Inventory Assistant Accuracy Report",
        "",
        f"- Run: {result['created_at']}",
        f"- Judge: {result['judge']['provider']} / `{result['judge']['model']}`",
        f"- Cases: {result['summary']['cases_requested']}",
        f"- Fully scored: {result['summary']['completed_evaluations']}",
        f"- Passed all thresholds: {result['summary']['successful_evaluations']}",
        f"- Evaluation errors: {result['summary']['evaluation_errors']}",
        "",
        "## Overall scores",
        "",
        "| Metric | Mean score | Threshold | Scored cases | Passed threshold |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in metric_keys:
        aggregate = result["aggregate_deepeval_scores"][key]
        passed = sum(
            row.get("metrics", {}).get(key, {}).get("success") is True
            for row in rows
        )
        mean_score = aggregate["mean_score"]
        score_text = f"{mean_score:.3f}" if mean_score is not None else "n/a"
        lines.append(
            f"| {key.replace('_', ' ').title()} | {score_text} | "
            f"{aggregate['threshold']:.2f} | {aggregate['scored_cases']} | {passed} |"
        )

    lines.extend([
        "",
        "## Per-case scores",
        "",
        "| Case | " + " | ".join(key.replace("_", " ").title() for key in metric_keys) + " | Result |",
        "| --- | " + " | ".join("---:" for _ in metric_keys) + " | --- |",
    ])
    for row in rows:
        scores = []
        metrics = row.get("metrics", {})
        for key in metric_keys:
            score = metrics.get(key, {}).get("score")
            scores.append(f"{score:.2f}" if score is not None else "n/a")
        status = "PASS" if row.get("passed") else "FAIL" if row.get("completed") else "UNSCORED"
        lines.append(f"| {row['id']} | " + " | ".join(scores) + f" | {status} |")

    failed_counts = {
        key: sum(
            row.get("metrics", {}).get(key, {}).get("success") is False
            for row in rows
        )
        for key in metric_keys
    }
    recurring = [(key, count) for key, count in failed_counts.items() if count > 1]
    lines.extend(["", "## Findings", ""])
    if recurring:
        lines.append("Recurring threshold failures:")
        for key, count in recurring:
            lines.append(f"- **{key.replace('_', ' ').title()}** failed in {count} cases.")
    else:
        lines.append("No metric failed in more than one case.")
    for key, count in failed_counts.items():
        if count == 1:
            lines.append(f"- **{key.replace('_', ' ').title()}** failed in one case.")

    failed_cases = [row for row in rows if not row.get("passed")]
    if failed_cases:
        lines.extend(["", "### Failure details", ""])
        for row in failed_cases:
            lines.append(f"- **{row['id']}** — {row['question']}")
            if row.get("error"):
                lines.append(f"  - Case error: {row['error']}")
            for key, metric in row.get("metrics", {}).items():
                if metric.get("success") is not True:
                    explanation = metric.get("reason") or metric.get("error") or "No judge reason returned."
                    lines.append(f"  - {key.replace('_', ' ').title()}: {str(explanation)[:300]}")

    recommendations = {
        "faithfulness": "Strengthen grounding in retrieved evidence and avoid unsupported details.",
        "answer_correctness": "Review factual errors and missing key facts against the expected answers.",
        "contextual_precision": "Improve retrieval ranking so the most useful passages appear first.",
        "contextual_recall": "Improve retrieval coverage for facts needed to answer each question.",
        "contextual_relevancy": "Reduce irrelevant retrieved passages and refine query/document matching.",
        "answer_relevancy": "Keep responses focused on the user’s specific question.",
    }
    weak_metrics = [
        key for key in metric_keys
        if failed_counts[key] > 0
    ]
    if weak_metrics:
        lines.extend(["", "### Areas to improve", ""])
        lines.extend(f"- {recommendations[key]}" for key in weak_metrics)
    else:
        fully_scored = result["summary"]["completed_evaluations"]
        if fully_scored == len(rows) and result["summary"]["successful_evaluations"] == len(rows):
            lines.extend(["", "All cases passed the configured thresholds. Continue monitoring on a broader test set."])
        elif fully_scored:
            lines.extend([
                "",
                f"{fully_scored} case(s) were fully scored without threshold failures; "
                f"{len(rows) - fully_scored} case(s) remain incomplete.",
            ])
        else:
            lines.extend([
                "",
                "No cases were fully scored. The available output does not support an accuracy conclusion.",
            ])

    lines.extend([
        "",
        "Scores are Gemini-judged estimates on this test set, not a guarantee of production accuracy.",
        "Review failed-case evidence and expand coverage as inventory workflows change.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N dataset cases")
    args = parser.parse_args()
    print(json.dumps(run(limit=args.limit), indent=2, ensure_ascii=True))
