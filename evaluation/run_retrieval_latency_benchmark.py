import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from evaluation.metrics import aggregate_metrics, retrieval_metrics
from RAG.retriever import (
    clear_query_embedding_cache,
    get_query_embedding_cache_stats,
    retrieve_documents,
)


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset.json"
BASELINE = ROOT / "before_latency_optimization.json"
RESULTS = ROOT / "latency_benchmark.json"


def _pages(documents: list) -> list[int]:
    return [
        int(document.metadata["page_label"])
        for document in documents
        if str(document.metadata.get("page_label", "")).isdigit()
    ]


def _sample(query: str) -> dict:
    diagnostics = {}
    started = time.perf_counter()
    documents = retrieve_documents(query, diagnostics=diagnostics)
    elapsed = time.perf_counter() - started
    return {
        "query": query,
        "retrieved_pages": _pages(documents),
        "request_wall_seconds": elapsed,
        **diagnostics,
    }


def run() -> dict:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    clear_query_embedding_cache()

    # Run the full fixed evaluation first in a fresh process/cache so the
    # before/after comparison uses the same cold-start and unique-query mix.
    current_rows = []
    for case in cases:
        row = _sample(case["question"])
        row.update({
            "id": case["id"],
            "relevant_pages": case["relevant_pages"],
            **retrieval_metrics(row["retrieved_pages"], case["relevant_pages"]),
        })
        current_rows.append(row)
    baseline_rows = {row["id"]: row for row in baseline["rows"]}
    result_consistency = {
        row["id"]: row["retrieved_pages"] == baseline_rows[row["id"]]["retrieved_pages"]
        for row in current_rows
    }

    # Isolate cache behavior from the fixed-set comparison above.
    clear_query_embedding_cache()
    first_query = cases[0]["question"]
    different_query = cases[1]["question"]
    concurrent_query = cases[2]["question"]
    cache_miss = _sample(first_query)
    cache_hit = _sample(first_query)
    different_query_result = _sample(different_query)

    concurrent_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-benchmark") as executor:
        concurrent_results = list(executor.map(lambda _: _sample(concurrent_query), range(4)))
    concurrent_wall_seconds = time.perf_counter() - concurrent_started
    concurrent_pages = [row["retrieved_pages"] for row in concurrent_results]

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline_version": baseline.get("version"),
        "baseline_mean_latency_seconds": baseline.get("mean_latency_seconds"),
        "scenarios": {
            "new_query_cache_miss": cache_miss,
            "same_query_cache_hit": cache_hit,
            "different_query": different_query_result,
            "four_concurrent_identical_requests": {
                "requests": concurrent_results,
                "wall_seconds": concurrent_wall_seconds,
                "retrieval_results_consistent": all(pages == concurrent_pages[0] for pages in concurrent_pages),
                "all_branches_overlapped": all(
                    row["retrieval_branches_overlapped"] for row in concurrent_results
                ),
                "cache_statuses": [row["cache_status"] for row in concurrent_results],
            },
        },
        "evaluation": {
            "mean_latency_seconds": sum(row["total_retrieval_seconds"] for row in current_rows)
            / max(len(current_rows), 1),
            "aggregate_accuracy": aggregate_metrics([
                {key: row[key] for key in ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")}
                for row in current_rows
            ]),
            "results_consistent_with_baseline": result_consistency,
            "rows": current_rows,
        },
        "query_embedding_cache": get_query_embedding_cache_stats(),
        "note": "Provider embedding time is recorded on cache misses; cache hits report 0 seconds and no embedding API call.",
    }
    RESULTS.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
