import json
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluation.metrics import aggregate_metrics, retrieval_metrics
from RAG.retriever import get_query_embedding_cache_stats, get_retriever, retrieve_documents
from RAG.vector_db import COLLECTION_NAME


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset.json"
RESULTS = ROOT / "results.json"


def run() -> dict:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    collection = get_retriever().vectorstore._collection
    dense_enabled = collection.count() > 0
    rows = []
    for case in cases:
        diagnostics = {}
        started = time.perf_counter()
        documents = retrieve_documents(case["question"], diagnostics=diagnostics)
        latency = time.perf_counter() - started
        pages = [int(doc.metadata["page_label"]) for doc in documents if doc.metadata.get("page_label", "").isdigit()]
        rows.append({
            "id": case["id"],
            "question": case["question"],
            "relevant_pages": case["relevant_pages"],
            "retrieved_pages": pages,
            **retrieval_metrics(pages, case["relevant_pages"]),
            "latency_seconds": latency,
            "query_embedding_seconds": diagnostics.get("query_embedding_seconds", 0.0),
            "dense_retrieval_seconds": diagnostics.get("dense_retrieval_seconds", 0.0),
            "bm25_retrieval_seconds": diagnostics.get("bm25_retrieval_seconds", 0.0),
            "rrf_seconds": diagnostics.get("rrf_seconds", 0.0),
            "cache_status": diagnostics.get("cache_status"),
            "retrieval_branches_overlapped": diagnostics.get("retrieval_branches_overlapped", False),
            "token_usage": None if dense_enabled else {"input": 0, "output": 0},
            "estimated_cost_usd": None if dense_enabled else 0.0,
        })
    result = {
        "version": "hybrid_bm25_dense_rrf" if dense_enabled else "bm25_clean_fallback",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATASET.name),
        "collection": COLLECTION_NAME,
        "k": 3,
        "aggregate": {
            **aggregate_metrics([
                {key: row[key] for key in ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")}
                for row in rows
            ]),
            "latency_seconds": sum(row["latency_seconds"] for row in rows) / max(len(rows), 1),
        },
        "mean_latency_seconds": sum(row["latency_seconds"] for row in rows) / max(len(rows), 1),
        "timing_aggregate": aggregate_metrics([
            {
                "query_embedding_seconds": row["query_embedding_seconds"],
                "dense_retrieval_seconds": row["dense_retrieval_seconds"],
                "bm25_retrieval_seconds": row["bm25_retrieval_seconds"],
                "rrf_seconds": row["rrf_seconds"],
                "retrieval_branches_overlapped": float(row["retrieval_branches_overlapped"]),
            }
            for row in rows
        ]),
        "rows": rows,
        "query_embedding_cache": get_query_embedding_cache_stats(),
        "note": (
            "Embedding provider calls were made, but token usage and cost were not exposed by the current client/configuration."
            if dense_enabled
            else "No embedding provider call was made; token usage and cost are zero for the BM25 fallback."
        ),
    }
    RESULTS.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
