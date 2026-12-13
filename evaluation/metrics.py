from collections.abc import Sequence
import math


def retrieval_metrics(retrieved_pages: Sequence[int], relevant_pages: Sequence[int]) -> dict[str, float]:
    relevant = set(relevant_pages)
    retrieved = list(dict.fromkeys(retrieved_pages))
    hits = [page in relevant for page in retrieved]
    recall = len({page for page in retrieved if page in relevant}) / max(len(relevant), 1)
    precision = sum(hits) / max(len(retrieved), 1)
    reciprocal_rank = next(
        (1 / rank for rank, is_relevant in enumerate(hits, start=1) if is_relevant),
        0.0,
    )
    dcg = sum(int(is_relevant) / math.log2(rank + 1) for rank, is_relevant in enumerate(hits, start=1))
    ideal_hits = min(len(relevant), len(retrieved))
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr": reciprocal_rank,
        "ndcg_at_k": dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def aggregate_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
