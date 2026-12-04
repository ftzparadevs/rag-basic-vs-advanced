"""IR metrics as defined by BEIR / trec_eval: graded nDCG, recall and MRR at a cutoff."""

from __future__ import annotations

import math

Ranking = list[str]  # doc ids, best first
Judgments = dict[str, int]  # doc id -> relevance grade (0 = not relevant)


def ndcg_at_k(ranking: Ranking, rel: Judgments, k: int) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:k]))
    ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranking: Ranking, rel: Judgments, k: int) -> float:
    relevant = {d for d, g in rel.items() if g > 0}
    return len(relevant.intersection(ranking[:k])) / len(relevant) if relevant else 0.0


def mrr_at_k(ranking: Ranking, rel: Judgments, k: int) -> float:
    for i, d in enumerate(ranking[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


METRICS = {"ndcg@10": (ndcg_at_k, 10), "recall@10": (recall_at_k, 10),
           "recall@100": (recall_at_k, 100), "mrr@10": (mrr_at_k, 10)}


def per_query(run: dict[str, Ranking], qrels: dict[str, Judgments]) -> dict[str, dict[str, float]]:
    """metric -> query id -> score, for every judged query; a query missing from the run scores 0.
    Kept per query so pipelines can be compared with a paired test (stats.py)."""
    return {name: {q: fn(run.get(q, []), rel, k) for q, rel in qrels.items()} for name, (fn, k) in METRICS.items()}


def evaluate(run: dict[str, Ranking], qrels: dict[str, Judgments]) -> dict[str, float]:
    """Mean of each metric over every judged query."""
    return {name: sum(s.values()) / len(s) for name, s in per_query(run, qrels).items()}
