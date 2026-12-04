import math

from ragbench.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k
from ragbench.retrievers import rrf


def test_ndcg_graded_matches_hand_computation():
    rel = {"a": 2, "b": 1, "c": 0}
    ranking = ["c", "a", "b"]
    dcg = 0 + 2 / math.log2(3) + 1 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(ndcg_at_k(ranking, rel, 10), dcg / idcg)
    assert ndcg_at_k(["a", "b"], rel, 10) == 1.0
    assert ndcg_at_k(["x"], {}, 10) == 0.0


def test_ndcg_cutoff_applies_to_ideal_too():
    rel = {d: 1 for d in "abcdefghijkl"}  # 12 relevant, cutoff 10
    assert ndcg_at_k(list("abcdefghij"), rel, 10) == 1.0


def test_recall_and_mrr():
    rel = {"a": 1, "b": 1, "z": 0}
    assert recall_at_k(["x", "a"], rel, 10) == 0.5
    assert recall_at_k(["x", "a"], rel, 1) == 0.0
    assert mrr_at_k(["z", "x", "b"], rel, 10) == 1 / 3  # grade 0 is not relevant
    assert mrr_at_k(["x"], rel, 10) == 0.0


def test_missing_query_counts_as_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    m = evaluate({"q1": ["a"]}, qrels)
    assert m["ndcg@10"] == 0.5 and m["recall@100"] == 0.5


def test_rrf_rewards_agreement_and_ignores_score_scale():
    lexical = [("a", 50.0), ("b", 40.0), ("c", 1.0)]
    dense = [("b", 0.9), ("c", 0.8), ("a", 0.1)]
    fused = [d for d, _ in rrf([lexical, dense], k=3)]
    assert fused[0] == "b"  # ranked 2nd and 1st beats 1st and 3rd
    assert set(fused) == {"a", "b", "c"}
