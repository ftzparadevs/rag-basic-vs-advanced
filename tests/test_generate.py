from ragbench.bench import parse_metrics
from ragbench.data import Verdict
from ragbench.generate import Answer, build_prompt, macro_f1, parse, score
from ragbench.retrievers import MultiQuery
from ragbench.stats import paired_bootstrap

SHOWN = ["d1", "d2", "d3"]


def test_parse_tolerates_prose_and_fences_but_checks_citations():
    raw = 'Sure!\n```json\n{"verdict": "supports", "citations": [2, "3", 7, "x"]}\n```'
    verdict, cited, invalid = parse(raw, SHOWN)
    assert verdict == "SUPPORT"
    assert cited == ["d2", "d3"]
    assert invalid == 2  # 7 was never shown, "x" is not a passage number


def test_parse_rejects_unknown_verdicts():
    assert parse('{"verdict": "MAYBE"}', SHOWN)[0] is None
    assert parse("no json here", SHOWN) == (None, [], 0)


def test_score_requires_a_gold_citation_to_count_as_grounded():
    gold = Verdict("SUPPORT", frozenset({"d2"}), frozenset({"d2"}))
    lucky = Answer("1", "SUPPORT", ["d1"], 0, SHOWN, "")
    right = Answer("1", "SUPPORT", ["d2"], 0, SHOWN, "")
    assert score(lucky, gold)["accuracy"] == 1.0 and score(lucky, gold)["grounded"] == 0.0
    assert score(right, gold)["grounded"] == 1.0
    assert score(right, gold)["evidence_shown"] == 1.0


def test_not_enough_info_is_grounded_without_citations():
    gold = Verdict("NOT_ENOUGH_INFO", frozenset(), frozenset({"d9"}))
    s = score(Answer("1", "NOT_ENOUGH_INFO", [], 0, SHOWN, ""), gold)
    assert s["grounded"] == 1.0 and s["evidence_shown"] is None


def test_macro_f1_by_hand():
    gold = {"1": Verdict("SUPPORT", frozenset(), frozenset()),
            "2": Verdict("CONTRADICT", frozenset(), frozenset()),
            "3": Verdict("NOT_ENOUGH_INFO", frozenset(), frozenset())}
    answers = [Answer("1", "SUPPORT", [], 0, [], ""), Answer("2", "SUPPORT", [], 0, [], ""),
               Answer("3", "NOT_ENOUGH_INFO", [], 0, [], "")]
    # SUPPORT: tp1 fp1 -> 2/3; CONTRADICT: 0; NEI: 1 -> mean 5/9
    assert abs(macro_f1(answers, gold) - 5 / 9) < 1e-9


def test_closed_book_prompt_has_no_passages():
    assert "Passages" not in build_prompt("c", [])
    assert "[2] two" in build_prompt("c", [("a", "one"), ("b", "two")])


def test_bootstrap_separates_signal_from_noise():
    a = [0.0, 1.0] * 50
    better = paired_bootstrap(a, [x + 0.1 for x in a])
    assert abs(better["diff"] - 0.1) < 1e-9 and better["ci_low"] > 0 and better["p"] < 0.01
    same = paired_bootstrap(a, a[1:] + a[:1])  # same mean, shuffled per query
    assert same["ci_low"] <= 0 <= same["ci_high"] and same["p"] > 0.05


class _FakeLLM:
    model = "fake"

    def complete(self, prompt, max_tokens=200):
        return "1. 1,000 genomes variants\n- rare variant penetrance\n\n3) third\nfourth"


def test_multiquery_strips_list_markers_not_numbers():
    mq = MultiQuery.__new__(MultiQuery)
    mq.llm, mq.n = _FakeLLM(), 3
    assert mq.rewrites("q") == ["1,000 genomes variants", "rare variant penetrance", "third"]


def test_parse_metrics_sums_switchyard_counters():
    text = """# HELP switchyard_cost_usd_total Estimated spend in USD.
switchyard_cost_usd_total{key="bench",provider="local"} 0.25
switchyard_tokens_total{direction="input",key="bench",provider="local"} 1000
switchyard_tokens_total{direction="output",key="bench",provider="local"} 40
switchyard_requests_total{alias="rag",code="200",key="bench"} 3
switchyard_requests_total{alias="rag",code="429",key="bench"} 1"""
    assert parse_metrics(text) == {"cost_usd": 0.25, "input_tokens": 1000, "output_tokens": 40, "requests": 4}


def test_every_non_llm_pipeline_builds_without_an_llm(monkeypatch):
    from ragbench import bench

    class _Stub:
        def __init__(self, *a, **k):
            self.name = "stub"

    for cls in ("Dense", "Rerank"):  # avoid loading ONNX models in a unit test
        monkeypatch.setattr(bench, cls, _Stub)
    for name in bench.RETRIEVERS:
        if name not in bench.NEEDS_LLM:
            bench.build(name, None)


def test_bootstrap_p_is_a_probability_on_ties():
    a = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    b = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]  # same mean, discrete scores
    r = paired_bootstrap(a, b)
    assert r["diff"] == 0 and r["p"] == 1.0
