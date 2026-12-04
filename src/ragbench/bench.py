"""Measure retrieval quality, answer quality, latency and cost, one pipeline at a time.

    uv run ragbench run --dataset scifact --pipeline hybrid
    uv run ragbench run --dataset scifact --pipeline hybrid --answer --llm-base-url http://localhost:8080/v1
    uv run ragbench report                 # tables + paired bootstrap from results/runs/
    uv run ragbench ask "Vitamin D supplementation reduces fracture risk." --llm-base-url ...

LLM calls go to any OpenAI-compatible endpoint; in CI that is the switchyard gateway in front
of a local model, so tokens and cost are metered by the gateway, not estimated here.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import urllib.request
from datetime import date
from pathlib import Path

from . import data, generate, metrics, stats
from .retrievers import (
    BM25,
    ChatClient,
    Dense,
    Hybrid,
    HyDE,
    MultiQuery,
    Rerank,
    Retriever,
)

RUNS_DIR = Path("results/runs")
RETRIEVERS = ["bm25", "dense", "hybrid", "bm25+rerank", "hybrid+rerank", "hyde", "multiquery"]
NO_RETRIEVAL = ["closed-book", "oracle"]  # answer-only conditions: no passages / the gold passages
NEEDS_LLM = {"hyde", "multiquery"}


def build(name: str, llm: ChatClient | None) -> Retriever:
    if name in NEEDS_LLM and llm is None:
        raise SystemExit(f"pipeline {name} needs --llm-base-url")
    if name == "bm25":
        return BM25()
    if name == "bm25+rerank":
        return Rerank(BM25())
    dense = Dense()
    if name == "dense":
        return dense
    if name == "hyde":
        return HyDE(dense, llm)
    hybrid = Hybrid(BM25(), dense)
    if name == "hybrid+rerank":
        return Rerank(hybrid)
    if name == "multiquery":
        return MultiQuery(hybrid, llm)
    return hybrid


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return round(xs[int(q * (len(xs) - 1))], 1)


def run(args: argparse.Namespace) -> Path:
    llm = client(args)
    ds = data.load(args.dataset)
    qids = list(ds.queries)[: args.limit] if args.limit else list(ds.queries)
    out: dict = {"meta": {"dataset": args.dataset, "pipeline": args.pipeline, "queries": len(qids),
                          "docs": len(ds.docs), "date": str(date.today()),
                          "machine": f"{platform.machine()}, {os.cpu_count()} threads, CPU only"}}

    gw_before = gateway_metrics(args.llm_base_url) if llm else {}
    rankings: dict[str, list[str]] = {}
    if args.pipeline in RETRIEVERS:
        p = build(args.pipeline, llm)
        t0 = time.perf_counter()
        p.index(ds.doc_ids, ds.docs)
        out["meta"]["index_s"] = round(time.perf_counter() - t0, 1)
        lat = []
        for i, qid in enumerate(qids, 1):
            t = time.perf_counter()
            rankings[qid] = [d for d, _ in p.search(ds.queries[qid], 100)]
            lat.append((time.perf_counter() - t) * 1000)
            progress("retrieve", i, len(qids))
        qrels = {q: ds.qrels[q] for q in qids}
        per_q = metrics.per_query(rankings, qrels)
        out["retrieval"] = {m: round(statistics.fmean(s.values()), 4) for m, s in per_q.items()}
        out["retrieval"] |= {"latency_ms_p50": pct(lat, 0.5), "latency_ms_p95": pct(lat, 0.95)}
        out["per_query"] = {m: {q: round(v, 4) for q, v in s.items()} for m, s in per_q.items()}
        out["meta"]["name"] = p.name

    if args.answer:
        if llm is None:
            raise SystemExit("--answer needs --llm-base-url")
        if args.dataset != "scifact":
            raise SystemExit("answers are checked against SciFact verdict labels; use --dataset scifact")
        out["answers"] = answer_all(llm, ds, qids, rankings, args)
        out.setdefault("per_query", {}).update(out["answers"].pop("per_query"))

    if llm:
        out["llm"] = {"model": llm.model, "prompt_tokens": llm.prompt_tokens,
                      "completion_tokens": llm.completion_tokens,
                      # this run's share only: the gateway may have served earlier runs
                      "gateway": {k: round(v - gw_before.get(k, 0.0), 6)
                                  for k, v in gateway_metrics(args.llm_base_url).items()}}

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{args.dataset}__{args.pipeline}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {path}")
    return path


def answer_all(llm: ChatClient, ds: data.Dataset, qids: list[str], rankings: dict[str, list[str]],
               args: argparse.Namespace) -> dict:
    gold = data.load_verdicts()
    text = dict(zip(ds.doc_ids, ds.docs))
    answers, scores, lat = [], [], []
    for i, qid in enumerate(qids, 1):
        if args.pipeline == "closed-book":
            shown = []
        elif args.pipeline == "oracle":
            shown = sorted(gold[qid].cited)[: args.top_k]
        else:
            shown = rankings[qid][: args.top_k]
        t = time.perf_counter()
        a = generate.answer(llm, qid, ds.queries[qid], [(d, text[d]) for d in shown])
        lat.append((time.perf_counter() - t) * 1000)
        answers.append(a)
        scores.append(generate.score(a, gold[qid]))
        progress("answer", i, len(qids))

    keys = scores[0].keys()
    summary = {k: round(statistics.fmean(s[k] for s in scores if s[k] is not None), 4) for k in keys}
    summary["macro_f1"] = round(generate.macro_f1(answers, gold), 4)
    summary |= {"top_k": 0 if args.pipeline == "closed-book" else args.top_k,
                "llm_latency_ms_p50": pct(lat, 0.5), "llm_latency_ms_p95": pct(lat, 0.95)}
    per_q = {k: {q: s[k] for q, s in zip(qids, scores) if s[k] is not None} for k in ("accuracy", "grounded")}
    return {**summary, "per_query": per_q,
            "samples": [{"claim": a.claim_id, "verdict": a.verdict, "gold": gold[a.claim_id].label,
                         "cited": a.cited, "raw": a.raw} for a in answers]}


def gateway_metrics(base_url: str) -> dict[str, float]:
    """Token and cost counters as the gateway metered them (switchyard /metrics). Best effort:
    an endpoint that is not switchyard simply has none."""
    url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return parse_metrics(resp.read().decode())
    except OSError:
        return {}


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for ln in text.splitlines():  # e.g. switchyard_tokens_total{direction="input",key="bench",provider="local"} 1234
        name = ln.split("{")[0].split(" ")[0]
        if name == "switchyard_cost_usd_total":
            key = "cost_usd"
        elif name == "switchyard_requests_total":
            key = "requests"
        elif name == "switchyard_tokens_total":
            key = "input_tokens" if 'direction="input"' in ln else "output_tokens"
        else:
            continue
        out[key] = out.get(key, 0.0) + float(ln.rsplit(" ", 1)[1])
    return out


def client(args: argparse.Namespace) -> ChatClient | None:
    if not getattr(args, "llm_base_url", None):
        return None
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("--llm-base-url needs LLM_API_KEY in the environment")
    return ChatClient(args.llm_base_url, key, args.llm_model, timeout=300)


def progress(stage: str, i: int, n: int) -> None:
    if i == n or i % 25 == 0:
        print(f"  {stage} {i}/{n}", flush=True)


# ---------------------------------------------------------------- report


def report(args: argparse.Namespace) -> None:
    runs = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*.json"))]
    md = [f"<!-- generated by `ragbench report` from {RUNS_DIR}/ -->"]
    for dataset in sorted({r["meta"]["dataset"] for r in runs}):
        rs = [r for r in runs if r["meta"]["dataset"] == dataset]
        md += retrieval_section(dataset, [r for r in rs if "retrieval" in r])
        md += answer_section([r for r in rs if "answers" in r])
    Path(args.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


def order(rs: list[dict], names: list[str]) -> list[dict]:
    return sorted(rs, key=lambda r: names.index(r["meta"]["pipeline"]))


def compare(base: dict, other: dict, metric: str) -> str:
    a, b = base["per_query"][metric], other["per_query"][metric]
    common = sorted(a.keys() & b.keys())
    if other is base or not common:
        return "baseline"
    s = stats.paired_bootstrap([a[q] for q in common], [b[q] for q in common])
    mark = "" if s["ci_low"] <= 0 <= s["ci_high"] else " \\*"
    return f"{s['diff']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]{mark}"


def retrieval_section(dataset: str, rs: list[dict]) -> list[str]:
    if not rs:
        return []
    rs = order(rs, RETRIEVERS)
    base = next((r for r in rs if r["meta"]["pipeline"] == "bm25"), rs[0])
    out = [f"\n### {dataset}: retrieval ({rs[0]['meta']['queries']} queries, {rs[0]['meta']['docs']:,} docs)\n",
           "| Pipeline | nDCG@10 | Δ vs BM25 [95% CI] | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rs:
        m = r["retrieval"]
        out.append(f"| {r['meta']['pipeline']} | {m['ndcg@10']:.3f} | {compare(base, r, 'ndcg@10')} | "
                   f"{m['recall@10']:.3f} | {m['recall@100']:.3f} | {m['mrr@10']:.3f} | "
                   f"{m['latency_ms_p50']:,} | {m['latency_ms_p95']:,} |")
    return out


def answer_section(rs: list[dict]) -> list[str]:
    if not rs:
        return []
    rs = order(rs, NO_RETRIEVAL[:1] + RETRIEVERS + NO_RETRIEVAL[1:])
    base = next((r for r in rs if r["meta"]["pipeline"] == "closed-book"), rs[0])
    model = rs[0]["llm"]["model"]
    out = [(f"\n### SciFact: answers ({rs[0]['meta']['queries']} claims, top-{rs[0]['answers']['top_k'] or 3} "
           f"passages to `{model}`)\n"),
           ("| Context | Accuracy | Δ vs closed-book [95% CI] | Grounded | Macro-F1 | Evidence shown | "
           "Bad citation | Unparsed | LLM p50 ms | Tokens / query | Cost / 1k queries |"),
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        a, llm, n = r["answers"], r["llm"], r["meta"]["queries"]
        gw = llm.get("gateway") or {}
        tokens = gw.get("input_tokens", llm["prompt_tokens"]) + gw.get("output_tokens", llm["completion_tokens"])
        cost = f"${gw['cost_usd'] / n * 1000:.3f}" if "cost_usd" in gw else "n/a"
        shown = "n/a" if r["meta"]["pipeline"] == "closed-book" else f"{a['evidence_shown']:.3f}"
        out.append(f"| {r['meta']['pipeline']} | {a['accuracy']:.3f} | {compare(base, r, 'accuracy')} | "
                   f"{a['grounded']:.3f} | {a['macro_f1']:.3f} | {shown} | {a['invalid_citation']:.3f} | "
                   f"{a['unparsed']:.3f} | {a['llm_latency_ms_p50']:,} | {tokens / n:,.0f} | {cost} |")
    return out


# ---------------------------------------------------------------- demo


def ask(args: argparse.Namespace) -> None:
    """One claim, end to end, printed for humans (this is what the README GIF records)."""
    llm = client(args)
    ds = data.load("scifact")
    text = dict(zip(ds.doc_ids, ds.docs))
    p = build(args.pipeline, llm)
    p.index(ds.doc_ids, ds.docs)

    t = time.perf_counter()
    hits = p.search(args.claim, args.top_k)
    print(f"\n{p.name}: top {args.top_k} of {len(ds.docs):,} abstracts in {(time.perf_counter() - t) * 1000:.0f} ms\n")
    for i, (d, _) in enumerate(hits, 1):
        title = text[d].split("\n", 1)[0]
        print(f"  [{i}] {title[:96]}")
    if llm is None:
        return
    t = time.perf_counter()
    a = generate.answer(llm, "demo", args.claim, [(d, text[d]) for d, _ in hits])
    print(f"\nswitchyard alias '{llm.model}', {(time.perf_counter() - t):.1f} s, "
          f"{llm.prompt_tokens + llm.completion_tokens} tokens\n")
    cites = ", ".join(f"[{[d for d, _ in hits].index(c) + 1}]" for c in a.cited) or "none"
    print(f"  verdict:   {a.verdict}\n  citations: {cites}")
    qid = next((q for q, c in ds.queries.items() if c == args.claim), None)
    if qid:  # a SciFact test claim: show what the annotators said
        print(f"  gold:      {data.load_verdicts()[qid].label} (SciFact annotators)")
    gw = gateway_metrics(args.llm_base_url)
    if "cost_usd" in gw:
        print(f"  metered:   ${gw['cost_usd']:.6f} so far (switchyard /metrics)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def llm_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--llm-base-url", help="OpenAI-compatible endpoint, e.g. switchyard (http://localhost:8080/v1)")
        p.add_argument("--llm-model", default="rag", help="model or gateway alias")

    r = sub.add_parser("run", help="one pipeline on one dataset")
    r.add_argument("--dataset", default="scifact", choices=["scifact", "nfcorpus"])
    r.add_argument("--pipeline", required=True, choices=RETRIEVERS + NO_RETRIEVAL)
    r.add_argument("--answer", action="store_true", help="also generate and check answers (SciFact)")
    r.add_argument("--top-k", type=int, default=3, help="passages shown to the LLM")
    r.add_argument("--limit", type=int, help="first N queries only (smoke tests)")
    llm_flags(r)
    r.set_defaults(fn=run)

    rp = sub.add_parser("report", help="tables and significance tests from results/runs/")
    rp.add_argument("--out", default="results/REPORT.md")
    rp.set_defaults(fn=report)

    a = sub.add_parser("ask", help="one claim end to end, for humans")
    a.add_argument("claim")
    a.add_argument("--pipeline", default="hybrid", choices=RETRIEVERS)
    a.add_argument("--top-k", type=int, default=3)
    llm_flags(a)
    a.set_defaults(fn=ask)

    args = ap.parse_args(argv)
    if args.cmd == "run" and args.pipeline in NO_RETRIEVAL and not args.answer:
        ap.error(f"{args.pipeline} has no retrieval step; it only makes sense with --answer")
    args.fn(args)


if __name__ == "__main__":
    main()
