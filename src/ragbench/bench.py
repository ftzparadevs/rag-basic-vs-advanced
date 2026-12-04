"""Run every pipeline on every dataset and record quality and latency.

    uv run ragbench --datasets scifact nfcorpus
    LLM_API_KEY=... uv run ragbench --datasets scifact --llm-base-url http://localhost:8080/v1 --llm-model smart
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from datetime import date
from pathlib import Path

from . import data, metrics
from .retrievers import BM25, ChatClient, Dense, Hybrid, HyDE, Rerank, Retriever

RESULTS_DIR = Path("results")


def build(llm: ChatClient | None) -> list[Retriever]:
    bm25, dense = BM25(), Dense()
    hybrid = Hybrid(bm25, dense)
    pipelines: list[Retriever] = [bm25, dense, hybrid, Rerank(bm25), Rerank(hybrid)]
    if llm:
        pipelines.append(HyDE(dense, llm))
    return pipelines


def run_pipeline(p: Retriever, ds: data.Dataset, k: int = 100) -> dict:
    t0 = time.perf_counter()
    p.index(ds.doc_ids, ds.docs)
    index_s = time.perf_counter() - t0

    run, lat = {}, []
    for qid, text in ds.queries.items():
        t = time.perf_counter()
        run[qid] = [d for d, _ in p.search(text, k)]
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    return {
        "pipeline": p.name,
        **{m: round(v, 4) for m, v in metrics.evaluate(run, ds.qrels).items()},
        "latency_ms_p50": round(statistics.median(lat), 2),
        "latency_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 2),
        "index_s": round(index_s, 1),
    }


def table(rows: list[dict]) -> str:
    cols = ["pipeline", "ndcg@10", "recall@10", "recall@100", "mrr@10", "latency_ms_p50", "latency_ms_p95"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    ap.add_argument("--llm-base-url", help="OpenAI-compatible endpoint for HyDE (e.g. switchyard)")
    ap.add_argument("--llm-model", default="smart")
    args = ap.parse_args(argv)

    llm = None
    if args.llm_base_url:
        key = os.environ.get("LLM_API_KEY")
        if not key:
            ap.error("--llm-base-url needs LLM_API_KEY in the environment")
        llm = ChatClient(args.llm_base_url, key, args.llm_model)

    RESULTS_DIR.mkdir(exist_ok=True)
    for name in args.datasets:
        ds = data.load(name)
        print(f"\n## {name}: {len(ds.docs):,} docs, {len(ds.queries):,} judged test queries\n")
        rows = []
        for p in build(llm):
            rows.append(run_pipeline(p, ds))
            print(f"  done: {rows[-1]['pipeline']}  ndcg@10={rows[-1]['ndcg@10']}", flush=True)
        print("\n" + table(rows))
        meta = {"dataset": name, "docs": len(ds.docs), "queries": len(ds.queries), "date": str(date.today()),
                "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads, CPU only"}
        if llm:
            meta["llm_tokens"] = {"prompt": llm.prompt_tokens, "completion": llm.completion_tokens}
        (RESULTS_DIR / f"{name}.json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2))


if __name__ == "__main__":
    main()
