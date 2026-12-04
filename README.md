<div align="center">

# rag-basic-vs-advanced

**What does each "advanced RAG" technique actually buy?**
BM25, dense, hybrid and cross-encoder reranking, measured side by side on human-judged
[BEIR](https://github.com/beir-cellar/beir) benchmarks: quality, recall and latency, reproduced in CI.

[![ci](https://github.com/ftzparadevs/rag-basic-vs-advanced/actions/workflows/ci.yml/badge.svg)](https://github.com/ftzparadevs/rag-basic-vs-advanced/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-3776AB?logo=python)
![no api keys](https://img.shields.io/badge/API%20keys-none%20needed-brightgreen)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

---

## TL;DR

- **Hybrid search (BM25 + dense, fused with RRF) was the best pipeline on both datasets**, at the same latency as dense alone.
- **The off-the-shelf reranker made the hybrid pipeline worse** (SciFact nDCG@10 0.720 → 0.696) while adding ~2.4 s per query on CPU. It only helped BM25. A general-domain MS MARCO cross-encoder is not a free upgrade on scientific and biomedical text.
- **BM25 is a strong baseline**: on SciFact the dense model beats it by 0.036 nDCG@10. Skipping lexical search entirely leaves recall on the table.
- Our BM25 lands within 0.011 of the number published in the BEIR paper on both datasets, so the harness measures what it claims to.

## Results

Retrieval only, top-100 per query. nDCG@10 is graded ranking quality; Recall@100 is the most a reranker or a generator with 100 passages could ever see. Latency is per query, single-threaded loop, CPU only (GitHub Actions runner, 4 vCPUs). Models: `BAAI/bge-small-en-v1.5` (dense), `ms-marco-MiniLM-L-6-v2` (reranker, top 50). Raw numbers: [`results/`](results/), produced by [this CI run](https://github.com/ftzparadevs/rag-basic-vs-advanced/actions/runs/47248322568).

### SciFact (5,183 scientific abstracts, 300 claims)

| Pipeline | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| BM25 | 0.676 | 0.801 | 0.913 | 0.641 | 0.1 | 0.2 |
| Dense | 0.713 | 0.836 | 0.942 | 0.682 | 17.5 | 28.0 |
| **Hybrid (RRF)** | **0.720** | **0.855** | **0.965** | **0.682** | 18.0 | 29.5 |
| BM25 + rerank | 0.686 | 0.805 | 0.913 | 0.656 | 2,341 | 2,499 |
| Hybrid + rerank | 0.696 | 0.826 | 0.965 | 0.664 | 2,376 | 3,572 |

### NFCorpus (3,633 medical documents, 323 queries)

| Pipeline | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| BM25 | 0.318 | 0.145 | 0.246 | 0.522 | 0.1 | 0.2 |
| Dense | 0.344 | 0.162 | 0.311 | 0.530 | 6.0 | 13.6 |
| **Hybrid (RRF)** | **0.360** | **0.169** | **0.312** | 0.570 | 6.0 | 18.0 |
| BM25 + rerank | 0.350 | 0.160 | 0.246 | **0.584** | 2,307 | 2,413 |
| Hybrid + rerank | 0.357 | 0.169 | 0.312 | 0.583 | 2,404 | 3,520 |

### Sanity check against the literature

| Dataset | BM25 nDCG@10 here | BEIR paper (Thakur et al., 2021) |
|---|---|---|
| SciFact | 0.676 | 0.665 |
| NFCorpus | 0.318 | 0.325 |

The SciFact check runs as an assertion in CI: if BM25 drifts more than 0.03 from the paper, the build fails, because every other number would then be suspect.

## What the numbers say

1. **Fusion is cheap and robust.** RRF needs no score calibration and no tuning, and it added recall on both datasets (SciFact recall@100 0.942 → 0.965) at essentially zero latency cost on top of the dense query. It is the first "advanced" step worth taking.
2. **Rerankers are domain-sensitive.** The MS MARCO reranker re-sorted hybrid's top 50 into a *worse* order on SciFact, and moved NFCorpus by less than noise. Its gains on BM25 came mostly from MRR (first hit higher). Before paying 2+ s per query on CPU (or a GPU), test a reranker on your own labeled queries; a larger or domain-tuned one (bge-reranker, a biomedical cross-encoder) is the next experiment.
3. **Recall@100 bounds everything downstream.** Reranking cannot recover documents the first stage missed; NFCorpus recall@100 is 0.31 for every pipeline, which is the real ceiling there, not the ranking.
4. **Latency budget:** BM25 is ~0.1 ms, dense and hybrid ~6–18 ms (embedding the query dominates), the CPU reranker ~2.4 s. Those orders of magnitude decide architecture more than the third decimal of nDCG.

## Reproduce

```bash
git clone https://github.com/ftzparadevs/rag-basic-vs-advanced && cd rag-basic-vs-advanced
uv sync
uv run ragbench --datasets scifact nfcorpus     # downloads BEIR data and ONNX models, CPU only
uv run pytest                                    # metric and fusion unit tests
```

The full run takes about an hour on 4 CPU cores, almost all of it reranking (2.4 s × 623 queries × 2 pipelines) and embedding the corpora once (cached in `cache/`).

### LLM techniques (HyDE) through a gateway

HyDE (an LLM writes a hypothetical answer, which is embedded and searched) is implemented and unit-tested; its row appears when an OpenAI-compatible endpoint is configured, with token usage recorded next to the metrics:

```bash
LLM_API_KEY=sk-sy-... uv run ragbench --datasets scifact \
  --llm-base-url http://localhost:8080/v1 --llm-model smart   # e.g. through switchyard
```

It is not in the tables above yet: those were produced without any API key.

## How it works

```mermaid
flowchart LR
    D[(BEIR corpus<br/>+ judged queries)] --> B["BM25<br/>stemmed, k1=0.9 b=0.4"]
    D --> E[bge-small embeddings<br/>exact cosine]
    B --> F["RRF fusion<br/>1 / (60 + rank)"]
    E --> F
    B --> R1[cross-encoder<br/>rerank top 50]
    F --> R2[cross-encoder<br/>rerank top 50]
    B & E & F & R1 & R2 --> M[nDCG@10 · Recall@10/100 · MRR@10<br/>p50/p95 latency]
    Q[LLM via OpenAI-compatible API] -. HyDE .-> E
```

```
src/ragbench/data.py        BEIR download (path-traversal-safe) and loading
src/ragbench/metrics.py     nDCG / Recall / MRR as in trec_eval, unit-tested by hand computation
src/ragbench/retrievers.py  BM25, Dense, Hybrid (RRF), Rerank, HyDE, stdlib OpenAI-compatible client
src/ragbench/bench.py       runs every pipeline on every dataset, writes results/<dataset>.json
docs/adr/                   design decisions
```

## Design decisions

- [0001](docs/adr/0001-measure-retrieval-on-judged-benchmarks.md) Measure retrieval on human-judged benchmarks before touching generation
- [0002](docs/adr/0002-local-onnx-models.md) Local ONNX models; LLM techniques behind an OpenAI-compatible gateway
- [0003](docs/adr/0003-exact-search-over-ann.md) Exact cosine search instead of an ANN index
- [0004](docs/adr/0004-rrf-for-hybrid-fusion.md) Reciprocal Rank Fusion for hybrid search
- [0005](docs/adr/0005-rerank-a-bounded-candidate-set.md) Rerank a bounded candidate set, and what the results showed

## Limitations

- Two small English datasets; one embedding model and one reranker size. The method transfers, the exact numbers do not.
- No significance testing yet: differences under ~0.01 nDCG@10 should be treated as noise.
- Generation quality (faithfulness, citations) is not measured; it should be evaluated on top of the best retriever here.

## Roadmap

- [ ] HyDE and multi-query rewriting rows, with token cost per query
- [ ] Larger / domain rerankers (bge-reranker-base, a biomedical cross-encoder) and candidate-count sweep (20 / 50 / 100)
- [ ] FiQA (finance, 57k docs) and paired significance tests (bootstrap)
- [ ] Generation eval on the best retriever: citation accuracy and faithfulness

## Prior art

[BEIR](https://github.com/beir-cellar/beir) (benchmark and baselines),
[NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) (technique catalogue),
[langchain-ai/rag-from-scratch](https://github.com/langchain-ai/rag-from-scratch),
[ragas](https://github.com/vibrantlabsai/ragas) (LLM-based evaluation, the generation-side counterpart),
[bm25s](https://github.com/xhluca/bm25s) and [fastembed](https://github.com/qdrant/fastembed) (used here).

## License

[MIT](LICENSE)
