# 0001. Measure retrieval on human-judged benchmarks before touching generation

- Status: Accepted · Date: 2026-12-04

## Context
"Advanced RAG" tutorials add hybrid search, rerankers and query rewriting, then show a few answers that look better. Without a fixed evaluation set nobody can tell whether a technique helped, hurt, or only cost latency. Retrieval is also the ceiling of the system: the generator cannot cite a passage it never received.

## Options
1. **LLM-as-judge on generated answers** (RAGAS-style faithfulness, relevance). Measures the whole system, but the judge has its own biases and variance, costs tokens per run, and mixes retrieval and generation errors.
2. **Human-judged retrieval benchmarks** (BEIR): fixed corpora, test queries and graded relevance labels written by people. Standard metrics, comparable with published papers, deterministic, free to rerun.

## Decision
Option 2 first. Every pipeline is scored with nDCG@10 (ranking quality, graded), Recall@10 and Recall@100 (what a generator with 10 passages, or a reranker with 100 candidates, can possibly see) and MRR@10, plus per-query latency. Metrics follow the trec_eval / BEIR definitions and are unit-tested against hand computations.

**Sanity check against the literature:** the BM25 baseline is compared with the number published in the BEIR paper for the same dataset. If ours were far off, every other number would be suspect.

## Consequences
- Results are reproducible on a laptop with one command and no API keys.
- Generation quality (faithfulness, citation accuracy) is not measured yet; it is the next layer and will use the best retriever found here, so its errors are not confounded with retrieval errors.
- BEIR datasets are English and domain-specific (science, biomedical, finance). Conclusions transfer as a method, not as numbers: run the same harness on your own labeled queries.
