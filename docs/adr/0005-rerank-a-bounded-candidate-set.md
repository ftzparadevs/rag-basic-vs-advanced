# 0005. Rerank a bounded candidate set with a small cross-encoder

- Status: Accepted · Date: 2026-12-04

## Context
A cross-encoder reads the query and passage together and is usually the largest single quality gain in a retrieval stack, but its cost grows linearly with the number of passages scored per query.

## Decision
Rerank only the top 50 of the first stage with `ms-marco-MiniLM-L-6-v2` (22M parameters); positions after 50 keep their first-stage order. The benchmark reports reranking on top of both BM25 and hybrid, so the table shows whether a better first stage still matters once a reranker is added.

## Consequences
- Recall@100 is bounded by the first stage: reranking can only reorder what was retrieved. This is why first-stage recall@100 is reported next to nDCG@10.
- Reranking dominates query latency (see the latency columns). Candidate count is the knob: 20 is cheaper, 100 rarely changes nDCG@10 much but doubles cost.
- MS MARCO-trained rerankers are general-domain; on specialized corpora (biomedical) a domain reranker or a larger one (bge-reranker) may help more. The harness takes the model name as a parameter.

## Outcome (2026-12-04)
On SciFact the MS MARCO MiniLM reranker lowered hybrid nDCG@10 from 0.720 to 0.696 and raised BM25 only from 0.676 to 0.686; on NFCorpus the changes were within noise. At ~2.4 s per query on 4 CPU cores, it is not worth deploying on these domains. The decision to rerank stays in the harness as a measured option, and the next experiment is a larger or domain-tuned reranker, chosen by these same metrics.
