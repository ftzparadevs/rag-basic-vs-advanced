# 0002. Local ONNX models for the baseline; LLM techniques behind an OpenAI-compatible gateway

- Status: Accepted · Date: 2026-12-04

## Decision
Embeddings (`BAAI/bge-small-en-v1.5`, 384 dims) and the cross-encoder (`ms-marco-MiniLM-L-6-v2`) run locally through ONNX Runtime (fastembed): no GPU, no PyTorch, no API key, about 150 MB of models. Techniques that need an LLM (HyDE today, query rewriting next) call any OpenAI-compatible endpoint; the intended one is [switchyard](https://github.com/ftzparadevs/switchyard), which adds fallback, caching (temperature 0) and token accounting.

## Consequences
- Anyone can reproduce the core table on a CPU.
- Small models understate absolute quality; larger embedders (bge-base, API embeddings) raise every dense row. The *relative* effect of each technique is the finding, and the harness takes a model name to check how it holds at other sizes.
- LLM rows only appear when an endpoint is configured, and their token usage is recorded next to the metrics, because "better" at 50x the cost per query is a different decision.
