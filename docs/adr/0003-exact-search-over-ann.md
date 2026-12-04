# 0003. Exact cosine search instead of an ANN index

- Status: Accepted · Date: 2026-12-04

## Context
Vector databases default to approximate nearest-neighbour indexes (HNSW, IVF). They trade recall for speed and add a service to run.

## Decision
Normalized embeddings in one NumPy matrix; search is a matrix-vector product plus `argpartition`. For the corpora here (thousands to tens of thousands of vectors) this takes about a millisecond and is exact, so measured differences come from the retrieval technique, not from index approximation.

## Consequences
- Memory is `docs x dims x 4 bytes` (57k x 384 = 88 MB). Exact search stays practical to roughly 1M vectors on one machine.
- Beyond that, or with frequent writes and filtering, use pgvector (HNSW) or a dedicated store, and measure its recall@k against this exact baseline before trusting it.
