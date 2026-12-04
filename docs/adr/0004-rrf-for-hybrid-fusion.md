# 0004. Reciprocal Rank Fusion for hybrid search

- Status: Accepted · Date: 2026-12-04

## Context
BM25 scores are unbounded and corpus-dependent; cosine similarities live in [-1, 1] and cluster tightly. A weighted sum of raw scores silently lets one side dominate, and min-max normalization per query is sensitive to outliers.

## Decision
Fuse ranks, not scores: `score(d) = sum over retrievers of 1 / (60 + rank(d))` (Cormack, Clarke and Buettcher, 2009). Each side contributes its top 100.

## Consequences
- No weights to tune, so no risk of tuning on the test set.
- A tuned convex combination can beat RRF on a specific corpus; doing it properly needs a separate validation split, which most BEIR datasets lack. Left out on purpose.
