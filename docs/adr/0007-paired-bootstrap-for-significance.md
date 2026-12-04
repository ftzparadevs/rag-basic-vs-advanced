# 0007. Paired bootstrap before calling a difference real

- Status: Accepted · Date: 2026-12-04

## Context
The first version of this repo reported means over ~300 queries and called 0.01 nDCG "noise" by rule of thumb. With a few hundred queries, per-query scores vary a lot, and two pipelines a few hundredths apart may not be distinguishable. Rerunning the same deterministic benchmark does not help: retrieval at temperature 0 gives the same numbers every time, so run-to-run variance is not the uncertainty that matters. The uncertainty is in *which queries* happened to be in the test set.

## Decision
Keep per-query scores for every run and compare each pipeline with its baseline (BM25 for retrieval, closed-book for answers) using a paired bootstrap over queries: resample query indices 10,000 times, recompute the mean difference, report it with its 95% percentile interval. Differences whose interval excludes zero are marked `*`. Implemented in 20 lines of numpy (`stats.py`), unit-tested on a known shift and a known null.

## Consequences
- The tables say which gains are real at this sample size, instead of leaving it to the reader.
- Many pairwise comparisons inflate false positives; we compare only against one baseline per table and treat a single marginal `*` with caution.
- Latency is reported as p50/p95 from a single run; it varies with runner hardware and is meant for orders of magnitude, not decimals.
