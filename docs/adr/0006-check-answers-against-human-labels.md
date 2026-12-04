# 0006. Check answers against human labels, not an LLM judge

- Status: Accepted · Date: 2026-12-04

## Context
Retrieval metrics stop at the passages. The question a product owner asks is whether the *answer* is right and whether its sources are real. The common tooling (ragas-style faithfulness, LLM-as-judge) scores one model's output with another model: cheap to run, but the judge has its own biases, drifts between versions, and needs its own validation before its numbers mean anything.

A hand-written eval set was also considered. It is quick to write, but a few dozen questions by the same person who built the system measure that person's expectations, have no inter-annotator check, and are too small for a significance test.

## Decision
Use SciFact claim verification (Wadden et al., 2020) as the end-to-end task. The 300 claims BEIR uses as SciFact test queries are the original dev split, where annotators labelled each claim SUPPORT, CONTRADICT or NOT_ENOUGH_INFO and marked which abstracts hold the evidence. The LLM sees the top 3 passages of a pipeline and must return a verdict plus the passage numbers it relied on. Scored per claim:

- **accuracy**: verdict equals the gold label; also macro-F1 over the three labels, since the classes are unbalanced (124 / 64 / 112)
- **grounded**: right verdict *and* at least one cited passage is a gold evidence abstract (for NOT_ENOUGH_INFO, the right verdict suffices). This catches answers that are right for the wrong reason.
- **evidence shown**: a gold evidence abstract was in the context at all, the ceiling retrieval imposes
- **bad citation**: the model cited a passage number it was never shown, a direct hallucination signal
- **unparsed**: the reply was not the requested JSON

Two controls bracket the pipelines: *closed-book* (no passages: what the model knows on its own) and *oracle* (the abstracts the claim was written from: what perfect retrieval would give).

The model is a small open one (Llama 3.2 3B) served by Ollama on the CI runner, behind the switchyard gateway. No API key, no cost, fully reproducible; the gateway meters tokens and prices them at a reference list price, so the cost column is a projection (see `deploy/switchyard.yaml`).

## Consequences
- Every number is checkable against public labels, and rerunning the workflow reproduces it.
- A 3B model is a weak reader: absolute accuracy will be far below a frontier model. The comparison between pipelines (same reader, different context) is the point, and the oracle row shows how much of the gap is the reader and how much is retrieval.
- Claim verification is narrower than open-ended QA; fluency and completeness of long answers are not measured.
