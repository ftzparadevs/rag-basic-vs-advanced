"""End-to-end: does better retrieval produce better *answers*?

The task is SciFact claim verification. The LLM reads the top-k passages a pipeline retrieved
and must answer SUPPORT, CONTRADICT or NOT_ENOUGH_INFO, citing the passages it relied on.
Annotators labelled every claim and marked which abstracts hold the evidence, so both the
verdict and its citations are checked against human labels; no LLM judge is involved (ADR 0006).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .data import VERDICTS, Verdict
from .retrievers import ChatClient

PASSAGE_CHARS = 1500  # bounds the prompt; SciFact abstracts are ~250 words

PROMPT = """You check scientific claims against evidence.

{context}
Claim: {claim}

Reply with one JSON object and nothing else:
{{"verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO", "citations": [numbers of the passages your verdict relies on]}}
{rules}"""

RULES_RAG = ("Use only the passages above. If they do not settle the claim, answer NOT_ENOUGH_INFO "
             "with no citations. Cite only passage numbers shown above.")
RULES_CLOSED = "No passages are given: answer from your own knowledge, with an empty citation list."


@dataclass
class Answer:
    claim_id: str
    verdict: str | None  # None when the reply could not be parsed
    cited: list[str]  # doc ids of valid citations
    invalid_citations: int  # citation numbers that point at no shown passage
    shown: list[str]  # doc ids given to the model, in order
    raw: str


def build_prompt(claim: str, passages: list[tuple[str, str]]) -> str:
    if not passages:
        return PROMPT.format(context="", claim=claim, rules=RULES_CLOSED)
    ctx = "".join(f"[{i}] {text[:PASSAGE_CHARS]}\n\n" for i, (_, text) in enumerate(passages, 1))
    return PROMPT.format(context="Passages:\n\n" + ctx, claim=claim, rules=RULES_RAG)


def parse(raw: str, shown: list[str]) -> tuple[str | None, list[str], int]:
    """Lenient on formatting (small models wrap JSON in prose or code fences), strict on content."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        obj = {}
    verdict = str(obj.get("verdict", "")).strip().upper().replace(" ", "_")
    verdict = {"NEI": "NOT_ENOUGH_INFO", "SUPPORTS": "SUPPORT", "CONTRADICTS": "CONTRADICT"}.get(verdict, verdict)
    cited, invalid = [], 0
    raw_cites = obj.get("citations") or []
    for c in raw_cites if isinstance(raw_cites, list) else [raw_cites]:
        try:
            n = int(str(c).strip("[] "))
        except ValueError:
            invalid += 1
            continue
        if 1 <= n <= len(shown):
            cited.append(shown[n - 1])
        else:
            invalid += 1
    return (verdict if verdict in VERDICTS else None), list(dict.fromkeys(cited)), invalid


def answer(llm: ChatClient, claim_id: str, claim: str, passages: list[tuple[str, str]]) -> Answer:
    raw = llm.complete(build_prompt(claim, passages), max_tokens=60)
    shown = [d for d, _ in passages]
    verdict, cited, invalid = parse(raw, shown)
    return Answer(claim_id, verdict, cited, invalid, shown, raw)


def score(a: Answer, gold: Verdict) -> dict[str, float | None]:
    """Per-claim scores. `grounded` is the strict one: right verdict AND, unless the gold
    answer is NOT_ENOUGH_INFO, at least one citation is an abstract the annotators marked as evidence."""
    correct = a.verdict == gold.label
    if gold.label == "NOT_ENOUGH_INFO":
        grounded = correct
        evidence_shown = None  # nothing to find
    else:
        grounded = correct and bool(gold.evidence.intersection(a.cited))
        evidence_shown = float(bool(gold.evidence.intersection(a.shown)))
    return {"accuracy": float(correct), "grounded": float(grounded), "evidence_shown": evidence_shown,
            "invalid_citation": float(a.invalid_citations > 0), "unparsed": float(a.verdict is None)}


def macro_f1(answers: list[Answer], gold: dict[str, Verdict]) -> float:
    f1s = []
    for label in VERDICTS:
        tp = sum(a.verdict == label and gold[a.claim_id].label == label for a in answers)
        fp = sum(a.verdict == label and gold[a.claim_id].label != label for a in answers)
        fn = sum(a.verdict != label and gold[a.claim_id].label == label for a in answers)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)
