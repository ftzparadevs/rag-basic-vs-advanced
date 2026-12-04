"""Retrieval pipelines, from the naive baseline to the "advanced" stack.

Every retriever exposes the same two calls, so the benchmark treats them alike:
    index(doc_ids, docs)            once per corpus
    search(query, k) -> [(id, s)]   per query, best first
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import bm25s
import numpy as np
import onnxruntime
import Stemmer

onnxruntime.set_default_logger_severity(3)  # errors only: hide hardware-probing warnings on CI runners

Hit = tuple[str, float]
CACHE_DIR = Path("cache")


class Retriever(Protocol):
    name: str

    def index(self, doc_ids: list[str], docs: list[str]) -> None: ...
    def search(self, query: str, k: int) -> list[Hit]: ...


class BM25:
    """Lexical baseline: Okapi BM25 with English stemming and stopwords (k1=0.9, b=0.4,
    the Anserini/Lucene defaults BEIR reports against)."""

    name = "bm25"

    def __init__(self) -> None:
        self._stemmer = Stemmer.Stemmer("english")
        self._model = bm25s.BM25(k1=0.9, b=0.4)
        self._ids: list[str] = []

    def _tok(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self._stemmer, show_progress=False)

    def index(self, doc_ids: list[str], docs: list[str]) -> None:
        self._ids = doc_ids
        self._model.index(self._tok(docs), show_progress=False)

    def search(self, query: str, k: int) -> list[Hit]:
        k = min(k, len(self._ids))
        idx, scores = self._model.retrieve(self._tok([query]), k=k, show_progress=False)
        return [(self._ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if s > 0]


class Dense:
    """Bi-encoder embeddings + exact cosine search. Brute force is exact and, for corpora
    under ~1M vectors, fast enough that an ANN index would only add recall loss (ADR 0003)."""

    # BGE v1.5 recommends this instruction on queries (not documents) for retrieval.
    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: Path = CACHE_DIR) -> None:
        from fastembed import TextEmbedding

        self.name = f"dense[{model.split('/')[-1]}]"
        self._model_name = model
        self._model = TextEmbedding(model)
        self._cache_dir = cache_dir
        self._ids: list[str] = []
        self._matrix = np.empty((0, 0), dtype=np.float32)

    def _cache_path(self, doc_ids: list[str], docs: list[str]) -> Path:
        h = hashlib.sha256(self._model_name.encode())
        for i, d in zip(doc_ids, docs):
            h.update(i.encode()); h.update(d.encode())
        return self._cache_dir / f"{h.hexdigest()[:16]}.npy"

    def index(self, doc_ids: list[str], docs: list[str]) -> None:
        self._ids = doc_ids
        path = self._cache_path(doc_ids, docs)
        if path.exists():
            self._matrix = np.load(path)
            return
        m = np.asarray(list(self._model.embed(docs, batch_size=64)), dtype=np.float32)
        self._matrix = m / np.linalg.norm(m, axis=1, keepdims=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self._matrix)

    def embed_query(self, text: str) -> np.ndarray:
        q = np.asarray(next(iter(self._model.query_embed(self.QUERY_INSTRUCTION + text))), dtype=np.float32)
        return q / np.linalg.norm(q)

    def search_vector(self, q: np.ndarray, k: int) -> list[Hit]:
        scores = self._matrix @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def search(self, query: str, k: int) -> list[Hit]:
        return self.search_vector(self.embed_query(query), k)


def rrf(rankings: list[list[Hit]], k: int, c: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): score = sum 1 / (c + rank).
    Uses ranks only, so BM25 scores (unbounded) and cosines ([-1, 1]) need no calibration."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (c + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])[:k]


class Hybrid:
    """Lexical + dense, fused with RRF. Each side retrieves `depth` candidates."""

    def __init__(self, lexical: BM25, dense: Dense, depth: int = 100) -> None:
        self.name = "hybrid(bm25+dense, rrf)"
        self.lexical, self.dense, self.depth = lexical, dense, depth

    def index(self, doc_ids: list[str], docs: list[str]) -> None:
        self.lexical.index(doc_ids, docs)
        self.dense.index(doc_ids, docs)  # embeddings are cached on disk, so re-indexing is cheap

    def search(self, query: str, k: int) -> list[Hit]:
        return rrf([self.lexical.search(query, self.depth), self.dense.search(query, self.depth)], k)


class Rerank:
    """Second stage: a cross-encoder reads (query, passage) together and rescores the top
    `candidates` of a first-stage retriever. Hits below the cutoff keep first-stage order."""

    def __init__(self, first_stage: Retriever, model: str = "Xenova/ms-marco-MiniLM-L-6-v2",
                 candidates: int = 50) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = f"{first_stage.name} + rerank[{model.split('/')[-1]}@{candidates}]"
        self.first_stage, self.candidates = first_stage, candidates
        self._model = TextCrossEncoder(model)
        self._docs: dict[str, str] = {}

    def index(self, doc_ids: list[str], docs: list[str]) -> None:
        self.first_stage.index(doc_ids, docs)
        self._docs = dict(zip(doc_ids, docs))

    def search(self, query: str, k: int) -> list[Hit]:
        hits = self.first_stage.search(query, max(k, self.candidates))
        head, tail = hits[: self.candidates], hits[self.candidates :]
        scores = list(self._model.rerank(query, [self._docs[d] for d, _ in head], batch_size=64))
        reranked = sorted(zip((d for d, _ in head), scores), key=lambda x: -x[1])
        floor = min(scores, default=0.0)
        return ([(d, float(s)) for d, s in reranked] + [(d, floor - 1 - i) for i, (d, _) in enumerate(tail)])[:k]


class HyDE:
    """Hypothetical Document Embeddings (Gao et al., 2022): an LLM writes a plausible answer
    passage and the dense retriever searches with its embedding, averaged with the query's.
    The LLM is any OpenAI-compatible endpoint, e.g. the switchyard gateway."""

    PROMPT = ("Write a short scientific passage (about 80 words) that answers the question. "
              "Do not say you are unsure.\n\nQuestion: {q}\n\nPassage:")

    def __init__(self, dense: Dense, llm: ChatClient) -> None:
        self.name = f"hyde[{llm.model}] + dense"
        self.dense, self.llm = dense, llm

    def index(self, doc_ids: list[str], docs: list[str]) -> None:
        self.dense.index(doc_ids, docs)

    def search(self, query: str, k: int) -> list[Hit]:
        passage = self.llm.complete(self.PROMPT.format(q=query))
        v = self.dense.embed_query(query) + self.dense.embed_query(passage)
        return self.dense.search_vector(v / np.linalg.norm(v), k)


class MultiQuery:
    """Query rewriting (RAG-Fusion style): an LLM writes alternative phrasings, each one goes
    through the first-stage retriever, and all rankings (original included) are fused with RRF."""

    PROMPT = ("Rewrite the search query below in {n} different ways that a scientist might use to "
              "find evidence about it: use synonyms, expand abbreviations, vary the wording. "
              "One rewrite per line, no numbering, nothing else.\n\nQuery: {q}")

    def __init__(self, first_stage: Retriever, llm: ChatClient, n: int = 3) -> None:
        self.name = f"multiquery[{llm.model}] + {first_stage.name}"
        self.first_stage, self.llm, self.n = first_stage, llm, n

    def index(self, doc_ids: list[str], docs: list[str]) -> None:
        self.first_stage.index(doc_ids, docs)

    def rewrites(self, query: str) -> list[str]:
        lines = self.llm.complete(self.PROMPT.format(n=self.n, q=query)).splitlines()
        # Drop list markers ("1.", "2)", "-") but not numbers that belong to the query ("1,000 genomes").
        cleaned = (re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", ln).strip() for ln in lines)
        return [q for q in cleaned if q][: self.n]

    def search(self, query: str, k: int) -> list[Hit]:
        queries = [query, *self.rewrites(query)]
        return rrf([self.first_stage.search(q, 100) for q in queries], k)


class ChatClient:
    """Minimal OpenAI-compatible chat client (stdlib only); also counts tokens for cost."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60) -> None:
        self.base_url, self.api_key, self.model, self.timeout = base_url.rstrip("/"), api_key, model, timeout
        self.prompt_tokens = self.completion_tokens = 0

    def complete(self, prompt: str, max_tokens: int = 200) -> str:
        import json
        import urllib.request

        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.load(resp)
        usage = out.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        return out["choices"][0]["message"]["content"]
