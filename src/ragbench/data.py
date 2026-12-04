"""BEIR datasets: corpus, test queries and graded relevance judgments (qrels)."""

from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATA_DIR = Path("data")


@dataclass(frozen=True)
class Dataset:
    name: str
    doc_ids: list[str]
    docs: list[str]  # title + text, aligned with doc_ids
    queries: dict[str, str]  # only queries that have judgments in the test split
    qrels: dict[str, dict[str, int]]  # query id -> doc id -> relevance grade


def download(name: str, data_dir: Path = DATA_DIR) -> Path:
    target = data_dir / name
    if (target / "corpus.jsonl").exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            # Archives contain "<name>/..." entries; refuse anything that escapes data_dir.
            dest = (data_dir / member).resolve()
            if not dest.is_relative_to(data_dir.resolve()):
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(data_dir)
    return target


def load(name: str, data_dir: Path = DATA_DIR, split: str = "test") -> Dataset:
    root = download(name, data_dir)
    doc_ids, docs = [], []
    with open(root / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(str(d["_id"]))
            docs.append(f"{d.get('title', '')}\n{d['text']}".strip())

    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    queries = {}
    with open(root / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if str(q["_id"]) in qrels:
                queries[str(q["_id"])] = q["text"]
    return Dataset(name, doc_ids, docs, queries, qrels)
