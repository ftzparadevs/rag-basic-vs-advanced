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


SCIFACT_RELEASE = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
VERDICTS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")


@dataclass(frozen=True)
class Verdict:
    label: str  # one of VERDICTS, written by the SciFact annotators
    evidence: frozenset[str]  # doc ids holding rationale sentences (empty for NOT_ENOUGH_INFO)
    cited: frozenset[str]  # doc ids the claim was written from (the "oracle" context)


def load_verdicts(data_dir: Path = DATA_DIR) -> dict[str, Verdict]:
    """Gold verdicts for the 300 claims that BEIR uses as SciFact test queries (the original
    dev split, Wadden et al. 2020). This is what makes end-to-end answers checkable."""
    import tarfile

    path = data_dir / "scifact-release" / "claims_dev.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SCIFACT_RELEASE, timeout=120) as resp:
            payload = resp.read()
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tf:
            member = tf.getmember("data/claims_dev.jsonl")
            path.write_bytes(tf.extractfile(member).read())  # one regular file, no paths from the archive

    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            labels = {e["label"] for ev in c["evidence"].values() for e in ev}
            if len(labels) > 1:
                raise ValueError(f"claim {c['id']} has mixed labels {labels}")
            out[str(c["id"])] = Verdict(labels.pop() if labels else "NOT_ENOUGH_INFO",
                                        frozenset(c["evidence"]), frozenset(map(str, c["cited_doc_ids"])))
    return out
