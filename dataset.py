"""Fetch only the pinned public parquet shards used by this experiment."""

import hashlib
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
import requests

REVISION = "f2970eb3a55777454c94069077cc8d9b5866312d"
FILES = {
    "train": (
        "train-00000-of-00002",
        "c20f01c3aecbdd942886cacb0ee67e995df33bc712a622fde75927ed3d6ccefe",
    ),
    "validation": (
        "validation-00000-of-00001",
        "2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03",
    ),
    "test": (
        "test-00000-of-00001",
        "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08",
    ),
}
SEED = 42


def fingerprint(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).digest()


def load(split, n, seen):
    stem, digest = FILES[split]
    path = Path("data") / (stem + ".parquet")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = f"https://huggingface.co/datasets/google/civil_comments/resolve/{REVISION}/data/{path.name}"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with path.with_suffix(".tmp").open("wb") as file:
                for chunk in r.iter_content(1024**2):
                    file.write(chunk)
        path.with_suffix(".tmp").replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")
    table = pq.read_table(path, columns=["text", "toxicity"])
    indices = list(range(len(table)))
    random.Random(SEED).shuffle(indices)
    rows = []
    for i in indices:
        text = table[0][i].as_py().strip()
        if not 3 <= len(text) <= 500 or not re.search("[a-zA-Z]", text):
            continue
        key = fingerprint(text)
        if key in seen:
            continue
        seen.add(key)
        rows.append((text, int(table[1][i].as_py() >= 0.5)))
        if len(rows) == n:
            return rows
    raise ValueError("Insufficient unique messages")


def splits():
    seen = set()
    test = load("test", 48000, seen)
    val = load("validation", 42000, seen)
    train = load("train", 180000, seen)
    return dict(
        train=train,
        cal=val[:12000],
        tune=val[12000:27000],
        gate=val[27000:],
        test=test[:20000],
        replay=test[20000:44000],
        stress=test[44000:],
    )
