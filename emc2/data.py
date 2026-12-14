"""Download only validation inputs and the two pinned model snapshots."""

import hashlib
import json
import random
from pathlib import Path

from routing import digest

MODELS = {
    "large": (
        "meta-llama/Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
    ),
    "small": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
DATA = {
    "hotpotqa": (
        "hotpotqa/hotpot_qa",
        "1908d6afbbead072334abe2965f91bd2709910ab",
        "distractor/validation-00000-of-00001.parquet",
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
        300,
    ),
    "musique": (
        "dgslibisey/MuSiQue",
        "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321",
        "musique_ans_v1.0_dev.jsonl",
        "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
        200,
    ),
}
SIZES = {"pilot": 20, "cal": 150, "eval": 1000}
SEED = 20261214


def download():
    from huggingface_hub import (
        get_hf_file_metadata,
        hf_hub_download,
        hf_hub_url,
        snapshot_download,
    )

    # Probe the actual gated artifact before any weight download.
    for repo, rev in MODELS.values():
        try:
            get_hf_file_metadata(
                hf_hub_url(repo, "config.json", revision=rev), token=True
            )
        except Exception as exc:
            raise RuntimeError(
                f"Cannot read {repo}. Check connection, HF token and approval at https://huggingface.co/{repo}"
            ) from exc
    paths = {
        ds: hf_hub_download(repo, name, revision=rev, repo_type="dataset")
        for ds, (repo, rev, name, _, _) in DATA.items()
    }
    splits = build(paths)
    snapshots = {
        k: snapshot_download(
            repo,
            revision=rev,
            token=True,
            max_workers=3,
            allow_patterns=["*.json", "*.safetensors", "*.txt"],
            ignore_patterns=["original/*"],
        )
        for k, (repo, rev) in MODELS.items()
    }
    for path in snapshots.values():
        root = Path(path)
        index = root / "model.safetensors.index.json"
        files = (
            set(json.loads(index.read_text())["weight_map"].values())
            if index.exists()
            else {"model.safetensors"}
        )
        for name in [*files, "tokenizer.json", "config.json"]:
            if (root / name).stat().st_size == 0:
                raise ValueError(f"Empty {name}")
    return splits, snapshots


def read(ds, path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != DATA[ds][3]:
        raise ValueError(f"{ds} source checksum mismatch")
    if ds == "hotpotqa":
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    else:
        with open(path, encoding="utf8") as f:
            rows = [json.loads(s) for s in f if s.strip()]
    items = []
    for r in rows:
        if ds == "hotpotqa":
            ctx = r["context"]
            passages = [
                t + ": " + " ".join(sent)
                for t, sent in zip(ctx["title"], ctx["sentences"], strict=True)
            ]
            support = [
                i
                for i, t in enumerate(ctx["title"])
                if t in r["supporting_facts"]["title"]
            ]
        else:
            if r["answerable"] is not True:
                raise ValueError("Unanswerable example in answerable split")
            passages = [
                p["title"] + ": " + p["paragraph_text"] for p in r["paragraphs"]
            ]
            support = [i for i, p in enumerate(r["paragraphs"]) if p["is_supporting"]]
        if (
            not r["id"]
            or not r["question"].strip()
            or not r["answer"].strip()
            or len(passages) < 2
        ):
            raise ValueError(f"Bad {ds} row")
        items.append(
            {
                "dataset": ds,
                "id": str(r["id"]),
                "question": r["question"],
                "answer": r["answer"],
                "aliases": r.get("answer_aliases", []),
                "passages": passages,
                "support": support,
            }
        )
    return items


def qkey(r):
    return " ".join(r["question"].casefold().split())


def build(paths):
    dev = {ds: read(ds, paths[ds]) for ds in DATA}
    old = [r for ds, rows in dev.items() for r in rows[: DATA[ds][-1]]]
    ids = {(r["dataset"], r["id"]) for r in old}
    texts = {qkey(r) for r in old}
    result = {s: [] for s in SIZES}
    for ds, rows in dev.items():
        rows = rows[DATA[ds][-1] :]
        random.Random(SEED).shuffle(rows)
        for phase, n in SIZES.items():
            while n:
                r = rows.pop()
                key = ds, r["id"]
                if key in ids or qkey(r) in texts:
                    continue
                result[phase].append(r)
                ids.add(key)
                texts.add(qkey(r))
                n -= 1
    return result


def mock_splits():
    return {
        phase: [
            {
                "dataset": ds,
                "id": f"{phase}-{i}",
                "question": f"{ds} {phase} {i}",
                "answer": "yes",
                "aliases": [],
                "passages": ["some evidence", "irrelevant"],
                "support": [0],
            }
            for ds in DATA
            for i in range(n)
        ]
        for phase, n in zip(SIZES, (2, 4, 6))
    }


def validate(splits, mock):
    seen, ids = set(), set()
    for phase, n in ({"pilot": 2, "cal": 4, "eval": 6} if mock else SIZES).items():
        rows = splits[phase]
        if len(rows) != len(DATA) * n or any(
            sum(r["dataset"] == ds for r in rows) != n for ds in DATA
        ):
            raise ValueError("Incomplete split")
        for r in rows:
            k = r["dataset"], r["id"]
            if k in ids or qkey(r) in seen:
                raise ValueError("Overlapping questions")
            ids.add(k)
            seen.add(qkey(r))


def code_hash():
    root = Path(__file__).parent
    return digest(
        {
            p.name: p.read_text(encoding="utf8")
            for p in [*root.glob("*.py"), root / "requirements.txt", root / "run.sh"]
        }
    )
