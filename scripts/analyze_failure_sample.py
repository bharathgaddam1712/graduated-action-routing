"""Compute objective trace diagnostics for the frozen 50-question failure audit."""
import argparse
import collections
import csv
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "emc2/robustness"))
sys.path.insert(0, str(ROOT / "emc2"))
from first_action import first
from routing import digest


def extract(archive):
    root = archive / "emc2/results/emc2-v1"
    with (root / "report/audit_sample.csv").open(encoding="utf8", newline="") as f:
        sample = list(csv.DictReader(f))
    assert len(sample) == 50
    splits = json.loads((root / "splits.json").read_text(encoding="utf8"))
    questions = {(q["dataset"], q["id"]): q for q in splits["eval"]}
    databases = [sqlite3.connect(f.resolve().as_uri() + "?mode=ro", uri=True)
                 for f in root.glob("eval-*.sqlite")]
    records = []
    try:
        for i, entry in enumerate(sample, 1):
            key = entry["dataset"], entry["id"]
            q = questions[key]
            paired = []
            for db in databases:
                for payload, checksum in db.execute(
                    "select body,checksum from episodes where ds=? and q=? and p in ('entropy_2.0','query')", key
                ):
                    row = json.loads(payload)
                    assert digest(row) == checksum
                    paired.append(row)
            assert len(paired) == 2
            assert sum(row["em"] for row in paired) == (entry["stratum"] == "discordant")
            for row in sorted(paired, key=lambda x:x["policy"]):
                if row["em"]:
                    continue
                steps = row["steps"]
                calls = [call for call in row["calls"] if not call["discarded"]]
                assert len(steps) == len(calls)
                invalid = [j for j, step in enumerate(steps) if step["action"] == "invalid"]
                searches = [step["arg"].casefold().strip() for step in steps if step["action"] == "search"]
                support = set(q["support"])
                retrieved = {p for step in steps for p in step["passage_ids"]}
                exposed = {p for step in steps for p, n in zip(step["passage_ids"], step["visible_chars"]) if n > 0}
                records.append(dict(
                    episode=f"Q{i:02}-" + ("A" if row["policy"] == "entropy_2.0" else "B"),
                    dataset=key[0], stratum=entry["stratum"], policy=row["policy"],
                    steps=len(steps), first_invalid=int(0 in invalid), invalid_actions=len(invalid),
                    rejected_complete_action=sum(first(calls[j]["text"]) is not None for j in invalid),
                    repeated_searches=len(searches)-len(set(searches)),
                    capped_outputs=sum(call["output"] == 256 for call in calls),
                    unfinished=int(not row["prediction"]), alias_correct=int(row["alias_em"]),
                    support_passages=len(support), support_retrieved=len(support & retrieved),
                    support_prefix_exposed=len(support & exposed)))
    finally:
        for db in databases:
            db.close()
    assert len(records) == 70
    return records


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records = extract(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for dataset in ("hotpotqa", "musique", "combined"):
        for policy in ("entropy_2.0", "query", "combined"):
            rows = [r for r in records if dataset in (r["dataset"], "combined") and policy in (r["policy"], "combined")]
            assert rows
            summary.append(dict(
                dataset=dataset, policy=policy, failures=len(rows),
                any_invalid=sum(r["invalid_actions"] > 0 for r in rows),
                first_invalid=sum(r["first_invalid"] for r in rows),
                any_rejected_complete=sum(r["rejected_complete_action"] > 0 for r in rows),
                any_repeat=sum(r["repeated_searches"] > 0 for r in rows),
                unfinished=sum(r["unfinished"] for r in rows),
                alias_correct=sum(r["alias_correct"] for r in rows),
                any_support_unseen=sum(r["support_prefix_exposed"] < r["support_passages"] for r in rows)))
    write(args.out / "failure_trace_diagnostics.csv", records)
    write(args.out / "failure_trace_summary.csv", summary)
    print(collections.Counter(r["dataset"] for r in records))
    print(summary[-1])


if __name__ == "__main__":
    main()
