"""Validate two-reader AI annotations and aggregate the adjudicated failure labels."""
import argparse
import collections
import csv
from pathlib import Path

LABELS = ("FORMAT", "RETRIEVAL", "REASONING", "PREMATURE", "BUDGET", "SCORING", "UNCLEAR")


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({r["episode"] for r in rows}) == len(rows), path
    return {r["episode"]: r for r in rows}


def normalized(row):
    label = row["label"].strip().upper()
    assert label in LABELS, row
    step = int(row["step"])
    assert 0 <= step <= 8 and row["evidence"].strip(), row
    return label, step


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("review_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.review_dir
    traces = load(directory / "failure_trace_diagnostics.csv")
    left, right = {}, {}
    for ds in ("hotpot", "musique"):
        left.update(load(directory / f"review_{ds}_1.csv"))
        right.update(load(directory / f"review_{ds}_2.csv"))
    assert set(left) == set(right) == set(traces), "Incomplete reviewer coverage"
    conflicts = {k for k in left if normalized(left[k])[0] != normalized(right[k])[0]}
    adjudication = load(directory / "adjudication.csv") if conflicts else {}
    assert set(adjudication) == conflicts, "Adjudication must cover exactly the disagreements"
    rows = []
    for key in sorted(traces):
        a, sa = normalized(left[key])
        b, sb = normalized(right[key])
        label, step = normalized(adjudication[key]) if key in conflicts else (a, sa)
        trace = traces[key]
        assert max(sa,sb,step) <= int(trace["steps"])
        rows.append(dict(episode=key,dataset=trace["dataset"],stratum=trace["stratum"],
                         policy=trace["policy"],review1=a,review2=b,adjudicated=label,
                         review1_step=sa,review2_step=sb,adjudicated_step=step,
                         adjudication_required=int(key in conflicts)))
    summary, agreement, matrix = [], [], []
    for ds in ("hotpotqa", "musique", "combined"):
        group = [r for r in rows if ds in ("combined",r["dataset"])]
        num = len(group)
        n_agree = sum(r["review1"] == r["review2"] for r in group)
        c1 = collections.Counter(r["review1"] for r in group)
        c2 = collections.Counter(r["review2"] for r in group)
        expected = sum(c1[c]*c2[c] for c in LABELS) / num**2
        kappa = (n_agree/num-expected)/(1-expected) if expected<1 else float("nan")
        agreement.append(dict(dataset=ds,n=num,agreed=n_agree,agreement=n_agree/num,cohen_kappa=kappa))
        for policy in ("entropy_2.0","query","combined"):
            selected = [r for r in group if policy in ("combined",r["policy"])]
            counts = collections.Counter(r["adjudicated"] for r in selected)
            for label in LABELS:
                summary.append(dict(dataset=ds,policy=policy,failures=len(selected),label=label,count=counts[label]))
        for label1 in LABELS:
            for label2 in LABELS:
                matrix.append(dict(dataset=ds,review1=label1,review2=label2,count=sum(r["review1"]==label1 and r["review2"]==label2 for r in group)))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out/"failure_labels.csv",rows)
    write(args.out/"failure_label_summary.csv",summary)
    write(args.out/"failure_agreement.csv",agreement)
    write(args.out/"failure_agreement_matrix.csv",matrix)
    print(agreement)
    print([r for r in summary if r["dataset"]==r["policy"]=="combined"])


if __name__ == "__main__":
    main()
