"""Secondary scoring sensitivity over saved predictions. Canonical EM is unchanged."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "emc2"))
from routing import digest, normalize, POLICIES
from analysis import bootstrap


def token_f1(prediction, answer):
    a, b = normalize(prediction).split(), normalize(answer).split()
    if not a or not b:
        return 0.0
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b))


def read_rows(root):
    out = {}
    for f in root.glob("eval-*.sqlite"):
        with sqlite3.connect(f.resolve().as_uri() + "?mode=ro", uri=True) as db:
            for body, checksum in db.execute("select body,checksum from episodes"):
                row = json.loads(body)
                assert digest(row) == checksum
                key = row["dataset"], row["id"], row["policy"]
                assert key not in out
                out[key] = row
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.v1 / "emc2/results/emc2-v1"
    questions = {(q["dataset"], q["id"]):q for q in json.loads((root/"splits.json").read_text(encoding="utf8"))["eval"]}
    old = read_rows(root)
    new = read_rows(args.v2/"results/first-action-v2")
    assert len(old)==8000 and len(new)==2400 and new.keys() <= old.keys()
    groups = {"strict_full": old, "strict_subset": {k:old[k] for k in new}, "first_subset":new}
    vectors, summary = {}, []
    for mode, rows in groups.items():
        for ds in ("hotpotqa","musique"):
            for policy in POLICIES:
                keys = sorted(k for k in rows if k[0]==ds and k[2]==policy)
                canonical, aliases = [], []
                for k in keys:
                    q = questions[k[:2]]
                    pred = rows[k]["prediction"]
                    canonical.append(token_f1(pred, q["answer"]))
                    aliases.append(max(token_f1(pred,a) for a in [q["answer"],*q["aliases"]]))
                for metric, values in [("canonical_token_f1",canonical),("max_alias_token_f1",aliases)]:
                    array = np.array(values)
                    vectors[mode,ds,policy,metric] = array
                    summary.append(dict(mode=mode,dataset=ds,policy=policy,n=len(keys),metric=metric,mean=array.mean()))
    pairs=[]
    for ds in ("hotpotqa","musique"):
        for policy in POLICIES:
            for metric in ("canonical_token_f1","max_alias_token_f1"):
                x=vectors["first_subset",ds,policy,metric]
                y=vectors["strict_subset",ds,policy,metric]
                diff,lo,hi=bootstrap(x,y)
                pairs.append(dict(dataset=ds,policy=policy,n=len(x),metric=metric,diff=diff,lo=lo,hi=hi))
    args.out.mkdir(parents=True,exist_ok=True)
    for name, rows in [("scoring_sensitivity.csv",summary),("scoring_sensitivity_changes.csv",pairs)]:
        with (args.out/name).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
