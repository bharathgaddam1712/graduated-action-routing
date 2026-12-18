"""CPU-only audit and aggregate sensitivity analysis of the two completed runs."""
import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "emc2" / "robustness"))
import experiment as exp
import compare
import analysis
from routing import POLICIES, digest
from storage import read


def read_csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_report(generated, archived):
    for path in generated.iterdir():
        if path.suffix == ".csv":
            a, b = read_csv(path), read_csv(archived / path.name)
            assert len(a) == len(b), path.name
            for x, y in zip(a, b):
                assert x.keys() == y.keys()
                for k in x:
                    if x[k] != y[k]:
                        assert np.isclose(float(x[k]), float(y[k]), rtol=1e-10, atol=1e-12), (path.name, k)
        elif path.suffix == ".json":
            assert read(path) == read(archived / path.name)


def metrics(row, sample):
    support = set(sample["support"])
    retrieved, exposed = set(), set()
    for step in row["steps"]:
        retrieved.update(step["passage_ids"])
        exposed.update(p for p, n in zip(step["passage_ids"], step["visible_chars"]) if n > 0)
    return {
        **analysis.stats(row),
        "support_retrieved": len(support & retrieved) / len(support) if support else float("nan"),
        "support_prefix_exposed": len(support & exposed) / len(support) if support else float("nan"),
        "first_invalid": int(row["steps"][0]["action"] == "invalid"),
    }


def per_correct_interval(rows, metric):
    cost = np.array([r[metric] for r in rows])
    em = np.array([r["em"] for r in rows])
    rng = np.random.default_rng(20261218)
    samples = []
    for _ in range(100):
        idx = rng.integers(0, len(rows), (100, len(rows)))
        count = em[idx].sum(axis=1)
        samples.extend(np.divide(cost[idx].sum(axis=1), count, out=np.full(len(count), np.nan), where=count > 0))
    lo, hi = np.nanquantile(samples, [.025, .975])
    return dict(value=cost.sum()/em.sum(), lo=lo, hi=hi,
                undefined_bootstrap=int(np.isnan(samples).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("v1", type=Path, help="v1 archive containing emc2/results and emc2/mirror")
    parser.add_argument("v2", type=Path, help="v2 archive containing results/first-action-v2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    v1 = [args.v1 / "emc2" / k / "emc2-v1" for k in ("results", "mirror")]
    v2 = args.v2 / "results" / "first-action-v2"
    archive = read(args.v1 / "ARCHIVE_MANIFEST.json")
    for f in archive["files"]:
        assert hashlib.sha256((args.v1 / f["path"]).read_bytes()).hexdigest() == f["sha256"], f["path"]
    original, subset, settings, old = exp.baseline(v1)
    splits = read(v1[0] / "splits.json")
    pilot = exp.run.collect(v1, original, splits, "pilot")
    cal = exp.run.collect(v1, original, splits, "cal")
    verification = exp.run.collect(v1, original, splits, "verify", settings)
    assert exp.run.verify(cal, verification, settings) == read(v1[0] / "frozen.json")["online_call_s"]
    full = exp.run.collect(v1, original, splits, "eval", settings)
    manifest = read(v2 / "manifest.json")
    assert not manifest["mock"] and manifest["parent"] == digest(original)
    assert manifest["code"] == digest({p.name: p.read_text(encoding="utf8") for p in (ROOT / "emc2/robustness").glob("*.py")})
    assert manifest["question_hash"] == digest(subset) and read(v2 / "questions.json") == subset
    assert read(v2 / "cutoffs.json") == settings
    assert manifest["baseline_rows"] == digest([old[k] for k in sorted(old)])
    new = exp.run.collect([v2], manifest, subset, "eval", settings)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        analysis.report(tmp, original, splits, cal, full, settings)
        verify_report(tmp / "report", v1[0] / "report")
        (tmp / "v2").mkdir()
        compare.report(tmp / "v2", manifest, subset, old, new)
        verify_report(tmp / "v2" / "report", v2 / "report")
    for src, prefix, names in [
        (v1[0] / "report", "v1", ["results", "paired", "calibration_early_exit", "position", "ranking", "per_device"]),
        (v2 / "report", "v2", ["summary", "paired_changes", "policy_contrasts", "per_device"]),
    ]:
        for name in names:
            (args.out / f"{prefix}_{name}.csv").write_bytes((src / (name + ".csv")).read_bytes())
    questions = {(q["dataset"], q["id"]): q for q in splits["eval"]}
    support, efficiency, stages = [], [], []
    for mode, groups in [("strict_full", full), ("strict_subset", old), ("first_subset", new)]:
        for ds in ("hotpotqa", "musique"):
            for p in POLICIES:
                rows = [metrics(groups[k][p], questions[k]) for k in sorted(groups) if k[0] == ds]
                meta = dict(mode=mode, dataset=ds, policy=p, n=len(rows))
                support.append(dict(**meta, **{k: float(np.nanmean([r[k] for r in rows])) for k in ("support_retrieved","support_prefix_exposed","first_invalid")}))
                for metric in ("seconds", "joules"):
                    efficiency.append(dict(**meta, metric=metric, **per_correct_interval(rows, metric)))
    for stage, groups in [("v1_pilot",pilot),("v1_cal",cal),("v1_verify",verification),("v1_eval",full),("v2_eval",new)]:
        for rank in (0,1):
            rows = [r for g in groups.values() for r in g.values() if r["rank"] == rank]
            seconds = sum(r["seconds"] for r in rows)
            joules = sum(r["joules"] for r in rows)
            stages.append(dict(stage=stage, rank=rank, episodes=len(rows), gpu_hours=seconds/3600, kwh=joules/3600000, mean_w=joules/seconds, peak_gib=max(r["peak_bytes"] for r in rows)/2**30))
    analysis.write(args.out / "support_exposure.csv", support)
    analysis.write(args.out / "per_correct_intervals.csv", efficiency)
    analysis.write(args.out / "gpu_stage_totals.csv", stages)
    from scipy.stats import bootstrap
    rng = np.random.default_rng(20261218)
    contrasts = []
    for ds in ("hotpotqa","musique"):
        keys = sorted(k for k in new if k[0] == ds)
        for metric in ("em","seconds","joules"):
            delta = np.array([(new[k]["step_1"][metric] - new[k]["always_large"][metric]) - (old[k]["step_1"][metric] - old[k]["always_large"][metric]) for k in keys], dtype=float)
            ci = bootstrap((delta,),np.mean,n_resamples=10000,method="percentile",random_state=rng).confidence_interval
            contrasts.append(dict(dataset=ds,metric=metric,interaction=delta.mean(),lo=ci.low,hi=ci.high))
    analysis.write(args.out / "k1_format_interaction.csv", contrasts)
    telemetry = read_csv(v2 / "report/telemetry.csv")
    for rank in (0,1):
        ts = [t for t in telemetry if int(t["rank"]) == rank]
        print("boundary telemetry",rank,len(ts),max(float(t["temperature_c"]) for t in ts),sum(int(t["throttle_mask"]) != 0 for t in ts))
    print("Verified v1 archive and checkpoints, v2 primary checkpoints, all aggregate reports.")
    print("Total recorded episode windows:",sum(x["episodes"] for x in stages),"GPU hours:",sum(x["gpu_hours"] for x in stages),"kWh:",sum(x["kwh"] for x in stages))


if __name__ == "__main__":
    main()
