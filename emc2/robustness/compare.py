"""Recompute strict and first-action outcomes on the identical selected IDs."""

import numpy as np

import analysis as a
from data import DATA
from routing import ACTION, LARGE, POLICIES, QUERY, STEP, correct, digest
from storage import save


def report(root, manifest, samples, old, new):
    out = root / ("MOCK_report" if manifest["mock"] else "report")
    out.mkdir(exist_ok=True)
    (out / "COMPLETE.json").unlink(missing_ok=True)
    questions = {(s["dataset"], s["id"]): s for s in samples["eval"]}
    if set(old) != set(new) or set(new) != set(questions):
        raise ValueError("Unpaired rows")
    summary, paired, within, telemetry, details = [], [], [], [], []
    devices = []
    for ds in DATA:
        keys = sorted(k for k in old if k[0] == ds)
        values = {}
        for mode, groups in [("strict", old), ("first", new)]:
            v = {}
            for p in POLICIES:
                rows = [groups[k][p] for k in keys]
                v[p] = a.vectors(rows)
                for k, r in zip(keys, rows, strict=True):
                    if (
                        r["rank"] != old[k][p]["rank"]
                        or correct(r["prediction"], questions[k]["answer"]) != r["em"]
                    ):
                        raise ValueError("Pairing or score mismatch")
                    if (
                        r["calls"][0]["first_token_id"]
                        != old[k][p]["calls"][0]["first_token_id"]
                        or r["calls"][0]["entropy"] != old[k][p]["calls"][0]["entropy"]
                    ):
                        raise ValueError("First token or initial entropy changed")
                    meta = dict(dataset=ds, id=k[1], policy=p, rank=r["rank"])
                    details.append(dict(**meta, mode=mode, **a.stats(r)))
                    if mode == "first":
                        for moment in ("before", "after"):
                            telemetry.append(dict(**meta, moment=moment, **r[moment]))
                v[p]["first_invalid"] = np.array(
                    [float(r["steps"][0]["action"] == "invalid") for r in rows]
                )
                v[p]["any_invalid"] = (v[p]["invalid"] > 0).astype(float)
            for rank in (0, 1):
                idx = [
                    i for i, k in enumerate(keys) if groups[k][ACTION]["rank"] == rank
                ]
                sub = {p: {m: x[idx] for m, x in v[p].items()} for p in POLICIES}
                for p in POLICIES:
                    devices.append(
                        dict(
                            mode=mode,
                            rank=rank,
                            **a.summarize(ds, p, sub[p], sub[LARGE]),
                        )
                    )
            values[mode] = v
            for p in POLICIES:
                summary.append(dict(mode=mode, **a.summarize(ds, p, v[p], v[LARGE])))
            for x, y in [(ACTION, QUERY), (STEP, LARGE)]:
                within.append(dict(mode=mode, **a.contrast(ds, x, y, v[x], v[y])))
        for p in POLICIES:
            x, y = values["first"][p], values["strict"][p]
            r = a.contrast(ds, "first", "strict", x, y)
            for metric in ("first_invalid", "any_invalid", "unfinished", "invalid"):
                diff, lo, hi = a.bootstrap(x[metric], y[metric])
                r.update(
                    {metric + "_diff": diff, metric + "_lo": lo, metric + "_hi": hi}
                )
            paired.append(dict(policy=p, **r))
    a.holm(paired)
    a.holm(within)
    for name, rows in [
        ("summary", summary),
        ("per_device", devices),
        ("paired_changes", paired),
        ("policy_contrasts", within),
        ("telemetry", telemetry),
        ("episodes", details),
    ]:
        a.write(out / (name + ".csv"), [dict(mock=manifest["mock"], **r) for r in rows])
    save(
        out / "COMPLETE.json",
        dict(
            mock=manifest["mock"],
            run=digest(manifest),
            questions=len(new),
            new_episodes=len(details) // 2,
        ),
    )
    print("Verified paired report", out)
