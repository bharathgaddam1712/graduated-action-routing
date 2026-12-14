"""CPU only. Pair by dataset and source question, preserving row alignment."""

import csv
import random
from collections import Counter
from math import sqrt

import numpy as np
from scipy.stats import binomtest

from data import DATA, SEED
from routing import (
    ACTION,
    LARGE,
    OUTPUT,
    POLICIES,
    QUERY,
    REFERENCE,
    STEP,
    correct,
    digest,
)
from storage import save


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    a = p + z * z / (2 * n)
    b = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(a - b) / (1 + z * z / n), (a + b) / (1 + z * z / n)]


def holm(rows):
    high = 0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        high = max(high, min(1.0, row["p"] * (len(rows) - i)))
        row["holm"] = high


def stats(r):
    calls = r["calls"]
    steps = r["steps"]
    n = len(steps)
    rejected = [c for c in calls if c["discarded"]]
    if [c["tier"] for c in calls if not c["discarded"]] != [s["tier"] for s in steps]:
        raise ValueError("Step and call mismatch")
    if r["policy"] in (STEP, LARGE) and rejected:
        raise ValueError("Direct policy spent on discarded drafts")
    if r["policy"] != REFERENCE and any(c["output"] != 1 for c in rejected):
        raise ValueError("Unexpected full draft")
    if abs(sum(c["wall_s"] for c in calls) - r["call_s"]) > 1e-8:
        raise ValueError("Call duration mismatch")
    return {
        "em": int(r["em"]),
        "alias_em": int(r["alias_em"]),
        "seconds": r["seconds"],
        "call_s": r["call_s"],
        "joules": r["joules"],
        "steps": n,
        "calls": len(calls),
        "large_steps": sum(s["tier"] == "large" for s in steps),
        "large_share": sum(s["tier"] == "large" for s in steps) / n,
        "invalid": sum(s["action"] == "invalid" for s in steps),
        "unfinished": int(not r["prediction"]),
        "discard_s": sum(c["wall_s"] for c in rejected),
        "discard_tokens": sum(c["output"] for c in rejected),
        "discard_calls": len(rejected),
        "cuda_s": sum(c["cuda_s"] for c in calls),
        "dropped_turn_calls": sum(c["dropped"] > 0 for c in calls),
        "limit_calls": sum(c["output"] == OUTPUT for c in calls),
        "peak_GiB": r["peak_bytes"] / 2**30,
        "input_tokens": sum(c["input"] for c in calls),
        "output_tokens": sum(c["output"] for c in calls),
        "param_B_tokens": sum(
            (8 if c["tier"] == "large" else 1.5) * (c["input"] + c["output"])
            for c in calls
        ),
    }


def vectors(rows):
    vals = [stats(r) for r in rows]
    return {k: np.array([v[k] for v in vals], dtype=float) for k in vals[0]}


def bootstrap(x, y, ratio=False):
    rng = np.random.default_rng(SEED)
    samples = []

    def reduce(a, b):
        return a / b if ratio else a - b

    for _ in range(100):
        ii = rng.integers(0, len(x), size=(100, len(x)))
        samples.extend(reduce(x[ii].mean(1), y[ii].mean(1)))
    return [reduce(x.mean(), y.mean()), *np.quantile(samples, [0.025, 0.975])]


def contrast(ds, a, b, x, y):
    win = int(sum(x["em"] > y["em"]))
    loss = int(sum(x["em"] < y["em"]))
    row = {
        "dataset": ds,
        "A": a,
        "B": b,
        "n": len(x["em"]),
        "wins_A": win,
        "wins_B": loss,
        "p": binomtest(win, win + loss).pvalue if win + loss else 1.0,
    }
    for k in (
        "em",
        "seconds",
        "call_s",
        "joules",
        "large_share",
        "discard_s",
        "discard_tokens",
    ):
        if np.isfinite(x[k]).all() and np.isfinite(y[k]).all():
            for suffix, v in zip(("", "_lo", "_hi"), bootstrap(x[k], y[k])):
                row[k + "_A_minus_B" + suffix] = v
    # B / A means query / action in the primary comparison.
    ratio, lo, hi = bootstrap(y["call_s"], x["call_s"], True)
    row.update(
        B_over_A_call_s=ratio,
        ratio_lo=lo,
        ratio_hi=hi,
        parity=lo >= 0.95 and hi <= 1.05,
    )
    return row


def summarize(ds, p, v, ref):
    r = {"dataset": ds, "policy": p, "n": len(v["em"])}
    r.update(
        {k: float(a.mean()) if np.isfinite(a).all() else None for k, a in v.items()}
    )
    r["em_lo"], r["em_hi"] = wilson(v["em"].sum(), r["n"])
    r["median_s"], r["p95_s"] = np.quantile(v["seconds"], [0.5, 0.95])
    r["max_GiB"] = v["peak_GiB"].max()
    r["discard_fraction"] = v["discard_s"].sum() / v["call_s"].sum()
    for metric in ("seconds", "joules"):
        r[metric + "_per_correct"] = (
            r[metric] / r["em"] if r["em"] and r[metric] is not None else None
        )
    for k in ("seconds", "call_s", "joules", "param_B_tokens"):
        r["saving_" + k] = (
            1 - r[k] / ref[k].mean() if r[k] is not None and ref[k].mean() > 0 else None
        )
    return r


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def report(root, manifest, splits, cal, evaluation, settings):
    mock = manifest["mock"]
    out = root / ("MOCK_report" if mock else "report")
    out.mkdir(exist_ok=True)
    (out / "COMPLETE.json").unlink(missing_ok=True)
    summary, paired, ablation, detail, positions, audit, rankings = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    per_device = []
    questions = {(r["dataset"], r["id"]): r for r in splits["eval"]}
    if questions.keys() != evaluation.keys():
        raise ValueError("Incomplete evaluation")
    for ds in DATA:
        ids = sorted(k for k in evaluation if k[0] == ds)
        grouped = [evaluation[k] for k in ids]
        values = {p: vectors([g[p] for g in grouped]) for p in POLICIES}
        table = [summarize(ds, p, values[p], values[LARGE]) for p in POLICIES]
        summary.extend(table)
        for rank in (0, 1):
            shard = [g for g in grouped if g[ACTION]["rank"] == rank]
            sub = {p: vectors([g[p] for g in shard]) for p in POLICIES}
            per_device.extend(
                dict(shard=rank, **summarize(ds, p, sub[p], sub[LARGE]))
                for p in POLICIES
            )
        for a, b in [(ACTION, QUERY), (STEP, LARGE)]:
            paired.append(contrast(ds, a, b, values[a], values[b]))
        for i, a in enumerate(table):
            for b in table[i + 1 :]:
                rankings.append(
                    {
                        "dataset": ds,
                        "A": a["policy"],
                        "B": b["policy"],
                        "share_difference": a["large_share"] - b["large_share"],
                        "latency_difference": a["seconds"] - b["seconds"],
                        "reversed_order": (a["large_share"] - b["large_share"])
                        * (a["seconds"] - b["seconds"])
                        < 0,
                    }
                )
        calibration = [cal[k] for k in sorted(cal) if k[0] == ds]
        x, y = [vectors([g[p] for g in calibration]) for p in (ACTION, REFERENCE)]
        ablation.append(
            dict(
                **contrast(ds, ACTION, REFERENCE, x, y),
                early_s=x["seconds"].mean(),
                full_s=y["seconds"].mean(),
                escalations=int(x["discard_calls"].sum()),
                early_discard_tokens=x["discard_tokens"].mean(),
                full_discard_tokens=y["discard_tokens"].mean(),
            )
        )
        for i in range(8):
            calls = [
                next(c for c in g[ACTION]["calls"] if c["step"] == i)
                for g in grouped
                if len(g[ACTION]["steps"]) > i
            ]
            if calls:
                positions.append(
                    {
                        "dataset": ds,
                        "step": i + 1,
                        "active": len(calls),
                        "modal_opening_token_fraction": max(
                            Counter(c["first_token_id"] for c in calls).values()
                        )
                        / len(calls),
                        "mean_entropy": np.mean([c["entropy"] for c in calls]),
                        "fraction_escalated": np.mean([c["discarded"] for c in calls]),
                    }
                )
        strata = {"discordant": [], "both_wrong": []}
        for k, g in zip(ids, grouped):
            for p, r in g.items():
                if correct(r["prediction"], questions[k]["answer"]) != r["em"]:
                    raise ValueError("Scoring mismatch")
                detail.append(
                    dict(dataset=ds, id=k[1], policy=p, shard=r["rank"], **stats(r))
                )
            if g[ACTION]["em"] != g[QUERY]["em"]:
                strata["discordant"].append(k)
            elif not g[ACTION]["em"]:
                strata["both_wrong"].append(k)
        for name, n in [("discordant", 15), ("both_wrong", 10)]:
            keys = strata[name]
            for k in random.Random(SEED).sample(keys, min(len(keys), n)):
                audit.append(
                    {
                        "dataset": ds,
                        "id": k[1],
                        "stratum": name,
                        "pool": len(keys),
                        "reader1": "",
                        "reader2": "",
                        "adjudicated": "",
                    }
                )
    holm(paired)
    for name, rows in [
        ("results", summary),
        ("paired", paired),
        ("per_device", per_device),
        ("calibration_early_exit", ablation),
        ("episodes", detail),
        ("position", positions),
        ("audit_sample", audit),
        ("ranking", rankings),
    ]:
        write(out / f"{name}.csv", [dict(mock=mock, **r) for r in rows])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    tex = [
        r"\begin{tabular}{llrrrr}",
        r"Data & Policy & EM (\%) & Mean s & p95 s & J \\ \hline",
    ]
    for ax, ds in zip(axes, DATA):
        for r in [v for v in summary if v["dataset"] == ds]:
            em = r["em"]
            ax.errorbar(
                r["seconds"],
                100 * em,
                yerr=[[100 * max(0, em - r["em_lo"])], [100 * max(0, r["em_hi"] - em)]],
                fmt="o",
                capsize=3,
                label=r["policy"],
            )
            label = r["policy"].replace("_", r"\_")
            energy = "--" if r["joules"] is None else f"{r['joules']:.1f}"
            tex.append(
                f"{ds} & {label} & {100 * em:.1f} & {r['seconds']:.2f} & {r['p95_s']:.2f} & {energy} "
                + r"\\"
            )
        ax.set(title=ds, xlabel="Mean episode latency (s)", ylabel="Exact match (%)")
        ax.legend(fontsize=8)
    if mock:
        fig.suptitle("MOCK ONLY")
        tex.insert(0, "MOCK ONLY")
    fig.savefig(out / "accuracy_latency.pdf")
    plt.close(fig)
    (out / "results.tex").write_text(
        "\n".join([*tex, r"\end{tabular}"]) + "\n", encoding="utf8"
    )
    save(
        out / "COMPLETE.json",
        {
            "mock": mock,
            "run": digest(manifest),
            "episodes": len(detail),
            "settings": settings,
        },
    )
    print("Verified report", out, flush=True)
