"""Paired sensitivity study on 600 previously evaluated questions."""

import argparse
import importlib.metadata as md
import multiprocessing
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from first_action import FirstGPU

import backend
import data
import run
from routing import POLICIES, digest, episode
from storage import Journal, freeze, lock, read

BASE_ID = "884d7277869cc6b3809d9459f7fb16a87d21ca1d069559e489da6836a09a2808"


def subset(splits, n=150):
    out = []
    for ds in data.DATA:
        rows = [s for s in splits["eval"] if s["dataset"] == ds]
        parts = []
        for rank in (0, 1):
            keys = sorted(
                rows[rank::2], key=lambda s: digest(["format-v2", ds, s["id"]])
            )
            if len(keys) < n:
                raise ValueError("Incomplete baseline")
            parts.append(keys[:n])
        for a, b in zip(*parts, strict=True):
            out.extend([a, b])
    return {"eval": out}


def baseline(roots):
    root = roots[0]
    original = read(root / "manifest.json")
    splits = read(root / "splits.json")
    if (
        digest(original) != BASE_ID
        or original["mock"]
        or original["code"] != data.code_hash()
        or digest(splits) != original["data"]
    ):
        raise ValueError(
            "Expected the original verified emc2-v1 run and matching source"
        )
    data.validate(splits, False)
    settings = run.settings_for(run.collect(roots, original, splits, "cal"))
    frozen = read(root / "frozen.json")
    if settings != frozen["settings"] or frozen["run"] != BASE_ID:
        raise ValueError("Frozen query settings mismatch")
    samples = subset(splits)
    all_rows = run.collect(roots, original, splits, "eval", settings)
    old = {
        (s["dataset"], s["id"]): all_rows[s["dataset"], s["id"]]
        for s in samples["eval"]
    }
    return original, samples, settings, old


def prepare(base, roots, gpu):
    original, samples, settings, old = baseline(base)
    if gpu:
        if any(shutil.disk_usage(p).free < 10 * 2**30 for p in roots):
            raise RuntimeError("Need 10 GiB free on scratch")
        if backend.hardware([0, 1]) != original["devices"]:
            raise RuntimeError("Restore v1 GPU order, power limits and driver")
        if platform.python_version() != original["python"] or any(
            md.version(k) != v for k, v in original["versions"].items()
        ):
            raise RuntimeError("Use the original emc2 environment")
        if run.file_sizes(original["paths"]) != original["files"]:
            raise RuntimeError("Restore cached model snapshots")
    manifest = dict(
        parent=BASE_ID,
        code=digest({p.name: p.read_text(encoding="utf8") for p in HERE.glob("*.py")}),
        paths=original["paths"],
        devices=original["devices"],
        question_hash=digest(samples),
        mock=False,
        baseline_rows=digest([old[k] for k in sorted(old)]),
        policy_order=POLICIES,
    )
    for name, obj in [
        ("manifest.json", manifest),
        ("questions.json", samples),
        ("cutoffs.json", settings),
    ]:
        freeze(roots, name, obj)
    print("Verified 600 questions and 2400 matching baseline rows.", flush=True)
    return manifest, samples, settings, old


def worker(roots, manifest, settings, rank, work):
    handles = run.lock_worker(roots, rank)
    db = Journal(roots, "eval", rank, run.fingerprint(manifest, "eval", rank, settings))
    try:
        pending = [(s, p) for s, p in work if (s["dataset"], s["id"], p) not in db.rows]
        if not pending:
            return
        model = (
            backend.Mock()
            if manifest["mock"]
            else FirstGPU(manifest["devices"][rank], manifest["paths"])
        )
        start = time.monotonic()
        for i, (s, p) in enumerate(pending, 1):
            if (roots[0] / "STOP").exists():
                raise RuntimeError("Stop requested")
            model.check()
            before = {} if manifest["mock"] else model.telemetry()
            row = episode(s, p, model, settings[s["dataset"]]["cutoff"])
            after = {} if manifest["mock"] else model.telemetry()
            model.check()
            row.update(rank=rank, stage="eval", before=before, after=after)
            db.put(row)
            if i % 20 == 0 or i == len(pending):
                print(
                    f"GPU {rank} {len(db.rows)}/1200 committed, {(time.monotonic() - start) / i:.2f} s/episode",
                    flush=True,
                )
    finally:
        db.close()
        for h in handles:
            h.close()


def launch(roots, manifest, samples, settings, pilot):
    with ExitStack() as stack:
        futures = []
        for rank in range(2):
            pool = stack.enter_context(
                ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
            )
            work = run.plan(samples, "eval", rank)
            futures.append(
                pool.submit(
                    worker,
                    roots,
                    manifest,
                    settings,
                    rank,
                    work[:40] if pilot else work,
                )
            )
        try:
            for f in as_completed(futures):
                f.result()
        except BaseException:
            (roots[0] / "STOP").touch()
            raise


def pilot_check(roots, manifest, samples, settings, old):
    times = []
    for rank in range(2):
        db = Journal(
            roots,
            "eval",
            rank,
            run.fingerprint(manifest, "eval", rank, settings),
            readonly=True,
        )
        try:
            rows = [
                db.rows[s["dataset"], s["id"], p]
                for s, p in run.plan(samples, "eval", rank)[:40]
            ]
            for row in rows:
                prev = old[row["dataset"], row["id"]][row["policy"]]
                if row["rank"] != prev["rank"] or any(
                    row["calls"][0][k] != prev["calls"][0][k]
                    for k in ("first_token_id", "entropy")
                ):
                    raise ValueError("Pilot and baseline initial call differ")
            for p in POLICIES:
                group = [r for r in rows if r["policy"] == p]
                if all(
                    all(s["action"] == "invalid" for s in r["steps"]) for r in group
                ):
                    raise ValueError("Pilot has no valid actions")
                if not manifest["mock"] and not any(
                    c["action_stop"]
                    for r in group
                    for c in r["calls"]
                    if not c["discarded"]
                ):
                    raise ValueError("No stopping event")
            times.append(sum(r["seconds"] for r in rows) / len(rows))
            print(
                "Pilot GPU",
                rank,
                "mean seconds",
                times[-1],
                "telemetry",
                rows[-1]["after"],
            )
        finally:
            db.close()
    result = dict(
        run=digest(manifest),
        mean_seconds=times,
        estimated_remaining_hours=max(times) * 1160 / 3600,
    )
    freeze(roots, "pilot.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["check", "pilot", "full", "report", "status", "resume"]
    )
    args = parser.parse_args()
    home = Path(os.environ["EMC2_HOME"]).resolve()
    base = [home / k / "emc2-v1" for k in ("results", "mirror")]
    roots = [home / k / "first-action-v2" for k in ("results", "mirror")]
    if args.stage == "status":
        import sqlite3

        for f in roots[0].glob("*.sqlite"):
            with sqlite3.connect(f.as_uri() + "?mode=ro", uri=True) as db:
                print(
                    f.name,
                    db.execute("select count(*) from episodes").fetchone()[0],
                    "/1200",
                )
        return
    for p in roots:
        if p.resolve() in [b.resolve() for b in base]:
            raise ValueError("Output overlaps v1")
        p.mkdir(parents=True, exist_ok=True)
    handles = lock(roots)
    try:
        manifest, samples, settings, old = prepare(base, roots, args.stage != "report")
        if args.stage == "check":
            return
        if args.stage == "resume":
            (roots[0] / "STOP").unlink(missing_ok=True)
        if args.stage == "pilot" or (
            args.stage == "resume" and not (roots[0] / "pilot.json").exists()
        ):
            launch(roots, manifest, samples, settings, True)
            pilot_check(roots, manifest, samples, settings, old)
            return
        if not (roots[0] / "pilot.json").exists():
            raise RuntimeError("Run pilot first")
        if read(roots[0] / "pilot.json")["run"] != digest(manifest):
            raise RuntimeError("Pilot identity mismatch")
        if args.stage != "report":
            launch(roots, manifest, samples, settings, False)
        new = run.collect(roots, manifest, samples, "eval", settings)
        from compare import report

        report(roots[0], manifest, samples, old, new)
    finally:
        for h in handles:
            h.close()


if __name__ == "__main__":
    main()
