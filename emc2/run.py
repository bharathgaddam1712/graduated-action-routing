"""Two persistent processes, one per GPU. No training or validation-set tuning."""

import argparse
import importlib.metadata as md
import multiprocessing
import os
import platform
import shutil
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import backend
import data
from routing import (
    ACTION,
    CAL,
    LARGE_BRANCH,
    POLICIES,
    QUERY,
    SMALL_BRANCH,
    T,
    calibrate,
    decision_trace,
    digest,
    episode,
)
from storage import Journal, freeze, lock, recover


def jobs(split, rank, policies):
    # Pair policies on the same physical device, alternate data sets, rotate order.
    parts = [[s for s in split if s["dataset"] == ds][rank::2] for ds in data.DATA]
    for i, pair in enumerate(zip(*parts, strict=True)):
        for j, s in enumerate(pair):
            shift = (i + rank + j) % len(policies)
            for p in policies[shift:] + policies[:shift]:
                yield s, p


def plan(splits, stage, rank):
    split, policies = {
        "pilot": ("pilot", POLICIES),
        "cal": ("cal", CAL),
        "verify": ("cal", (QUERY,)),
        "eval": ("eval", POLICIES),
    }[stage]
    return list(jobs(splits[split], rank, policies))


def fingerprint(manifest, stage, rank, settings):
    return digest([manifest, stage, rank, settings])


def initialize(rank, roots, manifest):
    global model, worker_locks
    worker_locks = lock_worker(roots, rank)
    t = time.monotonic()
    model = (
        backend.Mock()
        if manifest["mock"]
        else backend.GPU(manifest["devices"][rank], manifest["paths"])
    )
    model.load_s = time.monotonic() - t


def lock_worker(roots, rank):
    dirs = [r / f"worker-{rank}" for r in roots]
    for d in dirs:
        d.mkdir(exist_ok=True)
    return lock(dirs)


def worker(roots, manifest, rank, stage, settings, work):
    db = Journal(roots, stage, rank, fingerprint(manifest, stage, rank, settings))
    started = time.monotonic()
    try:
        for i, (s, p) in enumerate(work, 1):
            if (roots[0] / "STOP").exists():
                raise RuntimeError("Stop requested. Remove STOP to resume.")
            if (s["dataset"], s["id"], p) not in db.rows:
                model.check()
                cutoff = settings[s["dataset"]]["cutoff"] if settings else T
                t = time.perf_counter()
                row = episode(s, p, model, cutoff)
                model.check()
                row.update(rank=rank, stage=stage)
                db.put(row)
                if stage == "pilot":
                    print(
                        f"pilot shard {rank}: {i}/{len(work)} including writes {time.perf_counter() - t:.3f}s",
                        flush=True,
                    )
            if i % 50 == 0 or i == len(work):
                print(
                    f"{stage} shard {rank}: {i}/{len(work)} incl. resumed", flush=True
                )
        return {"load_s": model.load_s, "stage_s": time.monotonic() - started}
    finally:
        db.close()


def collect(roots, manifest, splits, stage, settings=None):
    groups = {}
    for rank in range(2):
        db = Journal(
            roots,
            stage,
            rank,
            fingerprint(manifest, stage, rank, settings),
            readonly=True,
        )
        try:
            expected = {
                (s["dataset"], s["id"], p) for s, p in plan(splits, stage, rank)
            }
            if db.rows.keys() != expected:
                raise ValueError(f"Incomplete or misplaced {stage} shard {rank}")
            for (ds, q, p), r in db.rows.items():
                groups.setdefault((ds, q), {})[p] = r
        finally:
            db.close()
    return groups


def forecast(pilot, times, mock):
    estimates = []
    for i in range(2):
        rows = [r for g in pilot.values() for r in g.values() if r["rank"] == i]
        episode_s = sum(r["seconds"] for r in rows)
        # Include observed journal/worker overhead for an uninterrupted pilot.
        mean = max(episode_s, times[i]["stage_s"]) / len(rows)
        estimates.append(
            {
                "shard": i,
                "seconds_per_episode": mean,
                "load_s": times[i]["load_s"],
                "cal_h": 750 * mean / 3600,
                "eval_h": 4000 * mean / 3600,
            }
        )
    hours = (
        max(r["cal_h"] for r in estimates)
        + max(r["eval_h"] for r in estimates)
        + max(r["load_s"] for r in estimates) / 3600
    )
    return {
        "mock": mock,
        "shards": estimates,
        "full_hours": hours,
        "with_30pct_margin_h": 1.3 * hours,
        "assumptions": "Similar episode mix. Includes load, 1500 calibration/verification and 8000 evaluation episodes. Excludes downloads and CPU report. Resumed pilot may undercount I/O.",
    }


def settings_for(cal):
    return {
        ds: calibrate([cal[k] for k in sorted(cal) if k[0] == ds]) for ds in data.DATA
    }


def verify(cal, online, settings):
    for (ds, q), g in cal.items():
        large = g[ACTION]["calls"][0]["entropy"] > settings[ds]["cutoff"]
        ref = g[LARGE_BRANCH if large else SMALL_BRANCH]
        if decision_trace(ref) != decision_trace(online[ds, q][QUERY]):
            raise ValueError("Online query replay differs from frozen branch")
    return {
        ds: statistics.mean(
            g[QUERY]["call_s"] for (d, q), g in online.items() if d == ds
        )
        for ds in data.DATA
    }


def file_sizes(paths):
    return {
        tier: {
            p.name: p.stat().st_size
            for p in Path(path).iterdir()
            if p.suffix in {".json", ".safetensors", ".txt"}
        }
        for tier, path in paths.items()
    }


def prepare(roots, mock, ids):
    if mock:
        devices = [{"mock": i} for i in ids]
    else:
        for root in roots:
            if shutil.disk_usage(root).free < 10 * 2**30:
                raise RuntimeError(f"Need 10 GiB free for results on {root}")
        devices = backend.hardware(ids)
    versions = ["rank-bm25", "numpy", "matplotlib", "scipy"]
    if not mock:
        versions.extend(
            [
                "torch",
                "transformers",
                "huggingface-hub",
                "accelerate",
                "pyarrow",
                "tokenizers",
                "nvidia-ml-py",
                "safetensors",
            ]
        )
    cfg = {
        "mock": mock,
        "devices": devices,
        "python": platform.python_version(),
        "versions": {n: md.version(n) for n in versions},
        "code": data.code_hash(),
        "models": data.MODELS,
        "sources": data.DATA,
        "policies": POLICIES,
        "seed": data.SEED,
    }
    if any((r / "manifest.json").exists() for r in roots):
        manifest = recover(roots, "manifest.json")
        if digest(cfg) != digest({k: manifest[k] for k in cfg}):
            raise ValueError(
                "GPU list, environment or code changed. Restore original setup or use a fresh run."
            )
        splits = recover(roots, "splits.json")
        if digest(splits) != manifest["data"]:
            raise ValueError("Split hash changed")
        if not mock and any(not Path(p).is_dir() for p in manifest["paths"].values()):
            raise ValueError("Restore original model cache before resuming")
    else:
        splits, paths = (data.mock_splits(), {}) if mock else data.download()
        manifest = dict(
            **cfg, paths=paths, data=digest(splits), files=file_sizes(paths)
        )
        freeze(roots, "splits.json", splits)
        freeze(roots, "manifest.json", manifest)
    if file_sizes(manifest["paths"]) != manifest["files"]:
        raise ValueError("Cached model files changed. Restore the frozen snapshot.")
    data.validate(splits, mock)
    if (
        not mock
        and digest(splits)
        != "a200ed61c1367ea72f49f7d6004f507c429f96d3ce61d1641858fe1a3ac8800c"
    ):
        raise ValueError("Splits differ from validated dev-file selection")
    return manifest, splits


def pipeline(mode, roots, mock, ids):
    if mode == "report":
        manifest = recover(roots, "manifest.json")
        splits = recover(roots, "splits.json")
        if (
            manifest["mock"] != mock
            or data.code_hash() != manifest["code"]
            or digest(splits) != manifest["data"]
        ):
            raise ValueError("Report source or split mismatch")
        data.validate(splits, mock)
    else:
        manifest, splits = prepare(roots, mock, ids)
    if mode == "check":
        print(
            "Prepared inputs and model access verified. Pilot checks CUDA and decoding."
        )
        return
    if mode in ("full", "report"):
        # Repair a missing pilot replica from its peer before checking closure.
        if mode == "full":
            for rank in range(2):
                Journal(
                    roots, "pilot", rank, fingerprint(manifest, "pilot", rank, None)
                ).close()
        collect(roots, manifest, splits, "pilot")
        recover(roots, "pilot.json")
    with ExitStack() as stack:
        pools = []
        if mode != "report":
            pools = [
                stack.enter_context(
                    ProcessPoolExecutor(
                        1,
                        mp_context=multiprocessing.get_context("spawn"),
                        initializer=initialize,
                        initargs=(i, roots, manifest),
                    )
                )
                for i in range(2)
            ]

        def stage(name, settings=None):
            times = {}
            if pools:
                futures = {
                    pool.submit(
                        worker,
                        roots,
                        manifest,
                        i,
                        name,
                        settings,
                        plan(splits, name, i),
                    ): i
                    for i, pool in enumerate(pools)
                }
                try:
                    for f in as_completed(futures):
                        times[futures[f]] = f.result()
                except BaseException:
                    (roots[0] / "STOP").touch()
                    raise
            return collect(roots, manifest, splits, name, settings), times

        if mode == "pilot":
            pilot, times = stage("pilot")
            if not mock:
                for rank in range(2):
                    for p in POLICIES:
                        rows = [g[p] for g in pilot.values() if g[p]["rank"] == rank]
                        if all(
                            all(s["action"] == "invalid" for s in r["steps"])
                            for r in rows
                        ):
                            raise ValueError(
                                f"No valid actions for {p} on worker {rank}"
                            )
                        if (
                            manifest["devices"][rank]["energy"]
                            and sum(r["joules"] for r in rows) <= 0
                        ):
                            raise ValueError("NVML energy did not advance")
            if any((r / "pilot.json").exists() for r in roots):
                result = recover(roots, "pilot.json")
            else:
                result = forecast(pilot, times, mock)
                result["first_entropy_range"] = [
                    min(g[ACTION]["calls"][0]["entropy"] for g in pilot.values()),
                    max(g[ACTION]["calls"][0]["entropy"] for g in pilot.values()),
                ]
                result["escalated_steps"] = sum(
                    c["discarded"] for g in pilot.values() for c in g[ACTION]["calls"]
                )
                result["energy_supported"] = [
                    dev.get("energy", False) for dev in manifest["devices"]
                ]
                result["finished"] = {
                    p: sum(bool(g[p]["prediction"]) for g in pilot.values())
                    for p in POLICIES
                }
                freeze(roots, "pilot.json", result)
            print(result, flush=True)
            return

        cal, _ = stage("cal")
        settings = settings_for(cal)
        if mode == "report" and recover(roots, "cutoffs.json") != settings:
            raise ValueError("Calibration mismatch")
        freeze(roots, "cutoffs.json", settings)
        check, _ = stage("verify", settings)
        online = verify(cal, check, settings)
        frozen = {
            "settings": settings,
            "online_call_s": online,
            "run": digest(manifest),
        }
        if mode == "report" and recover(roots, "frozen.json") != frozen:
            raise ValueError("Frozen protocol mismatch")
        freeze(roots, "frozen.json", frozen)
        print("Frozen", frozen, flush=True)
        evaluation, _ = stage("eval", settings)
    from analysis import report

    report(roots[0], manifest, splits, cal, evaluation, settings)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "pilot", "full", "report"])
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mirror", type=Path, required=True)
    ap.add_argument("--gpus", default="0,1")
    args = ap.parse_args()
    ids = [int(i) for i in args.gpus.split(",")]
    if len(set(ids)) != 2 or len(ids) != 2 or min(ids) < 0:
        ap.error("Choose exactly two distinct nonnegative GPU indices")
    roots = [args.out.resolve(), args.mirror.resolve()]
    if roots[0] == roots[1]:
        ap.error("Choose distinct output and mirror paths")
    if args.mock:
        print("MOCK ONLY. Synthetic results.", flush=True)
    elif args.mode != "report" and (
        not os.environ.get("EMC2_HOME")
        or any(
            not p.is_relative_to(Path(os.environ["EMC2_HOME"]).resolve()) for p in roots
        )
    ):
        ap.error("Use bash run.sh on scratch")
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
    handles = lock(roots)
    try:
        pipeline(args.mode, roots, args.mock, ids)
    finally:
        for h in handles:
            h.close()


if __name__ == "__main__":
    main()
