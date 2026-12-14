"""Frozen routing protocol. Evaluation always has exactly four policies."""

import hashlib
import json
import math
import re
import string
import time

from rank_bm25 import BM25Okapi

ACTION, QUERY, STEP, LARGE = POLICIES = (
    "entropy_2.0",
    "query",
    "step_1",
    "always_large",
)
REFERENCE, SMALL_BRANCH, LARGE_BRANCH = "full_draft", "force_small", "force_large"
CAL = (ACTION, REFERENCE, SMALL_BRANCH, LARGE_BRANCH)
T = 2.0
LIMIT = 8
INPUT = 2048
OUTPUT = 256
SYSTEM = """You are a reasoning agent that solves multi-hop questions by alternating between thinking and using tools.
Available tools:
- Search[query]: Search for relevant information. Returns the most relevant passages.
- Finish[answer]: Provide your final answer and stop.
Format each step exactly as:
Thought: <your reasoning>
Action: Search[<query>] or Finish[<answer>]
Do not include anything else after an Action line."""


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def parse(text):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if (
        not lines
        or sum(bool(re.match(r"Action\s*:", s, re.IGNORECASE)) for s in lines) != 1
    ):
        return "invalid", ""
    m = re.fullmatch(
        r"Action\s*:\s*(Search|Finish)\s*\[([^\[\]]+)\]", lines[-1], re.IGNORECASE
    )
    if not m or not m[2].strip():
        return "invalid", ""
    return m[1].lower(), m[2].strip()


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def correct(answer, gold):
    return bool(answer.strip()) and normalize(answer) == normalize(gold)


def episode(sample, policy, backend, cutoff=None):
    if policy not in (*POLICIES, *CAL):
        raise ValueError(policy)
    if policy == QUERY and (cutoff is None or not math.isfinite(cutoff)):
        raise ValueError("Missing query cutoff")
    backend.begin()
    start = time.perf_counter()
    passages = sample["passages"]
    index = BM25Okapi([re.findall(r"\w+", p.lower()) for p in passages])
    calls, steps, turns = [], [], []
    committed = None
    prediction = ""

    def invoke(tier, threshold=None, early=True):
        c = backend.generate(tier, sample["question"], turns, threshold, early)
        c.update(tier=tier, step=i, discarded=False)
        calls.append(c)
        return c

    for i in range(LIMIT):
        if policy == LARGE or policy == STEP:
            out = invoke("small" if policy == STEP and i == 0 else "large")
        elif committed:
            out = invoke(committed)
        else:
            threshold = {QUERY: cutoff, SMALL_BRANCH: 100.0, LARGE_BRANCH: -1.0}.get(
                policy, T
            )
            out = invoke("small", threshold, policy != REFERENCE)
            if out["entropy"] > threshold:
                out["discarded"] = True
                out = invoke("large")
            if policy in (QUERY, SMALL_BRANCH, LARGE_BRANCH):
                committed = out["tier"]
        action, arg = parse(out["text"])
        step = {
            "tier": out["tier"],
            "action": action,
            "arg": arg,
            "passage_ids": [],
            "visible_chars": [],
        }
        steps.append(step)
        if action == "finish":
            prediction = arg
            break
        if action == "search":
            scores = index.get_scores(re.findall(r"\w+", arg.lower()))
            best = sorted(range(len(passages)), key=lambda j: (-float(scores[j]), j))[
                :2
            ]
            step.update(passage_ids=best, best_score=float(scores[best[0]]))
            obs = "\n\n".join(passages[j] for j in best)[:500]
            n = len(passages[best[0]])
            step["visible_chars"] = [
                min(500, n),
                min(len(passages[best[1]]), max(0, 498 - n)),
            ]
        else:
            obs = "Invalid action. Use Action: Search[query] or Action: Finish[answer]."
        turns.append(out["text"].strip() + "\nObservation: " + obs)
    joules, peak = backend.end()
    elapsed = time.perf_counter() - start
    return {
        "dataset": sample["dataset"],
        "id": sample["id"],
        "policy": policy,
        "calls": calls,
        "steps": steps,
        "prediction": prediction,
        "seconds": elapsed,
        "joules": joules,
        "peak_bytes": peak,
        "call_s": sum(c["wall_s"] for c in calls),
        "em": correct(prediction, sample["answer"]),
        "alias_em": any(
            correct(prediction, a) for a in [sample["answer"], *sample["aliases"]]
        ),
    }


def decision_trace(row):
    return [(c["tier"], c["text"]) for c in row["calls"] if not c["discarded"]]


def calibrate(groups):
    """Enumerate all reachable branch assignments, keeping entropy ties together."""
    target = sum(g[ACTION]["call_s"] for g in groups) / len(groups)
    examples = []
    for g in groups:
        hs = [g[p]["calls"][0]["entropy"] for p in CAL]
        if len(set(hs)) != 1:
            raise ValueError("First-step entropy changed on the same prompt")
        if decision_trace(g[REFERENCE]) != decision_trace(g[ACTION]):
            raise ValueError(
                "Early exit changed the executed trajectory. Inspect calibration."
            )
        examples.append((hs[0], g[SMALL_BRANCH]["call_s"], g[LARGE_BRANCH]["call_s"]))

    def cost(t):
        return sum(b if h > t else a for h, a, b in examples) / len(examples)

    curve = [(cost(t), t) for t in sorted({-1.0, *(h for h, _, _ in examples)})]
    mean, cutoff = min(curve, key=lambda pair: (abs(pair[0] - target), *pair))
    return {
        "cutoff": cutoff,
        "target_s": target,
        "predicted_s": mean,
        "reachable_s": [min(curve)[0], max(curve)[0]],
        "outside_range": not min(curve)[0] <= target <= max(curve)[0],
        "n_cutoffs": len(curve),
    }
