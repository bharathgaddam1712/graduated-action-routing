import csv
import importlib.util
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import analysis
import backend
import data
import run
from routing import (
    ACTION,
    CAL,
    LARGE,
    LARGE_BRANCH,
    POLICIES,
    QUERY,
    REFERENCE,
    SMALL_BRANCH,
    STEP,
    calibrate,
    correct,
    decision_trace,
    episode,
    parse,
)
from storage import Journal, read


class Protocol(unittest.TestCase):
    def setUp(self):
        self.sample = data.mock_splits()["pilot"][0]
        self.model = backend.Mock()

    def test_parser(self):
        self.assertEqual(parse("Thought: x\nAction: Finish[ Ann ]"), ("finish", "Ann"))
        for bad in [
            "Action: Search[ ]",
            "Action: Search[a\nb]",
            "Action: Search[b] words",
            "Action: Finish[yes]\nAction: Search[a]",
            "Action: Search[[a]]",
            "Finish[yes]",
        ]:
            self.assertEqual(parse(bad)[0], "invalid")
        self.assertFalse(correct("", "a"))
        self.assertTrue(correct("The Eiffel Tower.", "eiffel tower"))

    def test_direct_single_call(self):
        for name, tiers in [(STEP, ["small", "large"]), (LARGE, ["large", "large"])]:
            r = episode(self.sample, name, self.model)
            self.assertEqual([c["tier"] for c in r["calls"]], tiers)
            self.assertTrue(all(c["entropy"] is None for c in r["calls"]))

    def test_query_commits_and_ties(self):
        h = episode(self.sample, ACTION, self.model)["calls"][0]["entropy"]
        for threshold, expected in [
            (h, ["small", "small"]),
            (-1, ["small", "large", "large"]),
        ]:
            row = episode(self.sample, QUERY, self.model, threshold)
            self.assertEqual([c["tier"] for c in row["calls"]], expected)
            self.assertEqual(row["calls"][0]["discarded"], threshold < h)
            self.assertEqual(row["call_s"], len(expected) * 1e-7)
        with self.assertRaises(ValueError):
            episode(self.sample, QUERY, self.model)

    def test_gate(self):
        shuffled = data.mock_splits()["eval"]
        total = 0
        for s in shuffled:
            fast = episode(s, ACTION, self.model)
            ref = episode(s, REFERENCE, self.model)
            self.assertEqual(decision_trace(fast), decision_trace(ref))
            for c in fast["calls"]:
                if c["discarded"]:
                    self.assertEqual(c["output"], 1)
                    total += 1
        self.assertGreater(total, 0)

    def test_trim(self):
        class Tok:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return list(messages[-1]["content"])

        tok = Tok()
        ids, n = backend.encode(tok, "my question", ["o" * 2200, "latest"])
        self.assertEqual(n, 1)
        self.assertEqual("".join(ids), "Question: my question\n\nlatest")
        self.assertIn("Search", tok.messages[0]["content"])
        with self.assertRaises(ValueError):
            backend.encode(tok, "q" * 2100, [])

    def test_calibration_ties(self):
        groups = []
        for h in [1.0, 1.0, 3.0]:
            g = {p: episode(self.sample, p, self.model) for p in CAL}
            for p, row in g.items():
                row["calls"][0]["entropy"] = h
                row["call_s"] = {SMALL_BRANCH: 1, LARGE_BRANCH: 4}.get(p, 2)
            groups.append(g)
        result = calibrate(groups)
        self.assertEqual(result["cutoff"], 1)
        self.assertEqual(result["predicted_s"], 2)
        self.assertEqual(result["n_cutoffs"], 3)
        groups[0][REFERENCE]["calls"][-1]["text"] = "wrong"
        with self.assertRaises(ValueError):
            calibrate(groups)

    def test_no_overlap(self):
        s = data.mock_splits()
        s["cal"][0]["question"] = s["eval"][0]["question"].upper()
        with self.assertRaises(ValueError):
            data.validate(s, True)

    def test_plan(self):
        self.assertEqual(len(POLICIES), 4)
        for stage, expected in [
            ("pilot", 80),
            ("cal", 600),
            ("verify", 150),
            ("eval", 4000),
        ]:
            splits = {
                k: [
                    {"dataset": ds, "id": f"{ds}{i}"}
                    for ds in data.DATA
                    for i in range(n)
                ]
                for k, n in data.SIZES.items()
            }
            a, b = [run.plan(splits, stage, i) for i in range(2)]
            self.assertEqual(len(a), expected)
            self.assertEqual(len(b), expected)
            self.assertFalse({s["id"] for s, p in a} & {s["id"] for s, p in b})

    def test_preflight(self):
        nv = Mock()
        nv.nvmlDeviceGetComputeRunningProcesses.return_value = []
        nv.nvmlDeviceGetMemoryInfo.return_value.free = 10 * 2**30
        with patch.dict(sys.modules, {"pynvml": nv}):
            with self.assertRaisesRegex(RuntimeError, "32 GiB"):
                backend.hardware([0, 1])
            nv.nvmlDeviceGetMemoryInfo.return_value.free = 90 * 2**30
            nv.nvmlDeviceGetComputeRunningProcesses.return_value = [Mock(pid=987654)]
            with self.assertRaisesRegex(RuntimeError, "Other compute"):
                backend.hardware([0, 1])
            nv.nvmlDeviceGetComputeRunningProcesses.return_value = []
            nv.NVMLError_NotSupported = NotImplementedError
            nv.nvmlDeviceGetTotalEnergyConsumption.side_effect = NotImplementedError
            self.assertFalse(backend.hardware([0, 1])[0]["energy"])

    def test_gate_permission_failure_before_weights(self):
        api = Mock()
        api.get_hf_file_metadata.side_effect = PermissionError
        with (
            patch.dict(sys.modules, {"huggingface_hub": api}),
            self.assertRaisesRegex(RuntimeError, "approval"),
        ):
            data.download()
        api.snapshot_download.assert_not_called()

    def test_stats(self):
        lo, hi = analysis.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.23659, 4)
        self.assertAlmostEqual(hi, 0.76341, 4)
        x = analysis.np.array([1.0, 2.0, 3.0])
        self.assertEqual(analysis.bootstrap(2 * x, x, True), [2.0, 2.0, 2.0])
        rows = [{"p": p} for p in [0.01, 0.04, 0.03]]
        analysis.holm(rows)
        self.assertEqual([r["holm"] for r in rows], [0.03, 0.06, 0.06])

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Optional tiny CPU model test"
    )
    def test_transformers_greedy_gate(self):
        import torch
        import transformers as tr

        torch.manual_seed(3)
        for config, cls in [
            (tr.Qwen2Config, tr.Qwen2ForCausalLM),
            (tr.LlamaConfig, tr.LlamaForCausalLM),
        ]:
            m = cls(
                config(
                    vocab_size=100,
                    hidden_size=32,
                    intermediate_size=64,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_hidden_layers=1,
                    eos_token_id=None,
                )
            ).eval()
            with torch.inference_mode():
                prompt = torch.tensor([[1, 2, 3]])

                def gen(g, m=m, prompt=prompt):
                    return backend.decode(
                        m,
                        prompt,
                        g,
                        {
                            "attention_mask": torch.ones_like(prompt),
                            "max_new_tokens": 6,
                            "pad_token_id": 0,
                        },
                    )

                base = gen(None)
                gate = backend.Gate(-1, True)
                self.assertEqual(gen(gate).tolist(), base[:1].tolist())
                ref = backend.Gate(-1, False)
                self.assertEqual(gen(ref).tolist(), base.tolist())
                self.assertEqual(ref.entropy.item(), gate.entropy.item())
                self.assertEqual(gen(backend.Gate(100, True)).tolist(), base.tolist())


class Recovery(unittest.TestCase):
    def test_two_copies(self):
        with tempfile.TemporaryDirectory() as d:
            roots = [Path(d) / s for s in ("a", "b")]
            for r in roots:
                r.mkdir()
            j = Journal(roots, "cal", 1, "test")
            row = {"dataset": "x", "id": "q", "policy": STEP, "rank": 1, "stage": "cal"}
            j.insert(j.dbs[0], row)
            j.close()
            j = Journal(roots, "cal", 1, "test")
            self.assertEqual(len(j.rows), 1)
            j.close()
            (roots[0] / "cal-1.sqlite").unlink()
            j = Journal(roots, "cal", 1, "test")
            self.assertEqual(len(j.rows), 1)
            j.close()
            with self.assertRaises(ValueError):
                Journal(roots, "cal", 1, "changed")
            db = sqlite3.connect(roots[1] / "cal-1.sqlite")
            db.execute("update episodes set checksum='bad'")
            db.commit()
            db.close()
            with self.assertRaises(ValueError):
                Journal(roots, "cal", 1, "test")

    def test_integration(self):
        with tempfile.TemporaryDirectory() as d:
            roots = [Path(d) / s for s in ("a", "b")]
            for r in roots:
                r.mkdir()

            def pipeline(mode):
                run.pipeline(mode, roots, True, [0, 1])

            with self.assertRaises(ValueError):
                pipeline("full")
            pipeline("pilot")
            with self.assertRaises(ValueError):
                run.prepare(roots, True, [1, 0])
            pipeline("full")
            out = roots[0] / "MOCK_report"
            self.assertEqual(read(out / "COMPLETE.json")["episodes"], 48)
            table = (out / "results.csv").read_bytes()
            with (out / "paired.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)
            (roots[0] / "eval-1.sqlite").unlink()
            with self.assertRaises(ValueError):
                pipeline("report")
            pipeline("full")
            pipeline("report")
            self.assertEqual((out / "results.csv").read_bytes(), table)
