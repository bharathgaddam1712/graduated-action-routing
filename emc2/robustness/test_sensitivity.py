import tempfile
import unittest
from pathlib import Path

import experiment as e
from compare import report
from first_action import StopModel, first

import backend
import data
from routing import episode, parse
from storage import read


class Tests(unittest.TestCase):
    def test_parser(self):
        self.assertIsNone(
            first("Thought: Search[test]\nAction: Search[ ]\nAction: Finish[b\nc]")
        )
        match = first("Thought: [abc]\nAction: Search[first]\nAction: Finish[second]")
        self.assertEqual(parse(match[0]), ("search", "first"))
        self.assertEqual(
            parse(first("Action: bad\nAction: Finish[ok] more")[0]), ("finish", "ok")
        )

    def test_generation(self):
        import torch
        import transformers as tr

        class Tokenizer:
            def get_vocab(self):
                return {"x": 4, "Action: Search[": 5, "a": 6, "]\n": 7}

            def decode(self, ids, **kwargs):
                lookup = {i: t for t, i in self.get_vocab().items()}
                return "".join(lookup[i] for i in ids)

        class Force:
            def __call__(self, input_ids, scores):
                scores.fill_(-float("inf"))
                scores[0, [5, 6, 7, 4, 4][input_ids.shape[1] - 3]] = 0
                return scores

        for cfg, cls in [
            (tr.Qwen2Config, tr.Qwen2ForCausalLM),
            (tr.LlamaConfig, tr.LlamaForCausalLM),
        ]:
            m = cls(
                cfg(
                    vocab_size=16,
                    hidden_size=32,
                    intermediate_size=64,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_hidden_layers=1,
                    eos_token_id=None,
                )
            ).eval()
            w = StopModel(m, Tokenizer())
            for cutoff, expected in [(None, 3), (100, 3), (-1, 1)]:
                gate = backend.Gate(cutoff, True) if cutoff is not None else None
                lp = [Force()] + ([gate] if gate else [])
                out = w.generate(
                    input_ids=torch.tensor([[5, 6, 7]]),
                    max_new_tokens=5,
                    pad_token_id=0,
                    do_sample=False,
                    logits_processor=tr.LogitsProcessorList(lp),
                    stopping_criteria=tr.StoppingCriteriaList(
                        [gate.stop] if gate else []
                    ),
                )
                self.assertEqual(out.shape[1], 3 + expected)
                self.assertEqual(w.stop.hit, expected == 3)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as td:
            roots = [Path(td) / f for f in ("out", "copy")]
            for root in roots:
                root.mkdir()
            samples = data.mock_splits()
            samples["eval"] = [
                dict(r, id=r["id"] + str(i), question=r["question"] + str(i))
                for i in range(2)
                for r in samples["eval"]
            ]
            samples = e.subset(samples, 6)
            settings = {ds: {"cutoff": 1.0} for ds in data.DATA}
            m = {"mock": True}
            old = {}
            for rank in range(2):
                for s, p in e.run.plan(samples, "eval", rank):
                    r = episode(s, p, backend.Mock(), 1.0)
                    r["rank"] = rank
                    old.setdefault((s["dataset"], s["id"]), {})[p] = r
            e.launch(roots, m, samples, settings, True)
            e.pilot_check(roots, m, samples, settings, old)
            with self.assertRaises(ValueError):
                e.run.collect(roots, m, samples, "eval", settings)
            (roots[0] / "eval-1.sqlite").unlink()
            e.launch(roots, m, samples, settings, False)
            new = e.run.collect(roots, m, samples, "eval", settings)
            report(roots[0], m, samples, old, new)
            self.assertEqual(
                read(roots[0] / "MOCK_report/COMPLETE.json")["new_episodes"], 96
            )
