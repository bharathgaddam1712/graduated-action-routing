"""Stop on the first complete nonempty ReAct command in generated tokens only."""

import re
import time

import backend
from routing import parse

COMMAND = re.compile(
    r"^[ \t]*Action[ \t]*:[ \t]*(?:Search|Finish)[ \t]*\[[^\[\]\r\n]+\]", re.I | re.M
)


def first(text):
    for m in COMMAND.finditer(text):
        if parse(m[0])[0] != "invalid":
            return m
    return None


class Stop:
    def __init__(self, tok, start, closing):
        self.tok = tok
        self.start = start
        self.closing = closing
        self.hit = False

    def __call__(self, input_ids, scores, **kwargs):
        # Decode the generated prefix only for tokens that can close a command.
        if int(input_ids[0, -1]) not in self.closing:
            return False
        text = self.tok.decode(
            input_ids[0, self.start :].tolist(), skip_special_tokens=True
        )
        self.hit = first(text) is not None
        return self.hit


class StopModel:
    def __init__(self, model, tok):
        self.model = model
        self.tok = tok
        # Qwen2 and Llama 3 use byte-level BPE. Include merged tokens like "]\n".
        self.closing = {i for t, i in tok.get_vocab().items() if "]" in t}
        if not self.closing:
            raise RuntimeError("No action terminators in vocabulary")

    def generate(self, **kwargs):
        from transformers import StoppingCriteriaList

        self.stop = Stop(self.tok, kwargs["input_ids"].shape[1], self.closing)
        criteria = list(kwargs.get("stopping_criteria", []))
        kwargs["stopping_criteria"] = StoppingCriteriaList([*criteria, self.stop])
        return self.model.generate(**kwargs)


class FirstGPU(backend.GPU):
    def __init__(self, device, paths):
        super().__init__(device, paths)
        self.models = {k: StopModel(m, self.toks[k]) for k, m in self.models.items()}
        for mdl in self.models.values():
            ids = mdl.tok.encode(
                "Thought: x\nAction: Search[abc]\n", add_special_tokens=False
            )
            tokens = self.torch.tensor([ids], device="cuda")
            criterion = Stop(mdl.tok, 0, mdl.closing)
            if not any(criterion(tokens[:, :i], None) for i in range(1, len(ids) + 1)):
                raise RuntimeError("Tokenizer failed bracket detection")

    def generate(self, tier, *args, **kwargs):
        start = time.perf_counter()
        c = super().generate(tier, *args, **kwargs)
        wrapper = self.models[tier]
        if not isinstance(wrapper, StopModel):  # base warmup
            return c
        m = first(c["text"])
        if bool(m) != wrapper.stop.hit:
            raise RuntimeError("Decoded command and token stop disagree")
        c["action_stop"] = bool(m)
        if m:
            c["raw_prefix"] = c["text"]
            # Ignore trailing characters fused into the closing token. If an earlier
            # malformed Action line exists, retain only the first valid command.
            prefix = c["text"][: m.end()]
            c["text"] = prefix if parse(prefix)[0] != "invalid" else m[0].strip()
        c["wall_s"] = time.perf_counter() - start
        return c

    def telemetry(self):
        nv = self.nv

        def get(fn, *args):
            try:
                return getattr(nv, fn)(self.handle, *args)
            except (nv.NVMLError, AttributeError):
                return None

        util = get("nvmlDeviceGetUtilizationRates")
        return dict(
            unix_s=time.time(),
            temperature_c=get("nvmlDeviceGetTemperature", nv.NVML_TEMPERATURE_GPU),
            sm_mhz=get("nvmlDeviceGetClockInfo", nv.NVML_CLOCK_SM),
            memory_mhz=get("nvmlDeviceGetClockInfo", nv.NVML_CLOCK_MEM),
            power_mw=get("nvmlDeviceGetPowerUsage"),
            utilization_pct=getattr(util, "gpu", None),
            throttle_mask=get("nvmlDeviceGetCurrentClocksThrottleReasons"),
        )
