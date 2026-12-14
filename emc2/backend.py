"""One resident model pair per device. One outstanding request for attributable latency."""

import math
import os
import time

from routing import INPUT, OUTPUT, SYSTEM, digest


def encode(tokenizer, question, turns):
    for dropped in range(len(turns) + 1):
        content = "Question: " + question
        if dropped < len(turns):
            content += "\n\n" + "\n".join(turns[dropped:])
        ids = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": content},
            ],
            tokenize=True,
            add_generation_prompt=True,
            date_string="14 Dec 2026",
        )
        if len(ids) <= INPUT:
            return ids, dropped
    raise ValueError("Question plus control prompt exceeds input budget")


class Gate:
    """Capture one FP32 entropy in nats. No per-token vocabulary history."""

    def __init__(self, threshold, early):
        self.threshold = threshold
        self.early = early
        self.entropy = None

    def __call__(self, input_ids, scores):
        if self.entropy is None:
            import torch

            p = scores[0].float().softmax(dim=-1)
            self.entropy = torch.special.entr(p).sum()
        return scores

    def stop(self, input_ids, scores, **kwargs):
        return (self.entropy > self.threshold) if self.early else False


def decode(model, encoded, gate, kwargs):
    from transformers import LogitsProcessorList, StoppingCriteriaList

    features = (
        {}
        if gate is None
        else {
            "logits_processor": LogitsProcessorList([gate]),
            "stopping_criteria": StoppingCriteriaList([gate.stop]),
        }
    )
    return model.generate(
        input_ids=encoded,
        do_sample=False,
        use_cache=True,
        temperature=None,
        top_k=None,
        top_p=None,
        **kwargs,
        **features,
    )[0, encoded.shape[1] :]


def isolated(nv, handle):
    others = [
        p.pid
        for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)
        if p.pid != os.getpid()
    ]
    if others:
        raise RuntimeError(
            f"Other compute processes {others}. Reserve both GPUs exclusively."
        )


def hardware(indices):
    import pynvml as nv

    nv.nvmlInit()
    result = []
    try:
        for idx in indices:
            h = nv.nvmlDeviceGetHandleByIndex(idx)
            isolated(nv, h)
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            print(
                f"GPU {idx} {nv.nvmlDeviceGetName(h)} free {mem.free / 2**30:.1f} GiB",
                flush=True,
            )
            if mem.free < 32 * 2**30:
                raise RuntimeError("Need at least 32 GiB free on each GPU")
            try:
                nv.nvmlDeviceGetTotalEnergyConsumption(h)
                energy = True
            except nv.NVMLError_NotSupported:
                energy = False
            try:
                limit = nv.nvmlDeviceGetPowerManagementLimit(h)
            except nv.NVMLError_NotSupported:
                limit = None
            result.append(
                {
                    "index": idx,
                    "uuid": nv.nvmlDeviceGetUUID(h),
                    "name": nv.nvmlDeviceGetName(h),
                    "driver": nv.nvmlSystemGetDriverVersion(),
                    "total": mem.total,
                    "energy": energy,
                    "power_limit_mw": limit,
                }
            )
    finally:
        nv.nvmlShutdown()
    return result


class GPU:
    def __init__(self, device, paths):
        os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
        import pynvml as nv
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 32 * 2**30:
            raise RuntimeError("Expected one visible device with >=32 GiB free")
        nv.nvmlInit()
        self.nv = nv
        self.handle = nv.nvmlDeviceGetHandleByUUID(device["uuid"])
        self.energy = device["energy"]
        self.check()
        props = torch.cuda.get_device_properties(0)
        actual = getattr(props, "uuid", None)
        if actual is not None and str(actual).lower().removeprefix("gpu-") != device[
            "uuid"
        ].lower().removeprefix("gpu-"):
            raise RuntimeError("CUDA/NVML device UUID mismatch")
        torch.manual_seed(20261214)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        self.models = {}
        self.toks = {}
        for tier, path in paths.items():
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.toks[tier] = tok
            self.models[tier] = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                device_map={"": "cuda:0"},
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
                use_safetensors=True,
            ).eval()
            if any(p.device.type != "cuda" for p in self.models[tier].parameters()):
                raise RuntimeError("Unexpected model offload")
            # Exercise near-limit prefill, KV-cache growth and the real gate on both devices.
            self.begin()
            self.generate(tier, "Ready?", [], None, True, stress=True)
            if tier == "small":
                probe = self.generate(tier, "Ready?", [], -1.0, True)
                if probe["output"] != 1:
                    raise RuntimeError("Early stopping failed")
            self.end()
        print(
            "Ready",
            device,
            torch.__version__,
            torch.version.cuda,
            torch.cuda.get_device_capability(),
            flush=True,
        )

    def check(self):
        isolated(self.nv, self.handle)

    def read(self):
        if self.energy:
            return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)

    def begin(self):
        self.torch.cuda.synchronize()
        self.torch.cuda.reset_peak_memory_stats()
        self.before = self.read()

    def end(self):
        self.torch.cuda.synchronize()
        after = self.read()
        if self.energy and after < self.before:
            raise RuntimeError("GPU energy counter reset")
        return (
            (after - self.before) / 1000 if self.energy else None,
            self.torch.cuda.max_memory_allocated(),
        )

    def generate(self, tier, question, turns, threshold, early, stress=False):
        torch = self.torch
        torch.cuda.synchronize()
        start = time.perf_counter()
        tok = self.toks[tier]
        ids, dropped = encode(tok, question, turns)
        if stress:
            ids = [ids[0]] * (INPUT - len(ids)) + ids
        encoded = torch.tensor([ids], device="cuda", dtype=torch.long)
        opts = {
            "attention_mask": torch.ones_like(encoded),
            "max_new_tokens": OUTPUT,
            "pad_token_id": tok.pad_token_id
            if tok.pad_token_id is not None
            else tok.eos_token_id,
        }
        if stress:
            opts["min_new_tokens"] = OUTPUT
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        gate = Gate(threshold, early) if threshold is not None else None
        a.record()
        with torch.inference_mode():
            generated = decode(self.models[tier], encoded, gate, opts)
        b.record()
        b.synchronize()
        entropy = gate.entropy.item() if gate else None
        if gate and not math.isfinite(entropy):
            raise ValueError("Nonfinite entropy")
        tokens = generated.tolist()
        text = tok.decode(tokens, skip_special_tokens=True).strip()
        torch.cuda.synchronize()
        return {
            "text": text,
            "first_token_id": tokens[0],
            "input": len(ids),
            "dropped": dropped,
            "output": generated.numel(),
            "entropy": entropy,
            "cuda_s": a.elapsed_time(b) / 1000,
            "wall_s": time.perf_counter() - start,
        }


class Mock:
    """Synthetic CI only."""

    def check(self):
        pass

    def begin(self):
        pass

    def end(self):
        return 1.0, 0

    def generate(self, tier, question, turns, threshold, early):
        h = (
            (int(digest([question, len(turns)])[:4], 16) % 400) / 100
            if threshold is not None
            else None
        )
        reject = early and h is not None and h > threshold
        answer = "yes" if tier == "large" else "no"
        text = (
            "Thought"
            if reject
            else (
                "Action: Search[evidence]" if not turns else f"Action: Finish[{answer}]"
            )
        )
        return {
            "text": text,
            "entropy": h,
            "wall_s": 1e-7,
            "cuda_s": 1e-8,
            "dropped": 0,
            "first_token_id": 1,
            "input": 20,
            "output": 1 if reject else 8,
        }
