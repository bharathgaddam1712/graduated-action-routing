# EMC² two-GPU runbook

Use this directory or its standalone ZIP for **Do Fewer Large-Model Actions Make ReAct Agents Faster?** Read [the study plan](RESEARCH_PLAN.md) before the pilot. This is an inference experiment with four evaluation policies, two models and no weight training. This package is independent of the earlier 19-policy PAgE pipeline. Keep their results separate.

## 1. Reserve the node

Use Linux x86-64, Bash, Python 3.11 with venv, NVIDIA drivers compatible with the PyTorch CUDA 12.8 wheel, network access for first setup, and two exclusively allocated GPUs. The commands assume the two RTX PRO 6000 Blackwell cards are physical indices 0 and 1. The runner refuses a competing compute PID. Wait for a free allocation. Do not stop someone else's process. Use a normal host shell with matching NVML and OS process IDs.

Use a writable, persistent scratch allocation with working SQLite locks, atomic rename and fsync. Prefer local SSD. Check your cluster's quota and purge policy. Change the SCRATCH assignment below if the cluster uses another absolute path. Aim for at least 80 GiB available and check free space again after setup. The launch checks require 60 GiB for a fresh install, 35 GiB before initial preparation and 10 GiB for results, 24 GiB available host RAM and 32 GiB free per GPU. Use a private scratch directory. If allowed on the node, start a tmux session before running the following blocks so a disconnect does not kill the launcher.

```bash
tmux new -s emc2
```

Run the remaining commands **inside** the session. If tmux is unavailable use your scheduler's persistent allocation.

```bash
set -euo pipefail
umask 077
export SCRATCH="/scratch/$USER"
export GPUS=0,1 RUN_ID=emc2-v1
mkdir -p "$SCRATCH/emc2/code"
cd "$SCRATCH/emc2/code"
df -h .
free -h
python3.11 --version
nvidia-smi
```

## 2. Get one copy of the code

For a fresh ZIP install, download both files from the same revision. A private repository requires an authenticated Git checkout or a manual upload of both files to the code directory. Use either the ZIP or the Git path.

```bash
base=https://raw.githubusercontent.com/bharathgaddam1712/graduated-action-routing/master/downloads
curl -fL --retry 3 "$base/emc2.zip" -o emc2.zip
curl -fL --retry 3 "$base/emc2.zip.sha256" -o emc2.zip.sha256
sha256sum -c emc2.zip.sha256
unzip -n emc2.zip
cd emc2
```

Alternatively, from the empty code directory use Git.

```bash
git clone --depth 1 https://github.com/bharathgaddam1712/graduated-action-routing.git
cd graduated-action-routing
git rev-parse HEAD
python3.11 scripts/package_emc2.py --check
cd emc2
```

Stay in the directory containing `run.sh`. Never unpack over a previous run or update its code.

## 3. Install and verify model permissions

Request access to [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) using your own Hugging Face account. Wait for approval and use a read token authorized for that gated repository. [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) is the small model. Never paste tokens into commands, source files, logs or chat. The login prompt can decline storing Git credentials. An existing HF_TOKEN environment variable takes precedence over the login.

```bash
bash run.sh setup
bash run.sh login
bash run.sh check
```

Setup installs the pinned dependencies into `$SCRATCH/emc2/env` and runs CPU tests, including small randomly initialized Transformers models. The wrapper handles environment selection, temporary files, pip, model caches and logs. Check verifies both cards and gated configuration access before fetching weights. It verifies dataset checksums and the expected split hash, downloads only the pinned validation data and model snapshots, then writes the manifest. A missing permission, quota error, unsupported driver or failed test needs resolution before continuing. A 401 or 403 usually calls for checking the approved account and token scope. Repeat the failed step with the same settings.

## 4. Run the two-GPU pilot

```bash
bash run.sh pilot
out="$SCRATCH/emc2/results/$RUN_ID"
cat "$out/pilot.json"
```

Both workers load both models in FP16, check placement, exercise a 2,048-token prefill and 256-token decode and test a one-token rejection. The pilot runs four policies over 20 independent questions per dataset, 80 episodes per GPU. Inspect completed answers, entropy range, escalation count, GPU energy availability and time per shard. If no policy finishes or the gate never escalates, inspect raw pilot traces and document the issue. Avoid choosing a new threshold from evaluation accuracy. A change to the protocol needs a fresh run ID. Energy is omitted when unsupported. If power measurements matter, resolve device support before committing to a run.

The estimate uses the slower shard and includes the next model load. Pilot query uses a provisional cutoff and the calibration mix has extra full drafts. The 30% margin is a planning allowance. Download, approval and CPU reporting time are separate.

| Assumed mean seconds per episode per GPU | Pilot | Calibration and verification | Held-out evaluation | Total GPU wall time |
| --- | ---: | ---: | ---: | ---: |
| 5 | 7 min | 1.04 h | 5.56 h | 6.71 h |
| 10 | 13 min | 2.08 h | 11.11 h | 13.42 h |
| 20 | 27 min | 4.17 h | 22.22 h | 26.83 h |

These scenarios assume balanced workers and exclude initialization. Total GPU-hours are approximately twice elapsed two-GPU time. Use `with_30pct_margin_h` from your pilot to plan the remaining allocation.

## 5. Run calibration, evaluation and reporting

```bash
bash run.sh full
bash run.sh status
cat "$SCRATCH/emc2/results/$RUN_ID/report/COMPLETE.json"
```

The full command checks the complete pilot first, then runs 1,200 calibration trajectories, a fresh 300-trajectory query verification, and exactly 8,000 evaluation episodes. It requires matching early/full-draft action traces and matching online query decisions before evaluation. If verification fails, preserve all evidence and investigate reproducibility. The two workers keep models resident between these stages. Each GPU owns 500 questions per dataset for evaluation. GPU inference is parallel across questions on separate devices, with one request at a time per device to isolate the latency and energy measurement. Within a request the runner uses SDPA, cached autoregressive decoding and a first-token gate without retaining all vocabulary scores.

Detach with Ctrl+B followed by D. Reattach with `tmux attach -t emc2`. For progress in another shell set the same variables and return to the same code folder.

```bash
export SCRATCH="/scratch/$USER" GPUS=0,1 RUN_ID=emc2-v1
cd "$SCRATCH/emc2/code/emc2"
bash run.sh status
tail -n 25 "$SCRATCH/emc2/logs/$RUN_ID-full.log"
```

For a Git install use `$SCRATCH/emc2/code/graduated-action-routing/emc2`. At completion **each** worker has 80 pilot, 600 calibration, 150 verification and 4,000 evaluation rows. The CPU report rejects incomplete or misplaced episodes.

## 6. Stop, recover and back up

Each complete episode with all model calls is committed to a per-stage SQLite database using synchronous FULL, then to another database at `$SCRATCH/emc2/mirror/$RUN_ID`. The primary is `$SCRATCH/emc2/results/$RUN_ID`. A crash may lose the current uncommitted episode on each GPU. On restart the writer repairs missing rows from the surviving copy, validates identity and checksums, and skips committed rows. Corrupt or contradictory copies cause a stop. Preserve both and inspect before restoring a known-good snapshot. Same-filesystem mirrors cannot protect against deletion or loss of the entire scratch volume.

To request a stop after the current episodes, run this in the monitoring shell.

```bash
touch "$SCRATCH/emc2/results/$RUN_ID/STOP"
```

Wait for both workers to exit. A worker error also sets STOP. Inspect the log and fix the cause. If a shell exits under `set -e`, reattach or open a new shell, export the variables again and change back to the code directory. Resume **only the interrupted stage**. These commands clear the stop flag.

```bash
bash run.sh resume pilot    # if interrupted during pilot
# OR
bash run.sh resume full     # if interrupted in calibration, verification or evaluation
```

Preserve the exact code, device order, driver, power limit, package versions, paths and run ID. Restore missing cache files to the pinned revision. For a changed experiment use a new RUN_ID and repeat check and pilot. To restore an external snapshot, extract it into an empty scratch directory at the same original path before resuming, with the original environment and cache.

After the pilot and after completion, or when paused with all writers stopped, create a compressed archive on scratch and copy it to a separate approved durable volume before scratch expiry. Retain model access credentials privately. The archive excludes login data and weights.

```bash
cd "$SCRATCH/emc2"
file="$RUN_ID-$(date +%Y%m%d-%H%M%S).tar.gz"
tar -czf "$file" "results/$RUN_ID" "mirror/$RUN_ID" logs code
sha256sum "$file" > "$file.sha256"
sha256sum -c "$file.sha256"
cd -
```

## 7. Validate and interpret

Rerun the analysis on CPU with both checkpoint trees present. This command requires no GPU or model downloads.

```bash
bash run.sh report
out="$SCRATCH/emc2/results/$RUN_ID"
cat "$out/frozen.json"
cat "$out/report/results.csv"
cat "$out/report/paired.csv"
cat "$out/report/calibration_early_exit.csv"
```

Require `mock=false` and 8,000 episodes in `report/COMPLETE.json`. The report includes `results.tex`, `accuracy_latency.pdf`, `per_device.csv`, `ranking.csv`, `position.csv`, `episodes.csv` and `audit_sample.csv`. Times are seconds. Savings are fractions relative to always_large, EM is a fraction in CSV, and the paired differences use A minus B. The call-time ratio uses B divided by A. Inspect uncertainty, actual budget mismatch and both device summaries before drafting. Copy the audit sample before annotating it because report regeneration replaces files. Inspect complete traces with the following CPU command from the code directory.

```bash
"$SCRATCH/emc2/env/bin/python" - "$out" <<'PY'
import json, pathlib, sqlite3, sys
root = pathlib.Path(sys.argv[1])
with sqlite3.connect((root / "eval-0.sqlite").as_uri()+"?mode=ro", uri=True) as db:
    row = db.execute("SELECT body FROM episodes LIMIT 1").fetchone()
    print(json.dumps(json.loads(row[0]), indent=2))
PY
```

The SQLite columns are ds, q, p, body and checksum. Match ds and q to dataset and id in `splits.json`. All question text, passages, generated content and private paths stay in the run directory. Review data and model licenses before sharing any raw output. Use the [research plan](RESEARCH_PLAN.md) for interpretation and the submission checklist.
