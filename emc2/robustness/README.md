# First-action sensitivity experiment

This follow-up to emc2-v1 checks how often the strict parser rejected an otherwise usable command and how acting on the first command changes the subsequent trajectory. It is an exploratory analysis proposed after reviewing the original results. Keep the original 8,000 episodes as the main experiment.

## Run on the original two-GPU host

Use the same private scratch directory, Python environment, models, driver and physical GPUs 0 and 1. Leave the original results and mirror folders intact. The follow-up has its own output, mirror and logs. It reuses the installed environment and cached models offline. No retraining or downloads of model weights are needed. Reserve both cards exclusively and plan for about 3–5 hours, subject to the pilot.

From a terminal inside a persistent allocation or tmux session, use a fresh source directory.

```bash
export SCRATCH="/scratch/$USER"
mkdir -p "$SCRATCH/emc2/format-code"
cd "$SCRATCH/emc2/format-code"
base=https://raw.githubusercontent.com/bharathgaddam1712/graduated-action-routing/master/downloads
curl -fL --retry 3 "$base/first-action-v2.zip" -o first-action-v2.zip
curl -fL --retry 3 "$base/first-action-v2.zip.sha256" -o first-action-v2.zip.sha256
sha256sum -c first-action-v2.zip.sha256 && unzip -n first-action-v2.zip
cd emc2/robustness
bash run.sh check && bash run.sh pilot
cat "$SCRATCH/emc2/results/first-action-v2/pilot.json"
```

The launcher verifies the v1 manifest, source and split hashes, calibration settings, original evaluation rows on both replicas, device identities, free memory, disk and software versions. The 80-episode pilot uses the first 40 scheduled episodes per GPU and is included in the final 2,400. It checks the initial token and entropy against the archived counterpart and requires working action stops. Inspect the pilot timing and telemetry. Keep the protocol fixed.

```bash
bash run.sh full
bash run.sh status
cat "$SCRATCH/emc2/results/first-action-v2/report/COMPLETE.json"
```

Use the commands from **emc2/robustness**, since the parent directory contains the original v1 launcher. For a requested stop, touch "$SCRATCH/emc2/results/first-action-v2/STOP" in another shell. Wait for both workers to exit and inspect the logs in "$SCRATCH/emc2/logs". After resolving interruptions use `bash run.sh resume`. If the pilot had not finished, resume completes that pilot, then run full. Each completed episode is stored in two SQLite copies. Archive results to an independent volume after the writers stop. Regenerate the paired analysis with `bash run.sh report` on CPU.

## Design

Use a deterministic SHA-256 ordering of source question IDs with a fixed format-v2 label within each dataset and original worker. Select 150 questions per device per dataset. All four original policies run on each question, with the same models, prompt, greedy decoding, retrieval, scoring, and original query thresholds. Each question remains on its original GPU. The new implementation stops as soon as the generated response contains its first complete single-line, nonempty bracketed Search or Finish command with an Action label. It ignores any following text in the closing token and skips malformed commands. A rejected entropy candidate still stops at one token. The accepted action now changes subsequent search observations and prompts.

The primary sensitivity measures are change in first-action invalid rate and exact match for each policy on the same questions. The original query calibration was unreachable for HotpotQA. Do not claim equal cost. Differences in timing include stopping-check overhead and between-session variation. This is a joint test of parsing and termination. It does not isolate their separate effects or establish out-of-sample generalization.

## Report

- summary.csv and per_device.csv compare each mode on the selected IDs only. Invalid counts are per episode. First and any invalid columns are proportions.
- paired_changes.csv gives first-action minus strict differences with paired bootstrap intervals. policy_contrasts.csv compares entropy with query and K1 with always-large within each mode. The two tables use separate Holm corrections on exact McNemar EM tests. Treat all follow-up tests as exploratory.
- episodes.csv contains per-question metrics. telemetry.csv records Unix time, temperature in degrees Celsius, SM and memory clocks in MHz, instantaneous power in mW, GPU utilization and the NVML throttle mask immediately before and after each new episode. Unsupported readings are blank. Samples cannot establish continuous extrema. Retain gross device energy from counter deltas for energy comparisons.
- COMPLETE.json must show 600 questions, 2,400 new episodes and mock false. Report the paired subset separately from the original full study. The 80 pilot episodes are already counted.

No saved model outputs, private manifests, raw IDs, accounts or device UUIDs are distributed in the release. The matching v1 experiment directories are required inputs.
