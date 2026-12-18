# Do Fewer Large-Model Actions Make ReAct Agents Faster?

A paired study of routing overhead in multi-hop question answering, targeting the [EMC² workshop at AAAI 2027](https://www.emc2-ai.org/aaai-27). The original four-policy GPU evaluation is complete. The follow-up tests how stopping at the first valid action changes results on the same questions.

**Next experiment** · [Run the paired sensitivity study](emc2/robustness/README.md) · [Download first-action-v2.zip](downloads/first-action-v2.zip) · [SHA-256](downloads/first-action-v2.zip.sha256)

Use the follow-up launcher inside `emc2/robustness/` with the existing v1 results and model cache. The original study is preserved below.

[Two-GPU runbook](emc2/README.md) · [Research plan](emc2/RESEARCH_PLAN.md) · [Standalone ZIP](downloads/emc2.zip) · [SHA-256](downloads/emc2.zip.sha256)

## Original experiment

Use **emc2/** for the new run. It evaluates an action entropy gate, a calibrated initial-action query gate, a fixed one-small-action schedule and direct 8B inference on 1,000 HotpotQA and 1,000 answerable MuSiQue questions. The system records rejected drafts, synchronized model-call time, end-to-end latency, tokens and device energy where available. A separate calibration comparison checks whether stopping rejected drafts after one token changes executed responses. All four evaluation policies use the same questions and environment. No model fine-tuning is required.

On a reserved two-GPU Linux host with Python 3.11, approved Llama access and private scratch space, follow the [runbook](emc2/README.md) from the repository root.

```bash
cd emc2
export SCRATCH="/scratch/$USER" GPUS=0,1 RUN_ID=emc2-v1
bash run.sh setup
bash run.sh login
bash run.sh check
bash run.sh pilot
cat "$SCRATCH/emc2/results/$RUN_ID/pilot.json"
# After reviewing the pilot
bash run.sh full
```

The launcher freezes calibration before evaluating 8,000 episodes. Completed episodes are mirrored on scratch. The report checks full shard coverage and includes Wilson intervals, paired bootstrap comparisons, exact McNemar tests and Holm adjustment. See the runbook for backup, recovery and the interpretation of missing energy data.

## Earlier experiments

The [PAgE pipeline](page2027_confirmatory/README.md), [previous ZIP](downloads/page2027_confirmatory.zip), [historical metrics](docs/METRICS.md), [reproducibility notes](docs/REPRODUCIBILITY.md) and draft manuscript describe earlier protocols. Keep these separate from EMC² measurements.

## Repository Layout

```text
emc2/                       Current four-policy experiment, tests and runbook
page2027_confirmatory/       Earlier 19-setting experiment pipeline
  confirmatory/             Data, routing, inference, persistence, and reporting
  scripts/                  Step6 GPU experiments and step7 CPU statistics
  tests/                    Unit and mock end-to-end integration tests
  run_server.py             Single/dual-GPU orchestration
  setup.sh                  Pinned Linux GPU environment setup
  requirements*.txt         GPU runtime and CPU analysis dependencies
docs/                       Protocol, metrics, and contributor guidance
downloads/                  Independent server ZIP
paper/overleaf_page2027/    Audited LaTeX draft, bibliography, figures, audit notes
results/exploratory/         Historical merged results and fitted-router artifacts
src/                        Historical exploratory agent implementation
scripts/                    Historical step0-step5 server scripts
notebooks/                  Historical Kaggle notebooks and runbook
.github/workflows/          CPU verification in GitHub Actions
```

The latest manuscript entry point is
[`paper/overleaf_page2027/main.tex`](paper/overleaf_page2027/main.tex).
Its numerical results and figures currently describe the exploratory study.
Replace those claims with verified confirmatory results after the server run.

## Verify the release

```bash
python3.11 scripts/package_emc2.py --check
cd emc2
python3.11 -m unittest discover -s tests -v
```

Run tests in an environment with the dependencies in emc2/requirements.txt. The tiny random-weight test also requires PyTorch. The mock workflow tests accounting, split isolation, both workers, calibration, checkpoint repair and reporting. No mock number is a scientific result.

## Paper and Reuse

The draft is not an accepted-publication record. Citation metadata will be
added when a stable preprint or publication identifier is available.
Third-party datasets and model checkpoints retain their own licenses and
access requirements. A project-wide code license has not yet been specified;
contact the repository owner before redistributing the code.
