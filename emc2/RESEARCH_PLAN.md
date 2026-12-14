# Do Fewer Large-Model Actions Make ReAct Agents Faster?

**Working subtitle** · A paired study of routing overhead in multi-hop question answering

Target a four-page short paper at the [EMC² workshop at AAAI 2027](https://www.emc2-ai.org/aaai-27). The [EasyChair call](https://easychair.org/cfp/emc2-12) allows four or eight pages excluding references and describes optional proceedings archiving. Use the AAAI author kit, check current review and duplicate submission rules, and submit through [EasyChair](https://easychair.org/conferences/?conf=emc212). Use the earlier [organizer deadline](https://www.emc2-ai.org/submission) of December 25, 2026 at 23:59 PST, December 26 at 13:29 IST. Target December 23 IST. Submission and publication remain separate decisions.

## What this study can add

A low fraction of executed 8B actions can coexist with extra draft work or longer trajectories. Test whether these effects change the measured ranking of routing policies. Decompose latency into model calls, rejected drafts and remaining episode work. Re-run the same threshold decision on calibration questions with full and early-terminated drafts, requiring identical executed responses. This isolates implementation overhead while holding observed actions constant. Compare actual online policies separately on held-out questions. All outcomes, including a null result or a degenerate gate, remain reportable.

| Prior work | What it already addresses | What we will test here |
| --- | --- | --- |
| [GlimpRouter](https://arxiv.org/abs/2601.05110) | First-token uncertainty for routing reasoning steps | How often a ReAct response opens with a common formatting token and whether the gate behaves like a position rule |
| [ReDAct](https://arxiv.org/abs/2604.07036) and [TSDS](https://arxiv.org/abs/2607.26865) | Uncertainty-driven action deferral, including multi-hop QA in TSDS | Hardware timing of early rejection versus full drafts with a fixed decision rule |
| [StepGate](https://arxiv.org/abs/2610.07816) and [TwinRouterBench](https://arxiv.org/abs/2605.18859) | Step handoff and evaluation of live agent routing | How an initial decision compares with repeated decisions on paired questions under calibrated call time |
| [Measured Joules, Learned Routes](https://arxiv.org/abs/2609.23085) and [When Is Smaller Greener?](https://arxiv.org/abs/2610.19345) | Measured energy-aware routing and resources per success | Whether device energy, time per correct answer, and executed model share tell a consistent story in these trajectories |

This is a targeted comparison of nearby work. Avoid priority claims, general efficiency guarantees, safety claims and borrowed benchmark numbers. The first token is the opening of the whole response, often a thought prefix. Action-token perplexity, learned routers, always-small and throughput under concurrent serving are outside this four-policy test. State these limitations. The previous PAgE draft and logs are exploratory. The old parser, model calls and questions differ.

## Freeze before evaluation

- Use the two pinned validation sources and seed in `data.py`. The historical logs used positional IDs. The first 300 HotpotQA and 200 MuSiQue gold answers matched the old order in all 500 positions. Exclude those prefixes and their case/space-normalized questions. Identity across exports cannot be independently proved from positional IDs alone. Sample 20 pilot, 150 calibration and 1,000 evaluation questions per dataset without replacement. Check IDs and normalized text across all splits.
- Each episode gets its own BM25 index over the supplied distractor paragraphs. Use the two best passages, at most 500 observation characters total, deterministic ties and up to eight actions. A zero-score search can return the first passages. Only one complete terminal bracketed Action line is accepted. Invalid attempts consume a step. Never include gold or support labels as prompt fields.
- Qwen2.5-1.5B-Instruct and Llama-3.1-8B-Instruct run in FP16 with model-specific chat templates, greedy decoding, a 2,048-token prompt and a 256-token output cap. Drop complete oldest turns on overflow. Keep the question and controls. Use batch size one and warm up both resident models per physical GPU. Alternate datasets and rotate policy order. All policies for one question run on one device.

| Evaluation policy | Decision and billable work in the timing measurement |
| --- | --- |
| entropy_2.0 | On each action compute small-model first-token FP32 entropy in nats. If strictly above 2.0, stop the draft at one generated token and regenerate from the same history with 8B. Otherwise continue the same cached generation. |
| query | Make the same decision only at the initial action using the calibrated dataset cutoff. Commit to that model. Both branches pay for the first token. |
| step_1 | One direct small action, then direct 8B calls if still active. |
| always_large | One direct 8B generation per step. |

During pilot only, query uses 2.0. On each calibration question measure entropy_2.0, the full-draft implementation of that rule, and both forced branches of query. Enumerate observed first-entropy cutoffs and the all-large endpoint, keeping ties together. Minimize distance to entropy_2.0 mean synchronized call seconds, breaking ties by lower cost then lower cutoff. Verify the selected query route online once and freeze it. No calibration accuracy enters selection. If the target is unreachable, retain the closest operating point and disclose the gap. The full-draft comparison is calibration-only. It adds no held-out policy.

## Analysis and claim rules

1. Primary comparison is entropy_2.0 minus query, separately for each dataset. Secondary comparison is step_1 minus always_large. Report canonical normalized exact match (EM), Wilson 95% intervals, wins and losses. An unfinished episode is incorrect. Include alias EM as sensitivity. These are answer-only measures.
2. Resample paired question IDs 10,000 times within dataset for percentile intervals on mean differences and call-time ratios. Report two-sided exact McNemar tests with Holm correction across four EM tests. A nonsignificant difference cannot establish equivalence. Only label call time comparable under the prespecified band when the entire 95% interval for query / action lies within [0.95, 1.05]. Otherwise report the observed trade-off. Timing intervals capture question variation conditional on this run.
3. Show mean, median, p95 episode time, input/output tokens, mean per-question fraction of executed 8B actions, discarded seconds, calls, step count, peak allocated GPU memory and per-device sensitivity. Report all six rank comparisons per dataset as descriptive. Use the paired contrasts for uncertainty. Show active episode counts with position diagnostics. A common first token alone cannot prove that entropy lacks information.
4. Use GPU joules only when both devices expose advancing [NVML cumulative energy counters](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html). Integrate over individual episode boundaries, including idle work inside those windows. This is gross device energy. Host CPU, other devices, model loading and checkpoint writes are excluded. Counters have finite resolution. Require exclusive allocation. Energy per correct answer equals total joules across all attempts divided by the number correct, undefined at zero successes. Include failures in time per correct answer as well. Parameter billions times tokens is a rough proxy. Avoid claims about measured FLOPs, dollars or whole-server energy.
5. Have two people independently inspect the frozen sample of up to 15 discordant and 10 shared-wrong action/query pairs per dataset. Check retrieval exposure, clipping, malformed actions, early finish and reasoning failures from the saved calls and passages. Adjudicate differences. Keep annotated copies outside the regenerable report. Give denominators and state that this sample is stratified.
6. Check the calibration replay and reported overhead even if the gate rarely fires. If actions diverge, investigate before proceeding. If no escalation occurs, report the lack of opportunities for early rejection. Avoid attributing small run-to-run fluctuations to the optimization.

## Five-person delivery plan

| Owner | Deliverable |
| --- | --- |
| Experiment lead | Reserve two exclusive GPUs, run preflight, pilot and full collection, archive both copies and logs |
| Analyst | Recompute the main results, audit raw rows, compare both devices and check uncertainty |
| Two reviewers | Independently label the sampled failures, reconcile labels and verify related-work claims |
| Lead author | Integrate the title, method, one main table and one uncertainty plot, limitations and submission metadata |

Schedule setup and pilot on December 14–15, reserve December 16–19 for collection and recovery, December 20–21 for statistics and review, December 22 for team writing and December 23 for final PDF and submission checks. Adjust to the pilot estimate and access approval. Check the review policy before linking this identifiable repository. Confirm the archiving choice, author consent, data and model terms, and any required AI-use disclosure. Do not submit placeholder or mock results.
