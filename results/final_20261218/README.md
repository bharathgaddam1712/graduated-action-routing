# Final experiment results — 18 December 2026

Target paper: **When Fewer Large-Model Calls Cost More: Action-Format Sensitivity in ReAct Agent Routing**.

Both runs completed. The original strict-action evaluation covers 2,000 unique questions under four policies (8,000 episodes). The exploratory follow-up uses 600 of those questions (2,400 new episodes, including its 80 pilot episodes). The full collection includes 12,060 episode windows across all stages, 26.3365 combined GPU-hours and 6.84638 kWh gross device energy. The CPU audit reproduced both archived reports within floating-point tolerance. The v1 archive has complete verified mirrors and 143 matching SHA-256 checksums. The local v2 archive includes the two primary shard databases; its mirror was not supplied locally. Their row checksums, frozen identity, coverage, and first-token/entropy agreement with v1 passed.

## Full strict evaluation (1,000 questions per dataset)

| Dataset | Policy | EM | Mean latency (s) | Mean GPU J | Mean 8B action share |
|---|---|---:|---:|---:|---:|
| hotpotqa | Entropy | 20.3% | 5.94 | 1537 | 55.4% |
| hotpotqa | Query | 14.3% | 6.03 | 1445 | 40.3% |
| hotpotqa | K1 | 28.4% | 6.62 | 1746 | 73.0% |
| hotpotqa | Always 8B | 33.5% | 6.77 | 1772 | 100.0% |
| musique | Entropy | 6.3% | 9.98 | 2596 | 64.7% |
| musique | Query | 13.5% | 10.01 | 2595 | 92.6% |
| musique | K1 | 7.9% | 11.30 | 2960 | 80.2% |
| musique | Always 8B | 14.7% | 10.31 | 2700 | 100.0% |

## Matched action-format sensitivity (300 per dataset)

| Dataset | Policy | EM strict → first | Latency s strict → first | Energy J strict → first | Invalid first action strict → first |
|---|---|---:|---:|---:|---:|
| hotpotqa | Entropy | 16.0% → 22.0% | 6.10 → 3.58 | 1586 → 960 | 43.3% → 0.0% |
| hotpotqa | Query | 13.7% → 14.3% | 6.25 → 3.71 | 1485 → 945 | 28.0% → 0.0% |
| hotpotqa | K1 | 22.0% → 33.3% | 6.64 → 4.78 | 1764 → 1311 | 43.3% → 0.0% |
| hotpotqa | Always 8B | 30.7% → 30.3% | 6.91 → 5.95 | 1799 → 1589 | 1.7% → 0.0% |
| musique | Entropy | 8.3% → 11.0% | 9.72 → 5.61 | 2541 → 1512 | 61.7% → 0.0% |
| musique | Query | 13.0% → 14.7% | 9.91 → 7.34 | 2574 → 1955 | 8.0% → 1.0% |
| musique | K1 | 9.7% → 13.0% | 10.83 → 6.76 | 2850 → 1844 | 61.7% → 0.0% |
| musique | Always 8B | 14.3% → 16.0% | 10.19 → 7.66 | 2670 → 2048 | 1.7% → 1.0% |

## Findings and interpretation

- In the full strict MuSiQue run, K1 used 19.8 percentage points less 8B action share yet took 9.6% longer and used 9.6% more device energy than always-8B. Generated tokens increased 17.0% despite fewer total actions. On the matched subset, the K1-minus-8B latency gap shifts from +0.63 s to −0.90 s and energy gap from +180 J to −205 J. The exploratory paired change in those contrasts is −1.54 s (95% percentile bootstrap CI −2.41 to −0.67) and −385 J (−605 to −165). Session variation remains a possible confound.
- HotpotQA K1 EM rose from 22.0% to 33.3% (+11.3 pp, 95% CI +6.7 to +16.0, Holm-adjusted exact McNemar p=2.71e−5). Its observed EM exceeded first-action always-8B by 3 pp, with a paired interval spanning zero. Entropy EM improved by 6 pp, with adjusted p=0.0554. No other format-change EM comparison survived Holm correction across eight comparisons.
- Every policy/dataset had lower mean time and device energy after first-action stopping, with paired intervals below zero. First-action invalid rates fell to 0% for all but MuSiQue query and always-8B (1%). This intervention combines stopping and acceptance semantics. It uses previously evaluated questions and a subsequent run session; timing differences include potential between-session effects.
- Early draft abandonment in the calibration set reduced mean latency 38.2%/35.3% (HotpotQA/MuSiQue) and recorded device energy 34.0%/32.1%, with identical executed responses on all 300 calibration questions. This checks an implementation effect only on calibration.
- Full strict entropy versus query accuracy differed by +6.0 pp on HotpotQA and −7.2 pp on MuSiQue. Query/entropy mean call-time ratios were 1.016 and 1.003; neither full paired interval fit inside [0.95, 1.05]. HotpotQA calibration target was unreachable. First-action thresholds are inherited from v1 and costs were not recalibrated.
- Support-prefix exposure improved on the matched sample, e.g. MuSiQue K1 from 37.5% to 67.7% mean annotated supporting-passage fraction. Exposure means a positive-length passage prefix was returned at least once. It does not verify that the supporting sentence was visible or understood.
- The two GPU devices retained different timing/power characteristics. v2 has 2,400 boundary samples per GPU, no nonzero sampled throttle masks and an 87°C boundary maximum on both. Periodic sampling reached 88°C on both. Temperature and performance snapshots do not establish continuous absence of throttling.

## Completion diagnostic in the long paper

The matched MuSiQue K1 first-step invalid rate fell from 61.7% to zero. Unanswered episodes increased from 103 to 156 of 300 (+17.7 percentage points, pointwise paired 95% bootstrap interval +11.0 to +24.3). On matched HotpotQA, K1 gained 44 exact matches and lost 10 while the unanswered rate rose from 17.0% to 28.3%. These descriptive results use the existing [matched summaries](v2_summary.csv) and [paired changes](v2_paired_changes.csv). They do not identify which individual searches caused an episode to run out of steps.

Regenerate the paper assets with `python scripts/plot_final_results.py` and `python scripts/plot_protocol_diagnostics.py` from the repository root. The second script builds the completion figure, cost table and paired appendix table.

## AI-assisted failure audit (19 December)

The frozen sample covers 50 questions and 70 strict entropy/query failures. Four agents independently assigned primary labels (two per dataset). A fifth adjudicated one disagreement and reviewed potential scoring discrepancies.

| Primary label | Count |
|---|---:|
| Action format | 24 |
| Retrieval | 17 |
| Reasoning | 8 |
| Premature finish | 2 |
| Budget/repetition | 0 |
| Potential scoring discrepancy | 17 |
| Unclear | 2 |

Before adjudication, 69/70 labels agreed (98.6%, Cohen's kappa 0.981). All reviewers shared the same underlying model, and agreement is AI consistency rather than human inter-annotator reliability. Objective trace checks found 50/70 failures included a rejected response with a recognizable complete action, and 51/70 lacked returned text from at least one supporting passage. The fifth review identified 15 clear-equivalent and two qualified scoring candidates. Canonical EM is unchanged. Secondary normalized token-overlap F1 preserves the strict entropy/query dataset reversal. Matched HotpotQA K1 F1 rises from 35.0% to 45.4% (+10.4 pp with pointwise paired 95% CI +5.5 to +15.2).

See [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) for the rubric, limitations and generated files.

## Scope and next steps

The main contribution is the sensitivity of routing comparisons to the action execution protocol, supported by paired accuracy, time and energy data. Several earlier works already address action deferral, first-token routing and efficiency per successful task. Avoid priority claims or general equivalence claims. Use the 2,000-question v1 study as the main result and the 600-question v2 as post-hoc sensitivity. No further GPU work is currently scheduled. The five-agent failure audit and lexical scoring sensitivity are complete. Human validation of the AI annotations, final citation audit, author approval and submission remain outstanding.

## Files

- v1_*.csv and v2_*.csv preserve aggregate report exports.
- support_exposure.csv, per_correct_intervals.csv, gpu_stage_totals.csv, k1_format_interaction.csv are reproducible CPU-only secondary analyses. The last table uses a paired difference-in-differences over question IDs; it is exploratory and its intervals are pointwise.
- Reproduce with scripts/analyze_final_results.py using both local archives. The original raw results include question IDs and full traces and should be retained privately.
