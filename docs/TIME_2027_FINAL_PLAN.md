# TIME 2027 final research and submission plan

Updated 19 December 2026. Target [TIME @ ACM WWW 2027](https://time.griffith.edu.au/workshop/time2027/submission/). Internal submission date 28 December. Official deadline 4 January 2027 AoE. Accepted papers are slated for ACM WWW Companion Proceedings, subject to camera-ready and publication requirements. Use a single anonymous ACM submission. The 8-content-page format gives space for the matched sensitivity analysis; the short format limits the entire paper to four pages.

**Working title** — When Fewer Large-Model Calls Cost More: Action-Format Sensitivity in ReAct Agent Routing

## Status

- [x] Four-policy strict evaluation, 8,000 episodes, 2,000 questions.
- [x] Early versus full-draft calibration, pilot and online query verification.
- [x] First-action follow-up, 2,400 additional episodes on 600 reused questions.
- [x] Verify archived v1 checksums, mirrors, split and run identity and v2 primary checkpoint integrity, source hash and pairing.
- [x] Rebuild reports from both raw archives.
- [x] CPU analysis of supporting-passage prefix exposure, energy and latency per correct answer and K1 relative-efficiency interaction.
- [x] Aggregate results and initial anonymous ACM manuscript with main tables.
- [ ] Confirm independent durable backup of v2 and its mirror.
- [x] Complete AI-assisted frozen 50-question failure audit (70 failures), two reviewers per dataset, fifth-reader adjudication and scoring checks.
- [x] Compute full and matched lexical F1 sensitivity and paired intervals.
- [ ] Human spot-check AI annotations before submission.
- [x] Review closest work and check references, matched results and uncertainty with AI assistance.
- [ ] Human verification of final claims and sources.
- [x] Confirm TIME disclosure requirements and include AI assistance statement.
- [ ] Authors confirm disclosure and any other tools used.
- [x] Verify anonymous review PDF, two figures, five tables, page limits and clean ZIP compilation. Main text ends on page 7 of 8.
- [x] Complete [five-agent editorial review](TIME_2027_REVIEW.md) and revised long paper.
- [ ] Confirm all OpenReview profiles, author order, team sign-off and final portal requirements.
- [ ] Submit the single anonymous PDF with approval.

No further GPU experiment is scheduled. The revised paper focuses on the evaluation sensitivity supported by paired results. Use the [final results report](../results/final_20261218/README.md) as the numerical source. Preserve the original experimental protocol in emc2/RESEARCH_PLAN.md for provenance.

## Interpretation rules

- The full strict study provides the main comparison. The first-action follow-up is a post-hoc, matched sensitivity analysis, with 300 previously evaluated questions per dataset and unchanged thresholds.
- Describe the strict action parser and the combined first-action acceptance and stopping intervention. Avoid general claims of causation or matched costs. The between-session timing and GPU differences are limitations.
- Report the MuSiQue reversal on the matched subset, including the exploratory paired change of contrasts and interval. The strict subset estimate alone spans zero. The full strict study establishes the original positive latency and energy gap.
- Explain that K1 HotpotQA's +11.3 pp EM improvement survived Holm correction across eight intervention tests. Other changes in EM did not. The observed +3 pp K1 advantage over 8B in first-action HotpotQA has an interval spanning zero.
- Use the calibration-only early rejection comparison with 300 identical executed trajectories. Existing first-token and energy-aware routing literature limits algorithmic novelty.
- Report recorded GPU energy, including failures in per-correct-answer metrics. Keep device measurements distinct from wall-plug energy and API cost.
- Supporting-passage prefix exposure is a diagnostic, with no inference of full sentence visibility or causality.

## Team schedule

| Date | Work |
|---|---|
| Dec 18–20 | Validate tables, additional CPU statistics, hardware notes and evidence retrieval |
| Dec 21–22 | Human spot-check of AI annotations; literature lead checks newest related work and citations |
| Dec 23–24 | Team check of integrated manuscript and figures against source reports |
| Dec 25–26 | Mock review by five team members |
| Dec 27 | Revision, anonymization, disclosures, author approvals and metadata |
| Dec 28 | Submit via [OpenReview](https://openreview.net/group?id=ACM.org/TheWebConf/2027/Workshop/TIME) |

The previous EMC² deadline and PAgE manuscript are historical plans. No acceptance estimate is asserted.
