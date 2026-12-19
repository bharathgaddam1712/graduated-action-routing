# AI-assisted failure audit — 19 December 2026

## Sampling and procedure

The frozen v1 sample contains 25 questions per dataset. Fifteen per dataset are discordant entropy/query outcomes and ten per dataset have both policies wrong. Only canonical-EM failures enter the qualitative audit: 70 failed trajectories total, 35 per dataset (36 entropy and 34 query). This stratified sample is descriptive and does not estimate population failure proportions. No outcome-based replacement of questions was performed.

Four separate Codex agents using the same inherited model reviewed the executed responses, parsed actions, actual clipped observations, annotated full supporting passages, canonical answers and aliases. Two reviewed HotpotQA independently and two reviewed MuSiQue independently. Review packets did not name the policies. Reviewers each assigned one primary label with a step reference and short evidence note. They distinguished actual OBS entries from model-generated text and considered prior recovery. The policy-to-episode mapping follows the original audit_sample.csv order. Episode labels Q01–Q50 use suffix A for entropy and B for query. Raw review notes and ID mapping are retained in the local failure_analysis_private folder.

| Label | Operational definition |
|---|---|
| FORMAT | Action rejection demonstrably disrupts a needed search or finish, or repeated rejections dominate the trajectory |
| RETRIEVAL | Relevant evidence is missing or clipped after substantial search attempts |
| REASONING | The relevant evidence is visible but the final inference or answer is incorrect |
| PREMATURE | An unsupported finish occurs before substantial retrieval despite remaining steps |
| BUDGET | Step exhaustion or repeated search without a more specific primary diagnosis |
| SCORING | Potentially equivalent answer or listed alias receives canonical EM zero |
| UNCLEAR | No sufficiently supported primary mechanism |

A fifth agent read the single disagreeing case and separately challenged all 17 scoring candidates. It resolved the disagreement in favor of FORMAT, based on a bundled multi-action initial response that was rejected before a premature unsupported finish. It assessed 15 scoring candidates as clear answer equivalents and two as qualified because additional claims were contradictory or unsupported. We retain all original canonical EM values, including the 17 candidates. The semantic judgments are qualitative and require human validation before treating them as alternative correctness labels.

## Primary labels

| Primary label | HotpotQA (35) | MuSiQue (35) | Total (70) |
|---|---:|---:|---:|
| Action formatting | 12 | 12 | 24 |
| Retrieval | 6 | 11 | 17 |
| Reasoning | 5 | 3 | 8 |
| Premature finish | 2 | 0 | 2 |
| Budget / repetition | 0 | 0 | 0 |
| Potential scoring discrepancy | 9 | 8 | 17 |
| Unclear | 1 | 1 | 2 |

Agreement before adjudication was 35/35 on HotpotQA and 34/35 on MuSiQue, 69/70 overall (98.6%, Cohen's kappa 0.981). The reviewers use the same model family and rubric. Agreement reflects their consistency on this sample. Shared systematic errors remain possible and the labels are AI-assisted research annotations. No human inter-annotator agreement or human validation is claimed. Reviewers were not assigned random policies, and case content can reveal model style.

## Objective trace checks

Independent code inspecting the raw databases found 53/70 failures with any rejected action, 29/70 with an invalid first action, 50/70 with at least one rejected response containing a complete bracketed action, 26/70 unfinished, 7/70 with repeated identical normalized search strings, and 51/70 with at least one annotated supporting passage never exposed even as a prefix. Two canonical failures were already recognized by the alias EM scorer. Counts overlap. The objective indicators check observable trace properties; they do not assign a causal explanation to each failed episode.

The 17 potential scoring mismatches include 15 clear-equivalent and two qualified cases under the fifth agent's assessment. This motivated a separate lexical scoring sensitivity on the full strict run and matched follow-up. The analysis computes multiset overlap F1 on the same normalized strings as canonical EM, and maximum F1 over the canonical answer and listed aliases. Empty outputs receive zero. This is a secondary token-overlap metric, with no claim of semantic verification or official dataset scoring equivalence. Canonical EM and the original hypothesis tests are unchanged.

The full strict token F1 retains the entropy/query direction reversal (31.7% versus 22.6% on HotpotQA, 11.7% versus 20.9% on MuSiQue). On the matched HotpotQA K1 subset, canonical token F1 rises from 35.0% to 45.4% (+10.4 percentage points, pointwise paired 95% bootstrap CI +5.5 to +15.2). The first-action K1 MuSiQue lexical F1 also rises (+4.4 pp, CI +0.2 to +8.6). These are exploratory measures without a new multiple-testing claim. The primary EM findings remain the main results.

## Reproduction

- scripts/analyze_failure_sample.py takes the v1 archive and reproduces objective diagnostics on the frozen sample.
- scripts/summarize_failure_labels.py verifies two complete annotation sets and adjudication coverage, then computes counts and Cohen's kappa.
- scripts/scoring_sensitivity.py computes lexical F1 on all saved predictions and paired first-minus-strict intervals.
- failure_labels.csv stores the anonymous category and step labels. failure_scoring_review.csv stores the separate fifth-reader assessment. The aggregate CSVs provide the paper's denominators. Full explanations are local because they quote dataset-derived evidence.

Human confirmation of sampled classifications is a remaining quality check. This aid supports qualitative interpretation and does not replace the paired main experiment or establish causality.
