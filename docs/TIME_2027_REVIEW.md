# TIME 2027 long paper | Internal review, 19 December 2026

Five AI agents reviewed the initial draft by specialty. The lead editor integrated the changes. This exercise used no external reviewers and confers no venue endorsement. It is separate from the five AI agents used for trace annotation.

| Review perspective | Objection | Revision |
|---|---|---|
| Novelty and literature | First-token gating and deferral already have precedents. | Ground the contribution in how execution changes policy comparisons. Compare the original ReAct implementation, interface variation, step routing, live evaluation and energy-aware work. |
| Statistics | Nominally close costs could be mistaken for equivalence. The subset could be confused with an independent replication. | Report the failed parity criterion, all comparison families, discordant pairs, pointwise uncertainty and the interaction with its sign defined. The statistical reader checked 20 EM tests. |
| Systems | Hardware attribution, rejected drafts and timing boundaries were unclear. | Specify counter windows, batching, schedules, checkpoints, prompt construction, limits, frozen thresholds and per-device checks. Distinguish episode and call times. |
| Failure analysis | Same-model agreement can overstate validation. Selected failures do not represent all attempts. | Identify selection, adjudication, rubric and evidence clipping. Show an anonymized example of an answer never submitted. Keep original scoring. |
| Venue and presentation | Sample ACM conference header, incomplete disclosure, vague contribution and count/share ambiguity. | Apply anonymous ACM review settings, identify AI assistance, distinguish raw calls and per-question action shares and connect findings to fixed-collection search. |

## Additional editorial checks

- Compare the matched unanswered rates with first-step invalidity and EM. K1 on MuSiQue leaves 103 of 300 unanswered under strict handling and 156 under first-action handling. This is an exploratory diagnostic.
- Regenerate tables and figures from the frozen aggregate CSVs. No GPU outcome, threshold, label or scoring rule changed.
- Keep the project repository and working ZIP out of the anonymous review PDF. Public copies of the manuscript can still be discoverable by title.

## Author decisions before submission

- Independently check the claims and sources, especially recent preprints. Spot-check the private traces and judgments. Describe any additional human validation only after it happens.
- Confirm all AI tools and their roles, author order, contributions, licenses, originality and lack of conflicting submissions. Complete every OpenReview profile before the deadline.
- Check the single PDF after any edits. Confirm [TIME instructions](https://time.griffith.edu.au/workshop/time2027/submission/) and [OpenReview fields](https://openreview.net/group?id=ACM.org/TheWebConf/2027/Workshop/TIME). Submit only with author approval.
