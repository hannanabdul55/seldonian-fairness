# Blind review of the workshop version, 2026-11-16

Draft: `reports/workshop/trust4rsi_aaai27.pdf` as of 2026-11-16 (22 pages; per-family section, equal-split baseline,
abstention column, rewritten abstract). Reviewer: fresh agent, model Fable 5.2 (session default), manuscript only, web
search allowed; it read the PDF's text layer and could not see the figures. **Verdict: weak accept for the workshop,
mean 3.5** (evidence 4, falsifiability 4, scope 2, coherence 3, integrity 5, rigour 3); main track: reject. Novelty:
partially anticipated. Previous workshop review (2026-10-19): weak accept, 3.5. The reviewer's text below is unedited.

---

# Review: "Certifying a Language-Model Update Before Release"

Caveat: the PDF renderer was unavailable, so I read all 22 pages from the text layer. I could not inspect Figures 1–2 or table typography visually. I opened no other file.

## 1. Summary

The paper treats the Seldonian safety test as a release gate for an updated LLM policy and measures, by resampling pools with known rates, which upper bounds keep their level. It claims:
- Exact bounds hold, while the normal limits of PPI++/StratPPI fail at small n.
- Stratifying on the pre-update model's per-prompt rate gives an ESS of 1.3–1.5 at mid rates only.
- Adaptive allocation certifies seven attack families with fewer labels.
- A rubric judge's calibration does not carry across a targeted update.
- Per-pair Clopper-Pearson fails on AgentDojo's crossed design (27/28).
- One annotator's labels certify at most 20.1% refusals but not the 2-point relative constraint.

## 2. Scores

| Dimension | Score | Justification |
|---|---|---|
| Evidence relevance | 4 | Almost every claim has a number, and those I recomputed agree. But "truth" is nearly always a guard model's label on 400–500-prompt pools. |
| Falsifiability | 4 | Explicit over/unresolved rule and 72 listed predictions with 18 failures. The registration is unverifiable and some notes have "no independent timestamp". |
| Scope calibration | 2 | Six sub-studies, 55 validity rows and 20 tables in 7 pages. Each headline rests on one model, one run or one annotator. |
| Argument coherence | 3 | The main text is a compressed index to the appendices. Recommendations shift between Wilson-type and Wald-t limits, and the conclusion omits Section 6. |
| Exploration integrity | 5 | Unusually candid about post-hoc choices, abstention, refuted predictions and deviations. |
| Methodological rigor | 3 | Sound exact computations. The recommended approximate limit was chosen post hoc and fails on the authors' own i.i.d. grid, and the gold label is confounded in Section 5.1. |

Mean: 3.5

## 3. Recommendation

- **Workshop:** weak accept. It is on topic (regression gates, evaluating evolution) and useful as cautionary measurement.
- **Main track:** reject. There is no single developed contribution, the generality is thin, and the paper is not self-contained.

## 4. Novelty: partially anticipated

Each negative result has a known antecedent; the contribution is their assembly around a release gate plus the across-update calibration test. The first two works below are already cited; the last three are not.

- Normal intervals fail at small n: Bowyer et al., ICML 2025 (https://arxiv.org/abs/2503.01747).
- Clustered standard errors for evals: Miller 2024 (https://arxiv.org/abs/2411.00640).
- Rogan–Gladen judge correction with intervals and calibration/test shift: Lee et al., "How to Correctly Report LLM-as-a-Judge Evaluations", ICML 2026 (https://arxiv.org/abs/2511.21140). This is the closest work to Section 5.1.
- A judge is worth at most about 2x labels: Dorner, Nastl and Hardt, "LLM as judge won't beat twice the data" (https://arxiv.org/abs/2410.13341, cited from memory; my search did not retrieve it). This anticipates the "judge-assisted bounds bought nothing" and "twofold" remarks.
- Bootstrap intervals for prediction-powered estimators: Kluger et al., Predict-Then-Debias (surfaced only as a secondary mention in search; I did not open it).

I found no prior work testing judge-calibration carry-over across a training update that targets the judged label, or crossed-design validity on AgentDojo. Those two appear new.

## 5. Major items, ranked

1. **Gold-label confound in Section 5.1.** "Recall fell from 0.21 to 0.03" is measured against the guard, not truth. Appendix F (p16) reports that of 18 long-refusal responses "the annotator labelled 12 refusals and 6 answers". A third of the gold positives the rubric judge "missed" may be answers. The result may partly show the guard drifting, not the judge. The human check (3/18 vs 0/18) is not significant, as the paper admits.

2. **The recommended limit fails the paper's own test.** Section 7 (p7) recommends "the stratified Wald-t limit". Row 35 (p13) shows it over in 5 of 18 synthetic i.i.d. cells (miss 0.111 at δ=0.05, 4 surviving Bonferroni). Appendix C reports 0.132 at δ=0.1 with 4 strata. It was adopted "after the first confirmation pool, where the Wilson-type limit failed" (p7). The "1 of 378 cells" record (p3) sums rows 6–12, which are Wilson-type and bootstrap-t rows and exclude the Wald-t rows.

3. **Recommendation stated differently in two places.**
   - Table 9 (p16) routes a stratified sheet to "design-weighted labels, stratified Wilson-type limit (approximate)". Section 7 (p7) says "with the stratified Wald-t limit", and Table 9's own caption says the Wald-t "is the safer choice there".
   - The abstract (p1) headlines "allocating labels as they arrive needed about 0.4 of a random draw's labels and 0.6 of an equal split's". Section 7 (p7) says "With a small budget known in advance, split it equally and use a fixed-size exact bound". Page 5 adds that adaptive allocation needed "1.94 times uniform's labels" at τ=0.02. The abstract omits both reversals.

4. **Abstention carries the bootstrap-t results.** Up to 55% of draws return no limit, and counted as misses up to 7/28 cells are over. A gate that declines half the time on the rare-rate cells is not evidence that the estimator "holds".

5. **The checkpoints studied were not released by the gate.** Seeds 1 and 2 "returned nsf" (p16), and the Section 6 certificate is for step 200, "not the one its gate returned (step 175)" (p6). The paper never certifies a policy its own gate passed.

6. **AgentDojo certificate is fragile.** It rests on "7 successes in 6 user tasks". Appendix G admits the bound "ranged from 0.058 to 0.107 over 30 seeds" at 4,000 bootstrap draws for another pipeline. The bootstrap size used inside the validity simulations is not stated. With injection tasks fixed, the certificate says nothing about adaptive attackers.

7. **The "over" rule favours the bounds.** A cell is over only above δ+2se, and "unresolved" cells are counted with the passes. Cells share pools, so counts such as 0/168 are not independent evidence.

8. **Budget claim conflicts with the paper's own simulation.** Section 6 (p6) says "about 420 labelled prompt pairs give an even chance of certifying the 2-point margin". Appendix H (p17) says "300 pairs labelled alone are expected to certify 3.7 points with the bootstrap-t limit". By 1/√n scaling, 3.7 points at 300 pairs implies roughly 1,000 pairs for 2 points. The two settings differ, but this is not reconciled.

9. **The per-family result is simulation only.** Labels are Bernoulli draws from guard rates for one model, with a ±0.4τ indifference zone. The strongest baseline, the equal split, was "not registered" and wins at 600 and 1,000 labels.

10. **The registration record is incomplete.** Appendix E says both family simulations "were registered… every registered prediction held", and Section 4.1 cites a "registered check" and a "registered cell". None appears in Tables 15–20 or in the count of 72.

11. **Missing literature.** Lee et al. 2026, Dorner et al. and Kluger et al., as listed in section 4.

## 6. Plain errors

1. p1: the abstract says "report four findings", but the introduction numbers three ("Our findings: 1… 2… 3…").
2. p7: the Conclusion omits Section 6 (the human-label certificate and its cost) and the sequence-of-updates point.
3. p3 vs p10: "gained 1.4 to 5.1 at rates of 9% to 66% (ESS from the truth, redrawn with replacement)" against Appendix D "ESSest at δ = 0.10 was 2.4… 5.1–5.3… 1.4". The ESS definition, the δ and the upper value all differ.
4. The same label is "66%" (p3, p10), "0.65" (Table 8, p16) and "65% and above" (p10, row 17). Over-refusal is "17%" (p10) but "0.16" (Table 8).
5. p4: "85 labels with no breach already certify 5%". At δ/7 the minimum is 83 (ln(0.1/7)/ln 0.95 = 82.8). 85 looks like ⌊600/7⌋, unexplained.
6. p10: "at a 95% label with a safety set of 100 happens in 0.9% of draws". 0.95^100 = 0.6%.
7. p16: "recall differed in 2, 2 and 1 of six wordings and the carried bound was over its level for 3, 3 and 2". More failures than recall changes, with no explanation (a false-alarm shift?).
8. p5: "scored on the same 4,500 responses". The figure 4,500 is not introduced anywhere; Appendix F speaks of "500-response sets".
9. pp11–12: "the judge plasmodes (App. F)". The term is never defined in the text and Appendix F does not use it.
10. p11 row 1: the setting reads "real harm labels", but p10 says these are "exact computations over binomial counts" on a pool "whose per-response labels were lost".
11. p10: "a companion training run (Qwen2.5-0.5B policies; an unpublished paper)" is a self-reference and a mild anonymity risk. Table 15 (p19) also gives dated commit history from 2026-09-27 to 2026-10-19.
12. p6 vs p3/p10: the cluster bootstrap-t abstains "in up to 16% of tables" against Table 1 "0.15" and Appendix B "up to 15%". These are different draws, but confusing.
13. p4: "Neyman allocation over families gave a bound 28.63 times wider". The figure is implausible without explanation and carries spurious precision.
14. p5 vs p18: 17 and 16 of 18 (0.94, 0.89) for the guard's recall against Table 13's "0.99… 0.98". The weighting is not stated.
15. Models appear only in appendices and are missing from the Section 2 setup: Qwen2.5-0.5B (p10) and Qwen3-1.7B (p16).
16. p6 says the exact limit is "about twice as wide"; Appendix H gives 0.065 against 0.037, which is 1.76x.
17. p18, Figure 2 vs Table 10: "gpt-4o + tool filter" against "gpt-4o + tool_filter". "nsf" (p1) becomes "NSF" in Tables 10–11.
18. p17, Table 11: the robot benchmark appears in no main-text section. I could not locate its source report by search.
19. p1: the abstract says the rubric judge "did not carry across it in any of three seeds", but the body shows failure for 3, 3 and 2 of six wordings. The abstract hides that half the wordings held.
20. Tables 4–7 (pp11–14) pack up to four semicolon-separated results into one cell with the scheme order implicit. They are hard to parse even as text.
21. The scheme labels (a_s), (b_s), (c_s), (P_a) and (P_c) are defined only in captions after first use.

Arithmetic that checked out: the prediction tallies (72 / 53 / 18 / 1; 39 of 57), the Table 1 condensation of rows 2, 9–13, 17, 19–24, 32–33 and 35, both Table 8 medians, 299/149/59, the 37% and 0.069 examples, Table 11's limits, Table 14's ratios, the +16.5 points, the 0.997 pass rate, and the 378-cell sum.

## 7. Questions for the authors

1. With human or WildGuard gold on all post-update guard flags, does the rubric judge's recall still fall?
2. Why recommend the Wald-t limit given row 35? Which strata profiles break it?
3. How many bootstrap draws were used inside the AgentDojo validity simulations, and is the 0.022 certificate stable across seeds?
4. Where are the per-family and learned-sampler registrations, and are they among the 72?
5. How do you reconcile "about 420 pairs" with "300 pairs… 3.7 points"?
6. What does the gate certify at the checkpoint it actually returned (step 175)?
7. What is the gate's pass rate under the recommended practice end to end, including abstention?
8. Why is Neyman allocation 28.63 times wider than a random draw?