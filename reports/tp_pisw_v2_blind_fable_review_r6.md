# Blind review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Blinding.** I read only the manuscript. Startup context showed me repository filenames, including earlier reviews, but I opened none. Numbers marked † are my own recomputation from the manuscript's formulas, using fresh code and a p₁ grid instead of the certified solver.

## 1. Summary and core claims

Paper certifies R = 1 − (1−p₁)(1−q₀): cheap screen on many prompts, then expensive completion on a subsample of clean ones. Claims:

- Exact Buehler-type inversion with studentized ordering, valid under a variable cap M₂(X₁).
- Neyman crossover threshold r\*.
- 38–45% narrower bounds than single-stage Clopper–Pearson (CP) on polarized laws.
- Honest negative result on real-LLM pilots.
- Side results on validation screening and offline fixed-G bounds.

## 2. Strengths

- **Theory is correct.** I found no error in Theorem 1, Proposition 1 or Remark 1 (details below).
- **Core numbers mostly reproduce.†**
  - `polar_80_20`: Fixed 2.78 pp, miss 0.028; SubES 4.62 pp, miss 0.048.
  - Four of five Table 1 small-n entries match to six decimals. `(60,30)` gives 0.049719 vs 0.049673, still below 0.05.
  - Table 2E matches except Fixed at τ=0.03, where I get about 90.5% and 99.4% vs 89.4% and 99.0%. This may be solver tolerance.
- **Unusual candor.** Negative transfer, oracle-cost sizing and `p_hot` sensitivity are all disclosed.

## 3. Major weaknesses and audit

### Theory

| Result | Finding |
|---|---|
| Theorem 1(i) | Valid. Monotonicity is unnecessary here: U < R already implies P(R) ≤ δ by the definition of the supremum. |
| Theorem 1(ii), (iii) | Correct, including the p₁ ∈ (θ, θ′] case and the corner bound. |
| Proposition 1 | Correct, but standard double-sampling allocation. Pilot r\* and η values reproduce.† |
| Remark 1 | Correct. Any two-value witness is a Bernoulli statistic, so the result is nearly immediate. |

**Novelty is thin.** The new piece, the suffix-max extension for variable caps, changes mean bounds by 0.000 pp, and the cap binds with probability ≤ 8.5e-175 in operating designs. What remains is Buehler inversion, a studentized ordering and Neyman allocation.

### Errors and unsupported claims

**M1. "Worst-case agnostic" comparisons are not equal compute, despite Table 2's title.** SubES is sized at C/k and then stops early, leaving budget unspent.

| Cell | SubES spend | Fixed spend | Reported ratio | Ratio vs oracle-sized SubES† |
|---|---:|---:|---:|---:|
| `polar_80_20` (256) | ~80% | 97.3% | 0.536 | 0.604 |
| `polar_70_30` | ~70% | 95.9% | 0.521 | 0.628 |
| `polar_80_20` (1024) | ~79% | 96.9% | 0.492 | 0.562 |

`real_exp2_perm` is worse. Fixed spends 74.5% and SubES 54.2%, and √(54.2/74.5) = 0.853. The reported 0.854 "win" is therefore what extra spend alone predicts.

**M2. Three m_ES entries contradict the paper's own sizing rule.†**

| Row | Printed | Rule gives | Width evidence |
|---|---:|---:|---|
| `(0.295, 0.418, r=40)` | 157 | 136 | 157 gives 6.58 pp, 136 gives 7.08; paper says 7.15 |
| `beta_01_10` | 276 | 254 | 276 gives 4.79 pp, 254 gives 5.01; paper says 5.17 |
| `homog_001` | 223 | 554 | 223 gives 2.69 pp, 554 gives 1.77; paper says 1.83 |

Widths suggest the simulations used the right sizes and the table is wrong. The first row also sits under an "exact sums" header but reports SubES miss 0.055. Exact CP cannot exceed 0.05, so that value must be Monte Carlo.

**M3. Rare-risk reversal is understated.** The abstract confines it to τ = 0.015, but Table 2E also shows Fixed losing at:
- R=2%, τ=0.025: 0.3% vs 8.4%
- R=2%, τ=0.020: 0.04% vs 1.6%
- R=1%, τ=0.025: 37.3% vs 39.9%

The explanation is also wrong for these cells. The zero-hit bound 0.0152 belongs to m₂=196. These cells use m₂=185–186, which gives about 0.0161.† For R=2%, the τ=0.015 column is false certification, not power.

**M4. Abstract misattributes abstention.** It credits "adaptive pilots" with 1.000x on the homogeneous law. That number is `ModSel64`, which uses true-law parameters. The actual pilots score 0.955±0.040 and 1.013±0.041.

**M5. Recommended ordering is dominated by the paper's own ablation.** Berger–Boos is also exact and is narrower in all six Table 2D cells. Losing bisection monotonicity is an implementation inconvenience, not a statistical objection. The "1.3–7.5 pp" gain also compares Monte Carlo with exact values. The 1k-MC columns give 3.2–6.7.

**M6. Value of exactness over MOVER is never shown.** MOVER is narrower in all six cells, with no miss above 0.05. The paper needs a failure case. My version reached about 0.059 miss at `(1000,30)`, (p₁, q₀) = (0.005, 0.35),† so such evidence probably exists.

**M7. `real_exp2_perm` is underspecified.** It is called a 350-prompt pool "without replacement", yet uses n₁ = 625 and 435. Either prompts are resampled with replacement and only rollouts are permuted, or the design is impossible. State which, and justify the binomial model.

**M8. Headline laws are favorable by construction.**
- With `p_hot = 0.5`, four draws expose 94% of hot prompts, so Phase 2 mostly confirms zeros.
- For the Fixed design, the gain shrinks to 0.884x at `p_hot = 0.1` and 0.966x at 0.05.
- The abstract omits `p_hot = 0.5`.
- "Red-teaming" gains come from chosen (p₁, q₀, r) triples, not attacks.

**M9. "Zero false certifications" is overstated.** Table 3B shows 1/4,468 for the naive rule, so the claim needs "conservative rules only". Unsafe draws total exactly 13,500, not "> 13,500". Most were screened out before certification, so zero events is weak evidence. Attributing a −3.0σ count to an "RNG tail" needs a seed check, since a bug is equally plausible.

**M10. Real-LLM evidence is very limited.** Fifty non-random prompts, one annotator, a confounded Pilot B/C contrast and a contaminated Pilot D judge. Limitation 1 gives the pilot range as 0.945–1.021x, omitting Pilot B (0.848x) and Pilot C's prior-tail 0.817x/0.808x.

## 4. Minor issues and clarity

- The hard cap is vacuous for `(1100,185)`: worst-case cost is 51,020 ≤ 51,200. The "0.595x vs 249" also conflicts with 0.540 × 5.21/4.62 = 0.609.
- SABER miscoverage figures have no table or protocol, and a nominal 90% bound is judged beside 95% methods.
- "pp" means both width units and ratio differences ("26.3 pp of width").
- "Exact Lindström–Madden" is later called an approximation.
- `S > 1` is not necessarily maximal, since S_stud can exceed 1. Use +∞.
- n₁ = 1,100 exceeds the "~1,000-prompt" pools that motivate it.
- Revision-log text should go: "previously called Oracle", "our earlier 5,000-trial", "Gate-2".
- Table 3 is cited but only 3B exists. Qwen3Guard and Newcombe lack references. Recheck the Vinayak et al. arXiv ID.
- The abstract is unreadable, Table 2 is overloaded, and there are no figures. Sections 4 and 5 dilute the main story.

## 5. Verdict and scores

| Track | Score | Recommendation |
|---|---:|---|
| Workshop | **6/10** | Weak accept, conditional on fixes |
| Main conference / TMLR | **4/10** | Reject / major revision |
| Confidence | **4/5** | |

The method is valid and the oracle-cost gains on polarized laws are real. The problems are reporting errors, an unequal-compute comparison, limited novelty and no positive real-data result. For TMLR, the main barrier is claims that outrun the evidence, which is fixable.

## 6. Conditions for acceptance

**Workshop (required)**
1. Correct the three m_ES entries, and label exact vs Monte Carlo per row.
2. Report SubES realized cost everywhere. Add spend-matched ratios and drop "beats" for `real_exp2_perm`.
3. Correct the reversal range and the zero-hit explanation.
4. Fix the abstract: abstention attribution, false-certification scope, `p_hot = 0.5`, and the synthetic nature of the red-teaming gains.
5. Clarify `real_exp2_perm` sampling.
6. Report the full pilot range in Limitation 1.
7. Document the SABER comparison or remove it.

**TMLR / main conference (additional)**
1. Run a random-sample evaluation with n ≥ 1,000 real prompts and at least two annotators.
2. Adopt Berger–Boos, or justify rejecting it on statistical grounds.
3. Map MOVER undercoverage over (p₁, q₀, n₁, m₂).
4. Add a single-stage baseline that validly spends its early-stopping savings.
5. Move Sections 4 and 5 to an appendix, and add a phase diagram and power-curve figure.
