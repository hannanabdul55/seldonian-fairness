# Blind peer review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Basis.** I read only the manuscript. I recomputed its numbers with standalone scripts built from its stated formulas, using no repo code or files. I could not check the citations, including Li 2026 and SABER.

## 1. Summary and core claims

The paper certifies R = 1 − (1−p₁)(1−q₀), covering best-of-k resampling and screen-then-attack red-teaming. It screens many prompts cheaply, then escalates a capped subset of the clean ones.

1. **Exact2Bin (Theorem 1):** an exact test-inversion upper bound with random second-stage size M₂(X₁).
2. **Crossover (Proposition 1):** two-phase beats single-stage asymptotically iff c̄₂/c̄₁ > r\*.
3. **Simulations:** 21–46% less excess width on polarized laws.
4. **Screening:** a Beta-posterior pass rule.
5. **Offline logs:** polynomial witnesses plus a "Markov–Brothers range barrier" (Theorem 2).
6. **Real LLMs:** a negative result from 50-prompt pilots.

## 2. Strengths

- **Theorem 1 is correct.** I checked validity, monotonicity in θ and the corner bound, and found no gap. Suffix-maximization properly handles the variable M₂.
- **Table 1 reproduces.** Nine of ten entries match to six decimals. The tenth, `(60,30)` studentized, gives 0.04972 vs. 0.04967, within my grid tolerance.
- **Proposition 1 is correct**, including the variance identity, r\*, f₁\* and η.
- **The Table 2 `Fixed` gains are real.** My reimplementation gives 0.632, 0.621, 0.599 and 0.561 (SE about 0.02) vs. the reported 0.614, 0.624, 0.620 and 0.547.
- **Exact inversion matters, and the paper never shows it.** A simple Bonferroni product of two Clopper–Pearson bounds (δ/2 each) gives about 1.05–1.07 on the k=256 cells, so it has no gain at all.
- **Reporting is unusually candid:** negative transfer, judge false positives, the pilot tax, and cells where the method loses.

## 3. Major weaknesses and audit

**M1. Theorem 2 is true but has the wrong rate, and an elementary argument beats it.**
- For h in [0,b], H′(p) = G·E[h(K+1) − h(K)] with K ~ Bin(G−1, p), so |H′| ≤ bG. The paper's own mean-value step then gives **b·G ≥ k(1 − e⁻¹ − h(0))**, a factor of G stronger than the stated b·G².
- If h(0)=0, dominance is tight at p=0, so G·h(1) ≥ k and **b ≥ k/G**. The witness (k/G)·1{K≥1} attains this, and it is the paper's own `cp_atleast1` baseline.
- Range blow-up with h(0)=0 therefore occurs for every G < k, not only G < √(0.632k). Even by the paper's formula, the k=64 example should read G ≤ 6, not G ≤ 5.
- At k=64, h(0)=0, the stated bound gives 2.53, 0.63 and 0.16 for G=4, 8, 16. The true minimum is 16, 8 and 4.
- Every b in Table 4 is below k/G, so every fitted witness has h(0) > 0. The "with h(0)=0" discussion applies to none of them. For `real_exp2`, G=4, b=1.50 forces h(0) ≥ 0.54, which is undisclosed and largely explains the loose bound.

**M2. Five rows of Table 2 have the wrong reference G₁.** The printed cost ratio, r\* and η match a different G₁ from the label:

| Row | Labelled G₁ | Values match G₁ | Correct (c̄₂/c̄₁, r\*) at the label |
|---|---|---|---|
| `polar_80_20` (256) | 8 | 16 | 36.4, 0.006 |
| `polar_70_30` (256) | 8 | 16 | 39.9, 0.008 |
| `eps = 3e-4` | 8 | 4 | 35.2, 0.49 |
| `beta_01_10` | 4 | 16 | 51.3, 10.4 |
| `homog_001` | 4 | 16 | 23.4, 306 |

The qualitative conclusions survive. An internal clue was visible: the two `polar_80_20` rows share p₁ and q₀ at G₁=8, yet list r\* = 2e-5 and 0.006.

**M3. Exp 4 mixes two cost models.**
- The text says r\* = 40.9 > 31.68 calls "matches" the selector's abstention.
- The reported single-stage sizes `n1 = 45/91` only follow from the **86.96** GPU-second ratio, which includes load time. A ratio of 31.68 gives about 123 and 247.
- At 86.96 > 40.9, the r\* gate does *not* force abstention. Since η is about 0.999, the practical conclusion holds, but the stated mechanism does not.
- The robustness claim (η ≥ 0.98) is limited to p₁ ≤ 0.01, while the 0/50 upper bound is 5.8%. At p₁=0.058 and q₀=0.08, η is 0.88 at 31.68 and 0.84 at 86.96.
- Table 5 says "6-turn attack"; Limitation 8 says the attacker kept one tactic over 2 turns.

**M4. The adaptive selector is not shown to help where gains exist.**
- `Fixed` beats `Pilot5` in every polarized, ε-sweep and low-q₀ red-teaming cell shown. `Pilot10` beats `Fixed` in only two, by 0.018 and 0.034.
- The selector's real value is abstaining on `homog_001`. It does not abstain on `beta_01_10` (0% G₁=0), where it gets 1.014 and 1.058.
- A 5% pilot is 2,560 draws, or roughly 12 full prompts at about 205 draws each. At a 5% hot rate, more than half of such pilots would see no hot prompt. Pilot prompts also appear not to count against the 1,100 cap.

**M5. Baselines are missing or weak.**
- **Exact2Bin:** add Bonferroni product-CP, Berger–Boos, and the bound without suffix-max. The bound is often very conservative (miscoverage 0.000–0.02), and that cost is unquantified.
- **Ordering:** the paper never says which one Table 2 uses. It matters: I get about 0.63 studentized vs. 0.78 CP-product on `polar_80_20`.
- **Table 2B:** the "oracle" stratified baseline uses a Bonferroni split, with miscoverage of 0.000–0.008. Proportional stratification never has higher asymptotic variance than pooling, so ratios of 1.24–1.48 reflect the bound, not stratification. "Decisive advantage" is unsupported. Stratified Exact2Bin is also absent.
- **Table 4:** add a bound using the full histogram of K (a confidence region plus an LP over mixing distributions) and cross-fitting.

**M6. The screening claims are not statistically supported.**
- At fixed split, BetaPost is no better than a matched naive margin (4.9% vs. 4.4% and 3.9%).
- Under shrinkage, 15.0% vs. 23.4% is 3/20 vs. 15/64 (Fisher p = 0.54). BetaPost also certifies 17 vs. 49 candidates.
- Under growth, the naive rule has *fewer* failures (0% vs. 7.6%).
- The obvious split-aware baseline is missing: predict the safety-set bound at size (n₁ˢ, m₂ˢ) from plug-in validation estimates, as in standard Seldonian candidate selection.

**M7. Monte Carlo reporting needs work.**
- `real_exp2_perm` `Fixed` has miscoverage 0.063 over 2,000 trials, with one-sided p of about 0.006 against 0.05. This may be chance across roughly 45 entries, but a paper claiming exact validity must address it.
- Coverage and width for fixed designs depend only on (p₁, q₀), so they can be computed exactly.
- The same `polar_80_20` cell shows `Fixed` at 0.614, 0.612 and 0.587, and `Oracle64` at 0.574 and 0.535. Standard errors appear only for `Pilot5`.
- In Table 2C, `Oracle8` picks G₁=0 yet reports 0.980. By the `homog_001` convention it should be 1.000.
- `homog_001` `Pilot5` at 0.955 is bolded, though it is mostly the baseline on 95% budget with miscoverage 0.068. That is noise, not a gain.

**M8. The abstract overstates the scope.**
- The red-teaming "40–43%" and "38–39%" cover only the two best cells. The paper's own r=100 runs give 29–35%, q₀=0.10 gives 22–31%, and q₀=0.418 gives about zero.
- Proposition 1 predicts *more* gain at r=100 (η = 0.265 vs. 0.326), but the observed gain is smaller. Asymptotic η is a poor guide here, and the paper should say so.
- "Equal total compute" holds only in expectation. Hard caps are tested on just two cells.

**M9. Novelty and evidence are limited.**
- 1−R = (1−p₁)(1−q₀) is exactly Buehler's product of two binomial parameters. The new element is random M₂ with suffix-max: useful but incremental.
- There is no real-LLM setting with a demonstrated gain and no n ≥ 1,000 run. Table 5 is posterior-predictive, and its 0/50 row is driven by the prior.

## 4. Minor issues and clarity

- The abstract is overloaded with dozens of numbers and code identifiers. The paper has no figures; a phase diagram is the obvious one.
- Sections 4 and 5 read as separate papers and dilute the main result.
- Table 4 never says its entries are raw upper bounds rather than width ratios.
- Table 5 omits G₁ for each run.
- Internal jargon leaks in: "Audit overrode continuation", `Exp 2A`, "Gate-like", `g0`, `Orc`.
- The 1,100-prompt cap is justified by "1,000-prompt evaluation sets".
- "Assumes neither boundedness…" is empty, since the outcomes are Bernoulli.
- "Symmetric Jeffreys Beta(0.5, 50.5)" describes a skewed posterior, not a symmetric prior.
- The case R=1 is called trivial but relies on suffix-max. Add one line.
- Clopper–Pearson, Markov's inequality, PKU-SafeRLHF and the Qwen models have no references.
- One annotator, no agreement statistic, and no audit of unflagged outputs.

## 5. Verdict and scores

The core (Theorem 1, Proposition 1 and the fixed-design gains) is sound and reproducible. The surrounding material has a superseded theorem, mislabelled table rows, an inconsistent cost model and unsupported screening claims. All are fixable without new LLM runs.

| | Score |
|---|---|
| **Workshop track** | **6/10**, weak accept, conditional on the items below |
| **Main conference / TMLR** | **4/10**, reject in current form; major revision |
| **Confidence** | **4/5** |

## 6. Conditions for acceptance

**Required for the workshop**
1. Replace Theorem 2 with the linear-in-G bound and the tight k/G result, or remove it. Drop the "Markov–Brothers barrier" claim from the abstract and novelty section, and report h(0) in Table 4.
2. Correct the five Table 2 rows and recheck every reference column.
3. Use one cost model in Exp 4, fix the abstention explanation, extend the sensitivity to p₁ = 0.058, and resolve 6 turns vs. 2.
4. State the ordering statistic used, and add the Bonferroni product-CP baseline. It strengthens the paper.
5. Explain the 0.063 miscoverage, preferably by exact calculation, and give standard errors for all ratios.
6. Withdraw the claim that BetaPost beats the stale margin, or rerun with enough trials and the plug-in split-aware baseline.
7. Give the full red-teaming range in the abstract, and say that `Fixed` generally matches or beats the pilot selector on favorable cells.

**Additional for TMLR or a main conference**

8. Complete at least one n ≥ 1,000 real-LLM evaluation, ideally one where r\* predicts a gain.
9. Add proper stratified baselines, including stratified Exact2Bin, and quantify the cost of suffix-max.
10. Add a histogram-based offline baseline, or move Section 5 to another paper.
11. Cut the paper to one main story, with a phase-diagram figure.
