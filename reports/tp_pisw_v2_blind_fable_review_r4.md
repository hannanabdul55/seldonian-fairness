# Blind review: "Exact Finite-Sample Two-Phase Certification for Multi-Attempt LLM Failure Risk"

**Blinding:** I opened only the manuscript. Session context also showed me repository file names and a one-line memory note, but no contents. Where I say "recomputed", I used my own from-scratch code, built from the manuscript's formulas (since deleted). My supremum over $p_1$ is a fine grid, not certified branch-and-bound.

## 1. Summary and core claims

Paper certifies $R = 1-(1-p_1)(1-q_0)$ by cheap screening on $n_1$ prompts, then escalating a subset of clean prompts.

1. **`Exact2Bin` (Theorem 1):** exact test inversion with the nuisance parameter handled by supremum, valid at finite samples.
2. **Proposition 1:** two-phase beats `Sub-ES-CP` asymptotically iff $\bar c_2/\bar c_1 > r^\star$.
3. **Simulations:** 38–45% narrower excess width on polarized laws, about 0% on homogeneous or high-$q_0$ laws.
4. **Screening:** Beta-posterior pass prediction adapts to changes in split size.
5. **Offline logs (Theorem 2):** range–intercept barrier for Bernstein witnesses.
6. **Real LLMs:** five 50-prompt pilots, all negative.

## 2. Strengths

- **Core validity is sound.** Theorem 1(i) for $R<1$, (ii) and (iii) all check out.
- **Numbers reproduce well.**

| Quantity | Paper | Recomputed |
|:--|:--|:--|
| Table 1, `(40,20)` studentized / CP | 0.049075 / 0.049420 | same |
| Table 1, `(40,40)` and `(80,20)` studentized | 0.049725, 0.049658 | same |
| `Fixed`, asymmetric r=40 / r=100 | 0.553 / 0.645 | 0.560 / 0.643 |
| `Fixed`, `polar_80_20` / `polar_95_05` (k=256) | 0.614 / 0.620 | 0.597 / 0.632 |
| `Bonf-CP`, five cells | 0.955, 1.018, 1.192, 1.012, 1.092 | same |
| Table 3B Fisher p-values | all six | same |

- **`Bonf-CP` is not a strawman on split choice.** Optimizing the $\delta$ split only moves it from 0.955 to 0.942, and not at all on `polar_80_20`.
- **Negative results are reported openly:** homogeneous loss, vanishing gain at low $p_{\text{hot}}$, failed pilots, and stratified baseline winning on pure strata.

## 3. Major weaknesses and audit

### M1. Theorem 1 endpoint proof ($R=1$, $q_0=1$) is wrong as written, but fixable
- Proof claims $X_2=M_2(X_1)$ reaches every row's suffix maximum, so $\tilde g\equiv 1$. This is false for $S_{\mathrm{stud}}$, the statistic used in Tables 2 and 2C.
- Counterexample: at `(40,40)` with $X_1=0$, every row $k_1\ge1$ has a larger row maximum, so $\tilde g<1$ there. At `(40,20)`, 23 of 40 values of $X_1$ fail.
- The claim also fails at $k_1=n_1$, which is assigned maximal ordering.
- **Fix:** evaluate at $p_1=0$. Then $X_1'=0$ almost surely and $\tilde g(0)\ge g(X_1)=1$, so $P(\theta)=1>\delta$ for all $\theta<1$. The theorem survives.

### M2. Claimed novelty is inactive in the reported designs
- Section 7.1 stakes novelty on variable $M_2(X_1)=\min(m_{2,\text{plan}}, n_1-X_1)$.
- In the designs I could reconstruct, about `(1100,190)`, `(1000,75)`, `(1000,30)` and `(625,125)`, the cap binds with negligible probability.
- What remains is an upper limit for $1-(1-p_1)(1-q_0)$ with two fixed binomial sizes. That is Buehler's 1957 product-of-two-binomials problem.
- Proposition 1 is close to standard double-sampling allocation with a feasibility constraint.
- Honest framing: a useful application of Buehler limits to LLM evaluation, plus a truncation extension. Classical series-system limits, such as Lindström–Madden, need discussion and ideally a comparison.

### M3. "Test inversion drives the entire gain" is not supported
Same exact inversion, different ordering statistic (recomputed ratios against `Sub-ES-CP`):

| Cell | `Bonf-CP` | Exact, CP ordering | Exact, studentized |
|:--|:--:|:--:|:--:|
| `(0.20, 0.005, r=40)` | 0.955 | 0.688 | 0.560 |
| `(0.30, 0.100, r=40)` | 1.192 | 0.920 | 0.748 |
| `polar_80_20` | 1.012 | 0.746 | 0.597 |

- Ordering choice contributes much of the gain. The paper offers $S_{\mathrm{CP}}$ as an "exact alternative" but never reports its width.
- The width cost of suffix-max smoothing is also unreported.

### M4. Equal-compute claim fails on the only real-data row
- `real_exp2_perm` `Fixed` uses $(n_1,m_2)=(625,125)$. These are worst-case sizes: $2500/4$ and $7500/60$.
- With $\bar c_2/\bar c_1=12.3$ and $\bar c_1\le4$, expected cost is at most 8,650 of 10,000. My estimate is about 8,000.
- `Sub-ES-CP` gets the full expected budget, so the reported `1.109` loss is at least partly an accounting artifact.
- Raising $m_2$ to about 181, roughly cost-matched under $\bar c_1\approx3.5$, gave about 0.98 in my calculation.
- Realized mean cost is needed for every row.

### M5. "Ceiling" language contradicts the paper's own tables
- Pilot A2 is described as "Ceiling `0.962`", yet its projections are `0.945` and `0.942`.
- A1 projects `0.960` against 0.983. Pilot B projects `0.848` against 0.871.
- `beta_01_10` `Oracle64` reaches `0.887` against a listed 0.986, because that $\eta_{\text{feas}}$ is for $G_1=4$, not the chosen $G_1=32$.
- $\eta_{\text{feas}}$ is a plug-in asymptotic ratio for one $G_1$. It bounds neither finite-sample ratios nor posterior-predictive averages.

### M6. Theorem 2 is loose, and the Table 4 "confirmation" is vacuous
- On `real_exp2`, $h(0)=0.859$ at $G=4$ and $0.669$ at $G=8$. Both exceed $1-e^{-1}\approx0.632$, so the bound only says $b\ge$ a negative number. It cannot be "confirmed" by that example.
- An exact frontier follows in one line. Since $h(j)\le b$ for $j\ge1$, and $h=(h_0,b,\dots,b)$ attains equality:
$$b_{\min}(h_0)=\sup_{p\in(0,1]}\frac{1-(1-p)^k-h_0(1-p)^G}{1-(1-p)^G}.$$

| Table 4 cell | Actual $b$ | Theorem 2 bound | Exact frontier |
|:--|:--:|:--:|:--:|
| `real_exp2`, G=4 | 1.50 | -3.63 | 1.42 |
| `real_exp2`, G=16 | 1.70 | 0.90 | 1.60 |
| `polar_95_05`, G=8 | 6.18 | 4.58 | 5.59 |

- This should replace Theorem 2(1).
- Section 5 also never gives the infinite-$n$ identification limit: the largest $R_k$ consistent with the law of $K$. Without it, readers cannot separate loose methods from unidentifiable targets.

### M7. No positive real-LLM evidence
- All gains of 20% or more come from synthetic laws with hand-set parameters. $p_{\text{hot}}=0.5$ is especially favorable, and `Fixed` falls to 0.884 at $p_{\text{hot}}=0.1$.
- Table 5 gives projections from 50 prompts, not certifications.
- Pilot D's credible interval for $r^\star$, `[7.57, 36629]`, contains the cost ratio 31.7. Abstention is a point-estimate decision, not an established conclusion.
- The low-$q_0$ regime has not been shown to occur in practice.

### M8. "Rare failure" motivation does not match the experiments
- Table 2 true risks run from 0.05 to 0.92. None is rare.
- With zero hits, $U\ge1-\delta^{1/m_2}$, and $m_2<m_{\mathrm{ES}}$ in these designs. Two-phase therefore loses on clean data, as Pilot C shows (1.021).
- The authors may be underselling here. For polarized laws I get `Fixed` ratios of about 0.67, 0.71 and 0.79 at $R=2\%$, $1\%$ and $0.5\%$. Add these cells, plus the probability of certifying $R\le\tau$.

### M9. Screening section is underdeveloped
- **False certification is never reported.** The rate of certifying candidates with $R>\tau$ is the central Seldonian quantity, and many sampled candidates exceed $\tau$.
- If rules were scored on the same 5,000 trials, as the layout suggests, Fisher's independent-sample test is wrong. Use a paired analysis.
- Rules are compared at different acceptance rates. `Plugin_Seldonian_2x` certifies 997 against 618. Full yield-versus-failure curves are needed.
- At threshold 0.90, 14.3% failures under shrinkage indicates miscalibration, not only adaptation.

### M10. Validity checks stop short of operating sizes for no good reason
- The paper says exact enumeration is tractable only up to $n_1\le80$, yet reports an exact value at $n_1=625$.
- Miscoverage needs only a threshold search on $s$ at $\theta=R$. My 42-point check at $n_1=1100$ took about 15 seconds.

| Design | Max miscoverage, 42 points |
|:--|:--:|
| `(1100,190)` | 0.0476 |
| `(1000,75)` | 0.0493 |
| `(1000,30)` | 0.0493 |
| `(625,125)` | 0.0495 |

- These results support the paper and should be in it.

### M11. Headline statements need correcting
- Abstract says `<= 0.0497`, but Table 1 shows `0.049725`.
- Abstract says `Bonf-CP` "loses (`0.91–1.24x`)". Values of 0.909, 0.933 and 0.955 are wins.
- "22%–46%" should be 22%–45%, since the best ratio is 0.546.
- "Fixed matches or beats the pilot selector" is too strong. `Pilot10` is better on two of four polarized cells (0.590 vs. 0.624, and 0.596 vs. 0.614). The first gap is about 2.3 unpaired standard errors.
- $bG\ge k(1-e^{-1}-h(0))$ does not force $b\ge k/G$. That comes from the separate derivative argument at zero.

## 4. Minor issues and clarity

- **Density:** the abstract is close to unreadable. Keep one problem, one method, one positive result and one negative result. Table cells carry up to four quantities each.
- **Scope:** Sections 4 and 5 read as separate papers. Move at least one to an appendix.
- **SABER:** results appear only in prose, some on cells absent from every table (`heavy_tail`, `beta_01_01`). Its 90% bound should be judged against 10% nominal miscoverage, not 5%.
- **Notation:** `beta_01_01` is called an exception, but Beta(0.1, 1) follows the stated rule.
- **`cp_atleast1_full`:** always dominated by `Jensen + CP`, because $1-(1-u)^r\le ru$. Say so or drop it.
- **`Fixed`:** its effective 7.7% Phase-1 share is produced by the 1,100-prompt cap. Show sensitivity to that cap, and state when $G_1=4$, $f_1=0.25$ was registered.
- **`real_exp2_perm`:** 625 draws from 350 prompts is a resampling simulation, not a fresh real-data evaluation. Its `Oracle64` entry is also missing.
- **Stratified baseline:** the Bonferroni split is weak, as the authors concede. An exact stratified version is the fair comparison.
- **Pilot audit:** single annotator, and a known `Goal:` prompt artifact in Pilot D. Rerun Pilot D without it.
- **References:** I did not verify citations. Li (2026) is the closest prior work and needs a detailed technical comparison.

## 5. Verdict and scores

Main method is valid and the main simulation numbers are credible. Novelty is narrower than claimed, several interpretive statements are wrong, and practical benefit on real LLMs is undemonstrated. No flaw I found is fatal.

| Venue | Score | Recommendation |
|:--|:--:|:--|
| Workshop track | **6/10** | Weak accept, conditional on text corrections |
| Main conference / TMLR | **4/10** | Reject in current form; major revision encouraged |
| Confidence | **4/5** | Theorems and key tables checked; code, data and citations not |

## 6. Conditions for acceptance

**Workshop:**
1. Repair the $R=1$ proof (M1).
2. Narrow the novelty claim and state that the cap rarely binds (M2).
3. Report CP-ordering widths and drop "entire gain" (M3).
4. Fix or relabel the real-matrix budget, and report realized cost (M4).
5. Remove "ceiling" wording and the vacuous Theorem 2 confirmation (M5, M6).
6. Correct the abstract errors (M11) and cut its length substantially.

**TMLR, in addition:**
1. At least one completed real-LLM evaluation with $n_1\ge1{,}000$, ideally where low $q_0$ is plausible in advance.
2. Rare-risk cells ($R\le2\%$) and certification power at fixed $\tau$.
3. Exact miscoverage at operating design sizes.
4. Exact $b_{\min}(h_0)$ frontier and the infinite-$n$ identification limit, or removal of Section 5.
5. False-certification rates, paired tests and full trade-off curves, or removal of Section 4.
6. Classical Buehler-type and exact stratified baselines.
