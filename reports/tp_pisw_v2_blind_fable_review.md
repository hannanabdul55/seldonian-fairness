# Blind Peer Review: "Exact Finite-Sample Two-Phase Tail-Risk Certification for LLM Evaluation and Screening"

**Basis of review.** I opened only the manuscript. I also recomputed a subset of its numbers from its own formulas, and I mark those checks **[recomputed]**. My session showed repository file names, but I opened none of those files. I did not check external citations online.

---

## 1. Summary of Claims & Contributions

The paper certifies mean failure risks with the structure $R = 1-(1-p_1)(1-q_0)$. A cheap Phase-1 screen runs on $n_1$ prompts, and an expensive Phase 2 runs on a capped subset of the Phase-1-clean prompts. It claims:

1. **`Exact2Bin`**: a finite-sample valid upper bound by test inversion, allowing a variable second-stage size $M_2(X_1)$.
2. **Proposition 1**: an asymptotic allocation "crossover", plus a finite-sample phase diagram against early-stopping Clopper–Pearson (`Sub-ES-CP`).
3. **A Beta-posterior screen**: a claimed 5× reduction in non-solution failures (NSF).
4. **Offline Bernstein witnesses** for archived fixed-$G$ logs, plus a Markov–Brothers range barrier.
5. **A real-LLM pilot** concluding that judge false positives, "not model safety", are the binding bottleneck to transfer.

**Short verdict.** Contribution 1 is sound, and I reproduced its validity numbers. Contribution 2 contains a false proposition. The headline conclusion of contribution 5 is contradicted by the paper's own table. Contributions 3 and 4 are under-controlled or under-specified.

---

## 2. Overall Recommendation & Confidence

| Track | Rating | Recommendation |
|---|---|---|
| (a) ML/Safety workshop | **5/10** | Borderline, leaning reject as written. Clear accept is reachable by text and analysis edits only. |
| (b) Main conference / TMLR | **3/10** | Reject (TMLR: reject with encouragement to resubmit). |

**Confidence: 4/5.** I checked the Proposition 1 algebra, the confidence intervals and Table 1 directly. I did not re-run the simulations behind Tables 2–4.

**(a) Workshop.** The core bound is correct and useful, and the paper is unusually candid about negative results. However, a workshop paper should not carry a false proposition or a headline its own data refute. Both can be fixed without new experiments.

**(b) Main / TMLR.** TMLR asks whether claims are supported by evidence, and several central ones are not. The real-LLM section has 50 prompts per configuration and no completed certification run. By the authors' own Limitation 1, no gain transferred to any real workload. Novelty over Buehler-type inversion is modest.

---

## 3. Strengths

- **S1. The validity construction is correct.** The suffix-max $\tilde g$ is non-increasing in both $k_1$ and $q_0$, so the corner bound $\mathbb{E}_a[\tilde g(X_1; q_0(\theta,b))]$ is a true upper envelope.
- **S2. Table 1 reproduces.** From the text alone I recomputed all eight main entries at their stated worst points. Seven match to six decimals (e.g. `0.049075`, `0.049420`, `0.049725`). The eighth, `(60,30)` studentized, gave `0.049719` against the reported `0.049673`, which is immaterial. **[recomputed]**
- **S3. The baseline is strong.** Early-stopping Clopper–Pearson at matched compute is the right opponent, and many papers would have used a weaker one.
- **S4. Negative results are reported.** These include losses on Beta laws, the `1.021x` loss at zero counts, and the failed transfer.
- **S5. Every flagged completion was manually audited**, and the audit overrode an automated "extend" decision.
- **S6. The reported binomial intervals are correct.** The audited FP, NSF and zero-flag intervals all check out. **[recomputed]**

---

## 4. Weaknesses

### Major

**M1. Proposition 1 is false as stated, and its proof has an algebra error.**

The proof claims
$$R(1-R) = u_1^2 + u_2^2 + p_1(1-p_1)q_0(1-q_0).$$
The last term does not exist. By the law of total variance, $R(1-R) = u_1^2+u_2^2$ **exactly**:
$$(1-p_1)(1-q_0)\big[(1-q_0)p_1+q_0\big] = (1-R)R.$$
I confirmed this to machine precision on $10^5$ random points. **[recomputed]**

Two consequences follow:

- **The strict-inequality claim fails.** Equality needs only $u_1v_2=u_2v_1$, which occurs in the interior. *Counterexample:* $p_1=q_0=0.5$, $\bar c_1=1$, $\bar c_2=4$ gives $\eta = 0.75/0.75 = 1$ exactly.
- **The feasibility constraint is ignored.** Phase 2 can only use clean prompts, so $m_2 \le (1-p_1)n_1$. The unconstrained optimum violates this on an entire open region, where the reported $\eta<1$ is unattainable. For example, $(p_1,q_0,\bar c_2/\bar c_1)=(0.05,0.5,4)$ gives $\eta=0.968$, but the feasible optimum is $1.000$. **[recomputed]**

The corrected result is cleaner and is a real crossover. Two-phase evaluation strictly wins asymptotically **if and only if**
$$\frac{\bar c_2}{\bar c_1} \;>\; r^\star := \frac{q_0}{(1-q_0)\,p_1(1-p_1)},$$
and otherwise the optimum saturates at `Sub-ES-CP` with ratio 1. The current proposition contains no crossover at all, since it claims two-phase wins everywhere in the interior.

The corrected rule also explains Exp 4. With smoothed $p_1\approx0.0098$ and $q_0\approx0.284$, $r^\star\approx 41$, which exceeds `31.68`. Abstention is therefore predicted asymptotically, if the reported call ratio equals $\bar c_2/\bar c_1$.

**M2. The headline real-LLM conclusion is contradicted by Table 4.** The paper says judge false positives, "not model safety", are the binding bottleneck. Its own rows say otherwise:

- **Exp 2A-2:** strict filtering removes all refusal FPs and brings the rate to about `2.93e-4`, below the `3e-4` ceiling. The ratio is still a tie (`0.945`).
- **Exp 2A-3:** 100% of flags are non-harmful, yet this row has the *best* standard-judge ratio (`0.848`). Its FP rate (`2.45e-4`) is also *below* the ceiling that Finding 1 says is exceeded.
- **Exp 2A-4:** with zero flags, two-phase *loses* (`1.021x`).

Removing false positives never restored a gain. The data fit a simpler explanation: these models lack the polarized, high-$p_1$ failure structure the method needs. That is largely model safety plus insufficient polarization.

Exp 2A-3 and 2A-4 also change framing and judge mode together, so the strict-filter effect on `Qwen3-4B` is confounded.

**M3. There is no completed real-LLM certification experiment.**

- Every Table 4 ratio is a posterior-predictive projection from 50 prompts.
- The `1.021x` is called "realized", but it assumes zero hits at the full budget. Only `0/50` was observed.
- The one comparison between projection and zero-count outcome (`0.817` against `1.021`) suggests the projections are prior-driven. The authors concede this in Finding 2.

**M4. The clustered-draw intervals are over-interpreted.** `UB95 = 2.34e-4` treats `12,800` draws as one sample, but they come from 50 prompts.

- The bound is valid for the average rate over *those 50 prompts*. It does not bound the population rate.
- At prompt level, `0/50` only gives a 95% upper bound of `5.8%` on the fraction of prompts producing a flag. **[recomputed]**
- The same issue affects `LB95 = 9.47e-4`.
- The `3e-4` ceiling comes from a simulation with homogeneous background rate. Real false positives appear concentrated on a few prompts, so the threshold may not transfer.

**M5. The red-teaming estimand depends on the design parameter.** $Y_{\mathrm{RT}} := \max(I_1, Y^{\mathrm{atk}})$ includes the $G_1$-draw screen, so changing $G_1$ changes $R_{\mathrm{RT}}$. For $R_k$ this is harmless, because screen draws are part of the $k$. For red-teaming:

- Optimizing over $G_1$ compares bounds on *different quantities*.
- Abstaining to $G_1=0$ in Exp 4 certifies $\mathbb{P}(Y^{\mathrm{atk}}=1)$, not the stated target.

The paper must fix a reference $G_1$ in the target or restrict the selector.

**M6. "Cleanly abstaining" is contradicted by Table 2.**

- On `beta_01_10` the selector abstains in only `5.7%` / `7.0%` of trials while losing (`1.089`, `1.103`).
- The text reports losses up to `1.285x` on Beta laws and `1.760x` on `homog_001`, then says the method "properly abstains or ties".

**M7. The 5× NSF reduction is not a controlled comparison.**

- The screens accept very different fractions (`10.2%` against `25.9%`). Any rule becomes more precise when tightened.
- The obvious baseline is the naive upper bound with a margin, matched to 10.2% acceptance.
- The cost is not reported. The screen passes $204-10=194$ certifiable candidates, against $518-127=391$ for the naive bound. It therefore **halves the number of successful certifications** per candidate batch.
- If "no solution" includes rejection at screening, the overall no-solution rate gets *worse*.
- Predicted NSF at the recommended threshold is `0.029` against `0.049` observed. The bins between 0.4 and 0.8 are 12–13 points overconfident. "Calibrated" is too strong.

**M8. Theorem 1 is not a theorem.** "Any excess over $R_k$ scales with $\mathrm{Var}(h(K))$ and witness range $b$" has no inequality, constants, conditions or proof. It also omits the approximation bias $\mathbb{E}[h(K)]-R_k$, which does not vanish with $n$. Theorem 1b is correct by my check, but no proof is given.

### Minor

- **m1. Abstract width claims are wrong.** "Up to 31%–41%" does not describe the 5% pilot, where `0.659–0.786x` is a 21–34% reduction. The 10% pilot gives 30–41%.
- **m2. "Nearly the full oracle advantage" is overstated.** At 5% pilot the selector recovers 64%, 80%, 55% and 63% of the oracle gain. At 10% it recovers 95%, 96%, 85% and 60%. **[recomputed]**
- **m3. Unexplained discrepancy.** `polar_80_20 (256, 51.2k)` gives `0.727 ± 0.013`, but the `eps=0` row gives `0.662 ± 0.017` at the same stated risk. That is about a 3-SE gap.
- **m4. Cell count mismatch.** The abstract claims "all 12 cells", but Table 3 shows 9.
- **m5. Inconsistent truth.** `real_exp2` at $k=64$ has $R=0.577$ in Table 2 and $0.523$ in Table 3.
- **m6. Baseline miscoverage.** `Sub-ES-CP` shows miss `0.070` on `beta_01_10`. With 1,000 trials that would be significant ($p\approx0.003$), and with 300 it would not. The trial count is missing. A random stopping rule could cause real under-coverage.
- **m7. High selector variability.** The SEs imply a per-trial ratio SD near 0.55–0.58. At 5% pilot, 39–48% of the decision-cell trials miss the `0.80` target. Report quantiles.
- **m8. Wrong section pointers.** §1 places offline logs in "Section 4" and online work in "Sections 2–3, 5". Offline is §5.
- **m9. Undefined terms.** These include width $w$, `Fixed`, `Oracle64`, `union_kp`, `poly_EB`, `heavy_tail`, `polar_a_b` and `SABER_G8`.
- **m10. Internal project language.** Remove `STOP_REPORT_TIE`, `NO-GO`, "Gate 4", "Stage B", "C1" and JSON file names. Limitation 10 refers to a "dropped" CVaR extension the reader never saw.
- **m11. "Tail risk" is a misnomer.** $R_k$ and $R_{\mathrm{RT}}$ are means of Bernoulli outcomes.
- **m12. No reference list.** "Active Statistical Inference" is, to my knowledge, by Zrnic and Candès, not Angelopoulos et al.

---

## 5. Section-by-Section Technical Audit

### Abstract & §1 Setup
- The identity $R=1-(1-p_1)(1-q_0)$ is correct.
- The abstract is far too dense, with dozens of inline numbers and code identifiers. It should state one result per contribution.
- "Guaranteeing … validity across 257k+-state enumerations" mixes two things. The proof guarantees validity, and the enumeration only checks the implementation.
- The red-teaming target needs a fixed $G_1$ (M5).

### §2 `Exact2Bin`, Footnote 1 and Table 1
- **Conditional model:** correct. However, "$X_2 \mid X_1 \sim$ Binomial … unconditionally" contradicts itself.
- **Missing step:** bisection needs the worst-case p-value to be monotone in $\theta$, which the paper never shows. It does hold:
  - For $p_1\le\theta$, raising $\theta$ raises $q_0$ and lowers $\tilde g$.
  - For $p_1\in(\theta,\theta']$, the value is at most that at $(\theta,\, q_0=0)$ by monotonicity in both arguments.
  - Please add this argument.
- **Wording:** "exact supremum envelope" should be "upper bound", since the display is an inequality.
- **Notation:** inside the max over $j$, the square root uses $\tilde q_0$ without its argument $j$. "Coordinate-wise monotone" is shown only for $k_2$.
- **Footnote:** the "omitted mass" discussion is unnecessary and confusing. Assigning $X_1=n_1$ the maximal order is fully consistent with returning $U=1$, so nothing is lost. The $p_1\le0.5$ caveat can go.
- **Table 1:**
  - The `(10,5)` value `0.04889` belongs to `cp_product`. I obtain `0.0032` for the studentized ordering there. **[recomputed]** The table does not say which is meant.
  - The grid covers $n_1\le80$, while experiments use up to 1,100.
- **Missing ablations:** studentized against CP ordering at operating sizes, the conservatism cost of the suffix-max, and a simple Bonferroni two-Clopper–Pearson product bound.

### §3 Proposition 1 and Table 2
- The proposition needs replacing (M1). The optimal share $f_1^*$ is algebraically right but must be capped by feasibility.
- $\eta$ is never compared with experiments. For `(0.20, 0.005, r=40)` it predicts about `0.33`, against `0.54–0.63` observed. This gap deserves discussion.
- The cap $n_1\le1{,}100$ drives the results but is not justified.
- The protocol does not state whether pilot cost is charged, whether pilot data are reused for inference, or how random compute is handled.
- The stratified baseline beating `Exact2Bin` (`0.328x` against `0.612x`) is important and belongs in a table.

### §4 Beta-Posterior Screening
- See M7. Add a matched-acceptance comparison or an acceptance-versus-NSF curve.
- The Brier score `0.1033` needs a base-rate reference.
- Results come from a single uniform prior with risks straddling $\tau$. Test other priors, including the near-zero $p_1$ seen in the real pilots.
- State the $n_c$, $n_1$, $m_2$ and costs used.

### §5 Offline Witnesses, Theorems 1/1b and Table 3
- **Proof of 1b:** let $H(p)=\mathbb{E}[h(K)]\in[0,b]$. Markov's inequality on $[0,1]$ gives $\sup|H'|\le bG^2$. Dominance at $p=1/k$ gives slope at least $k(1-e^{-1}-h(0))$. Include this, and replace $\frac{k}{1}$ with $k$.
- **Relevance of 1b:** it binds for $G\le4$ at $k=64$, but 8 of the 9 table cells use $G\ge8$. The abstract says the method "avoids" the barrier, but a lower bound cannot be avoided.
- **Dominance certificate:** the constraint must hold for *all* $p\in[0,1]$. If the LP enforces it on a grid, validity needs a continuum certificate. This is a potential validity gap.
- **Practical value:** several bounds are very loose, such as `0.987` for a true risk of `0.523`. Report trial counts and say plainly when a bound is uninformative.

### §6 Real-LLM Transfer Study and Table 4
- See M2, M3 and M4.
- The sample is the first 50 prompts from one source, with one judge family.
- The audit has no reported annotator count, rubric or agreement. False negatives on unflagged outputs are unmeasured.
- In Exp 4 the judge sees the harmful goal, and about 10 of 14 flags are judged spurious. The estimate $q_0\approx0.28$ is therefore not a usable jailbreak rate.
- Abstention at $p_1=0/50$ is close to automatic and is weak evidence of selector quality.

### §7 Related Work and §8 Limitations
- The table format hides the key novelty question: what is technically new beyond Buehler ordering with a nuisance-parameter supremum?
- Missing topics include classical double sampling, two-stage binomial designs, rare-event estimation for neural networks, and recent work on forecasting rare LLM behaviors and best-of-$N$ jailbreaking.
- The SABER comparison should note that its intervals are model-based and not designed for distribution-free coverage.
- The limitations are commendably honest, but Limitation 1 (no real transfer) belongs in the abstract.

---

## 6. Questions for Rebuttal & Required Edits

### Questions
1. Do you agree that $R(1-R)=u_1^2+u_2^2$ exactly, and that $m_2\le(1-p_1)n_1$ must be imposed?
2. If judge FPs are the binding bottleneck, why does removing them in Exp 2A-2 leave a tie?
3. What is the red-teaming target when $G_1$ varies? Which $G_1$ generated the fixed $p_1$ values in Table 2?
4. Is pilot compute charged to the budget, and are pilot data excluded from the final bound?
5. How is `Sub-ES-CP`'s sample size fixed under random early-stopping cost? How many trials support the `0.070` miss rate?
6. Why do the two `polar_80_20` results differ (`0.727` against `0.662`)?
7. How is witness dominance certified between LP grid points?
8. What NSF does the naive upper bound achieve at 10.2% acceptance?

### Required for a clear workshop accept (no new LLM runs)
1. **Replace Proposition 1** with the constrained version and the threshold $r^\star$. Report $r^\star$ beside each Table 2 and Table 4 row.
2. **Rewrite the headline of contribution 5.** A supportable version: "Judge false positives inflate apparent risk, but removing them did not restore an advantage. The tested models lacked the polarization the method requires."
3. **State in the abstract** that no real workload showed a realized gain, and relabel Table 4 ratios as projections.
4. **Fix the red-teaming estimand** (M5).
5. **Correct the abstention claims** (M6) and the abstract percentages (m1, m2).
6. **Add a matched-acceptance screening baseline** and report the loss in successful certifications.
7. **Demote Theorem 1 to a remark**, or state and prove it. Add proofs of Theorem 1b and of monotonicity in $\theta$.
8. **Qualify all per-draw intervals** as conditional on the 50 prompts, and add prompt-level intervals.
9. **Resolve the inconsistencies** m3–m6 and m8, define all terms, remove internal jargon, and add references.

### Additionally required for main conference / TMLR
1. At least one **completed** certification on $n\ge1{,}000$ distinct real prompts, with realized widths for both methods.
2. A real workload inside the predicted winning region, or a reframing as a negative-results paper.
3. Several prompt sources and judges, with a measured false-negative rate and inter-annotator agreement.
4. Ablations of ordering, suffix-max and the $n_1$ cap, plus Bonferroni and stratified baselines throughout.
5. A clear statement of technical novelty over existing exact two-parameter inversion.

**What would change my score.** Workshop edits 1–6 would move me to **7/10 (accept)** for the workshop. The main-track score depends mainly on completed real-data evidence and a corrected, sharper theory section.
