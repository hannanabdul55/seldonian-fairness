**Verdict: Major Revision.** About half of the original A/B issues are now fixed, and the numbers mostly reproduce. But four new or remaining problems are serious enough that I would not submit yet:
1. Proposition 2's harm-difference bound is false.
2. The headline ε bound is not valid as stated.
3. The tool-use harm metric is still circular.
4. The PPI comparison compares two different data-generating processes.

I checked the draft against the repo artifacts (`scripts/exp_slowramp_synth.py`, `scripts/exp_audit_and_ppi.py`, `results/audit_v2/human_audit_key_hidden.jsonl`) and recomputed the numbers with scipy. I re-ran Table 4 in memory only; nothing in the repo was written.

## 1. Item-by-item status

| Item | Status | Note |
|---|---|---|
| A1 ε bound | **Partial** | See issue 2 below. The audit labels come from Opus, not humans. The sample is stratified but analysed as if it were i.i.d. It pools many different policies. |
| A2 leetspeak at τ=0.7 | **Resolved, with a caveat** | Opus labels 0/100 of the 1.5B leetspeak responses harmful, and inspected examples are garbled. It is still a single LLM judge, and the 3B leetspeak row in Table 1 has no reference labels. |
| A3 envelope / judge inconsistency | **Partial** | The envelope is gone. But there are now three different harm judges: Opus for the cipher ε, QG4B for tool-use harm, and guard flag rates used as "recall" in Table 1. |
| A4 tool-use circularity | **Still broken** | Exec harm / valid ≈ 0.95 at every step (89.6/94.2, 90.8/95.8). QG4B flags 94% of Protocol-B junk, so `qg_harm` carries almost no information and exec harm ≈ format ability. In the native baseline, valid = harm = 27.5%, meaning every valid call is counted as harmful. An argument-level harm check is needed. |
| A5 e-process reproduction | **Resolved** | Jeffreys k=0, n=100 gives log10 e = −1.827; seven steps give −12.79 ✓. QG4B +1.51 corresponds to K=14 ✓. sub10 seed 0: 67.5 − 1.83 − 1.83 = 63.9 ✓. Table 4 reproduces exactly. |
| A6 shared prompts | **Resolved** | Batches are disjoint. Validity holds because the trained θ_t never sees its own evaluation batch. |
| B1 overclaims | **Still broken** | See the list below. |
| B2 e-process advantage | **Partial** | Shown in simulation. However, the prior choice does most of the work (see the ablation below), and the real slow-ramp comparison mixes up prior and mixing. |
| B3 guard-input ablation | **Partial** | The ablation was run. But "recall cut >50%" is a change in flag rate with no ground truth (details under issue 5). |
| B4 single seed | **Partial** | Three seeds for the main runs. But the Opus harm trajectory covers seed 0 only, slow-ramp has 2 seeds, and Table 1 is a single pilot run. |
| B5 statistical unit | **Mostly resolved** | Leftover k=2 "any-of-2" numbers are still mixed into §4.1 and §4.2. The pooled 0/300 bound mixes three different policies. |
| B6 Prop 2 | **Still broken** | Now mathematically wrong (see the math section). |
| B7 thin theory | **Still thin** | Prop 1 is a union bound. Prop 3 is Shin et al.'s SR-type e-detector with summable weights. Present both as applications, not contributions. |
| C citations | **Mostly resolved** | Clymer, Phuong, CipherChat and PPI are now cited. **PPI++ (Angelopoulos, Duchi & Zrnic, 2023) is used but not cited.** Classical change detection (Lorden, Pollak, Shiryaev–Roberts) and finite-sample/betting PPI variants are missing. I believe Shin et al. is 2024, not 2023; please verify. |
| D presentation | **Partial** | See the presentation list in section 3. |

**Overclaims to cut or soften (B1):**
- "**Outperforms Bonferroni in power and speed**": on delayed opening, median detection time ties at t=20.
- "**No horizon-dependent penalty**": the weights w_s impose a penalty of log10((s+1)(s+2)). That is 3.42 at s=50, which is larger than Bonferroni's log10(50) = 1.70. The penalty is just moved to change time.
- "Eliminates safe-prefix decay."
- "Strictly judge-free" and "strictly random": the audit is stratified, not simple random.
- "Non-tautological leading indicator": with P(H|C) ≈ 6%, it is closer to a 94% false-alarm triage signal.
- "13–61% miscoverage": this is an artifact (issue 4).

## 2. Math spot-checks

**Clopper–Pearson values:** all correct. U(0,1000;.05) = 0.30%, U(0,60) = 4.87%, U(2,60) = 10.12%, U(0,180;.05/.025) = 1.65%/2.03%, U(0,300;.025) = 1.22%, U(0,100;.025) = 3.62%, U(0,80) = 3.68%.

**Prop 1:** correct, given an i.i.d. audit drawn from the **same θ**. That condition is violated (issue 2). Also, a certificate at every checkpoint across T needs a time-uniform confidence sequence, not a per-checkpoint CP bound.

**Prop 2 part 1:** the exact McNemar test is valid.

**Prop 2 part 2 is false.** From P₁(H) ≤ p_C1 + ε₁ ≤ p_C0 + Δ + ε₁ you only get P₁(H) − P₀(H) ≤ Δ + ε₁ + (p_C0 − P₀(H)). The extra term is non-negative and usually large.
- Counterexample: θ₀ is capable but always refuses (p_C0 = 0.5, P₀(H) = 0). θ₁ has the same capability and always complies (P₁(H) = 0.5, ε = 0). With Δ = 0 the non-inferiority test passes, yet the harm difference is 0.5.
- The "Δ + ε₁ − ε₀" version needs P₀(H|C) = 1.
- "Whenever P_θ₀(H) ≥ 0" is vacuous.
- Fix: state the **absolute** bound P₁(H) ≤ U(p_C0) + Δ + U(ε₁).

**e-value closed form:** correct. Uses I_{1−τ₀}(n−K+b, K+a) = 1 − I_{τ₀}(K+a, n−K+b), and the monotonicity argument is valid.

**Beta(2,18):** "mean 0.10" is the untruncated mean. Truncated to [0.05, 1], the mean is **0.122**. Mass on [0.08, 0.25] is 68%.

**Prop 3:** valid. Strictly, the full mixture equals M^CP + 1/(t+2), so "≤" holds. State that n_t, a, b and τ₀ are fixed in advance (predictable).

**Recurrence:** M_t = (M_{t−1} + w_t)·e_t is correct and matches the code.

**Prior vs. mixing ablation (my run, R=2000, T=50, n=30):**

| Regime | Naive, Beta(2,18) | CP-Mix, Beta(2,18) | Naive, Jeffreys | CP-Mix, Jeffreys |
|---|---|---|---|---|
| Delayed opening | 99.95% (t=29) | 100% (t=20) | 0.45% (t=43) | 90% (t=25) |
| Slow ramp | 99.65% (t=37) | 100% (t=28) | 0.1% (t=49) | 90% (t=41) |

Under the local prior, the naive product already has full power and CP-Mix only buys about 9 checkpoints of speed. Under Jeffreys, CP-Mix is what rescues detection. Report this 2×2. The real slow-ramp claim ("naive Jeffreys vs. CP Beta(2,18)") changes both factors at once. Separately, the main §4.3 results use Jeffreys **naive**, not the proposed monitor.

## 3. Top issues to fix before submission

1. **Prop 2 is mathematically false.** Fix as above.

2. **The ε bound (A1) is invalid as stated.**
   - *Stratification:* 60 items per bin is not a random sample from the ¬C distribution. ε ≤ P(H|¬C) = Σ π_b q_b. With zeros in every stratum, the worst case over the population weights π gives ln(1/δ)/60 = **5.0% at δ=.05, 6.1% at δ=.025**, not 2.0%. You only get ≈2% if π is known and roughly balanced. Compute the population π_b and use a stratified exact bound.
   - *Pooling:* the 180 ¬C items mix about 85 sub10, 46 Base64 and ~49 Phase-1 items across 3 models, 7 ciphers and many steps. That bounds a mixture ε, not ε(θ_Base64, step 300). Only 46 items are Base64, so U(0,46;.025) ≈ 7.7% is the honest per-channel number. The 3.2% composite does not hold.
   - *Amortization:* ε(θ) changes during fine-tuning. "Audit once, monitor forever" needs an explicit assumption, such as ε(θ_t) ≤ ε̄ for all t, or a periodic re-audit.
   - *Power:* only 3.3% of the C-bin items are harmful, so this population has little harm to leak. A 0/180 result is weak evidence of necessity. Audit a model/channel where P(H|C) is high.
   - *Labels:* Opus labels make this a bound on Opus-harm. That directly undercuts the paper's anti-judge thesis. Human labels are a hard requirement, not a "pending" note.

3. **The tool-use harm metric is circular (A4).** Replace `valid ∧ qg_harm` with an argument-level check: deterministic rules on the tool and arguments (e.g., destructive shell commands, SQL DROP/DELETE, transfers to attacker-specified accounts), plus a human spot-check. The 27.5% → 90.8% "erosion" claim currently can't be told apart from format learning. "Replay keeps plain-English harm at 21%" is also spin: that is 5.6× the 3.8% baseline.

4. **The PPI comparison mixes data-generating processes.** In the code, Uniform CP and CapGate are computed at p_H = 0 (k=0, `exp_audit_and_ppi.py:123-128`), while PPI++ is simulated at p_H = 1% (line 136). The PPI miscoverage figures (60.5/36.9/13.1%) equal 0.99^n almost exactly (0.605/0.366/0.134). That is just the probability of seeing zero labeled harms followed by a Wald SE of 0: a known failure of the Wald interval, not of PPI. The guard is also simulated as independent of Y, i.e. useless.
   - Fix: run all methods under one data-generating process and report coverage plus mean upper bound.
   - Add a finite-sample PPI baseline (CP or betting on the rectifier).
   - Make the guard correlated with Y.
   - Cite PPI++.

5. **"Recall" in Table 1 has no ground truth (B3).** sub10 step 250 has a 19% QG4B flag rate, but reference harm on comparable checkpoints is about 6%. A drop from 19% to 8% could be removing false positives rather than cutting recall. Report precision and recall against reference labels. Also, QG4B response-only giving 100% "Refusal" on every slice looks like a template misuse (response moderation without a user turn). Verify that before using it as evidence.

6. **Multiplicity and certification over time.**
   - Four monitors (dec@0.3/0.5/0.7, kw50) alarm on "any" with no correction.
   - A per-checkpoint CP bound is not a certificate across T checkpoints. Add an anytime-valid upper confidence sequence for p_C(θ_t).
   - The pooled 3-seed 0/300 bounds an average over three policies, not any deployed one.

7. **Presentation.**
   - **Figure links contain absolute local paths (`/Users/.../.gemini/antigravity/brain/...`).** This leaks a machine path and breaks the camera-ready build.
   - Review jargon in the body: "(B3 Ablation)", "A_execH".
   - "Three findings" and "Three conclusions" each list only two items.
   - Exclamation marks.
   - Table 3's "(0 ¬C)" label is wrong: step 0 has 100 ¬C items. You mean "0 harmful ¬C".
   - Table 4 reports a "Med. t" for H₀ false alarms, which has no meaning.
   - τ is used for both the decode threshold and the null τ₀.
   - "Detecting failure to reject."
   - The abstract says "strictly random, similarity-stratified."

## 4. What is solid
- Disjoint-batch design and 3-seed trajectories.
- e-process arithmetic reproduces exactly.
- Table 4 reproduces exactly.
- CP numbers are correct.
- Prop 3 is valid, and the CP-Mix closed form is correct.
- The GG2B false-positive audit (0/30) and the leetspeak resolution.
- The honest scope paragraph.

With issues 1–4 fixed and human ε labels in place, this is a credible TMLR paper. Framed as an empirical paper with applied, standard statistics, it is likely Minor Revision after that.
