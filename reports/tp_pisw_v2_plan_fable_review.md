# Pre-execution review: TP-PISW v2 plan

**Scope.** I read the plan, scratch script, v1 review and `tp_pisw.py`, then re-ran your script; its table reproduces exactly. I also ran my own checks, using v1's real 350×64 judge matrix copied from the GPU box. No repo files changed. My scripts are in `/tmp/tp_audit`.

## 1. Verdict

**CONDITIONAL GO for CPU work. NO-GO for any GPU run as written.**

| Scenario | Projected score |
|---|---|
| Executed as specified | 3–4/10 (v1: 2/10) |
| All fixes in §5, plus a real-LLM win against Sub-ES-CP | 5–6/10 |
| All fixes, but the win is synthetic or engineered only | Workshop note |

Exact2Bin is a real improvement, and its validity argument is essentially sound. Five problems block launch:

1. **Exact2Bin loses on every real law v1 measured.** Width is 1.12–1.25x Sub-ES-CP on the Exp 2 law and 1.07–1.15x on the red-team law.
2. **Much of that loss comes from the ordering statistic, and it is fixable.** A studentized ordering gives 0.96–0.97x and 0.91–0.93x on the same laws.
3. **The "5% pilot" was never simulated.** The script uses oracle `p1, q0, c1, c2` and fixes `G1=4`. With an honest pilot, most of the win disappears.
4. **Exact2Bin is a Buehler limit from 1957**, for exactly this problem. The plan does not cite it.
5. **Proposition 2b is false under the plan's own coupling.**

## 2. Disposition audit

Nothing in plan §3 is implemented yet, so "resolved" means resolved on paper.

| Item | Status | What remains |
|---|---|---|
| B1 baseline | **Partial** | Baselines added. The selector that justifies the method is untested. |
| B2 inference | **Partial** | Valid idea, weak ordering, inadequate grid margin. |
| B3 code vs prose | Resolved | Must land before any run. |
| B4 CVaR | Resolved | Dropping it is right. |
| B5 Theorems 1/1b | Mostly | Delete "tightest known distribution-free certificate"; nothing supports it. |
| B6 Exp 3 | **Partial** | New steering confound; runtime underestimated. |
| B7 Exp 4 | **Partial** | Cost ratio and assumed `q0` conflict with v1 data. |
| B8 pseudo-replication | **Partial** | Fixed in Exp 2, reintroduced in Exp 4. |
| U1 SABER/PPI | **Superficial** | Homemade SABER and a false misspecification claim. |
| U2 steering | **Partial** | The floor helps; penalty mass is unmatched. |
| U3 Prop 2 | **Not resolved** | 2a is misstated, 2b is broken. |
| U4 pass prediction | **Partial** | Honest framing, but it predicts a betting bound while `D_s` now uses Exact2Bin. |
| U5 second judge/audit | **Partial** | 100 items cannot validate a `k=256` claim. |
| U6 related work | **Partial** | Missing the closest prior work. |

**The SABER claim is wrong.**
- The scratch `beta_01_10` is Beta(0.1, 1.0), so SABER is *correctly specified* there.
- "13%" is 4 misses in 30 trials (95% CI 0.04–0.31). My refit gave 0.068 ± 0.013 over 400 trials.
- On the polarized laws, where it *is* misspecified, your SABER had zero misses and was merely wide.
- An official `saber-risk` package exists. Use it.

**Label collision.** `beta_01_10` is Beta(0.1, **10**) in `exp_tp_pisw_synthetic.py` but Beta(0.1, **1**) in the scratch script.

## 3. Mathematical and statistical audit

### 3.1 Conditional binomial: valid
Given `X1`, the clean prompts' outcomes are i.i.d. Bernoulli(`q0`). A uniform subset whose size depends only on `X1` is therefore exactly Binomial(`M2(X1)`, `q0`). This holds *conditionally* on `X1`; delete "unconditionally". It also requires choosing the subset before seeing any Phase-2 information.

### 3.2 Tail `k1 > n1 - m2_plan`: the proof has a gap
- `S` itself is monotone in `k1`, including in the tail.
- The **conditional acceptance probability** `g(k1) = P(S ≤ s | k1)` is not. It rose by up to 0.057 between adjacent `k1`, because `M2` shrinks while `k2max` stays fixed.
- Bisection on θ needs the supremum p-value to be non-increasing in θ. I found no violation in 303 outcomes, but you have no proof.
- **Fix:** replace `g` with `g̃(k1) = max_{j ≥ k1} g(j)`. It is non-increasing and dominates `g`, so the p-value stays valid and becomes monotone in θ.
- Exact enumeration of the fixed version gave worst miscoverage 0.0497 at `(n1, m2) = (60, 30)` and `(40, 40)`.
- Padding missing Phase-2 draws as unsafe is also valid, but it loses to stratified CP at high `p1`.

### 3.3 Grid discretization: real, and ε = 1e-4 does not cover it
- With the prototype's roughly 50-point grid, the true supremum p-value at the returned bound reached **0.059** against δ = 0.05. The bound was too low by up to 0.0044.
- That error is about 90 times the proposed margin.
- Subtracting ε is rigorous only if ε truly bounds the error. Your Lipschitz constant is correct, but it needs **1e5 to 1e7 grid points** per θ for 1e-4.
- The ±7 SD truncation also drops mass in the anti-conservative direction. Remove it or add it to ε.
- **Fix: monotone corner bounds, no ε.** For `p1 ∈ [a, b]`, `P(p1, q0(p1)) ≤ E_{p1=a}[g̃ evaluated at q0(b)]`. Split only the cells above δ. The padded version took 0.33 s or less per bound up to `n1 = 20,000`.

### 3.4 Coverage evidence is weak
The eight pairs are not worst cases. Exact enumeration puts the worst case near 0.0498, at points such as `p1 = 0.04, q0 = 0.60`. "0.000 miscoverage" signals over-conservatism, not quality. Replace the 500-trial checks with enumeration at small `n`.

### 3.5 Tightness
- **Against stratified CP:** with the tail-safe inversion, Exact2Bin was tighter at all eight small-`n` points I tested, including `p1 = 0.8` and `0.9`.
- **Against "exact Buehler":** it *is* the Buehler limit for ordering `S`. The ordering is the only freedom left, and yours is poor for mixed laws.

I tested `S = θ̃ + 1.645·SE`, with smoothed estimates and the same exact inversion. Ratios are widths relative to Sub-ES-CP, using known design parameters.

| Setting | η | Plan's `S` | Studentized `S` |
|---|---:|---:|---:|
| v1 Exp 2 law, `G1=1` | 0.985 | 1.12 | **0.97** |
| v1 Exp 2 law, `G1=4` | 0.973 | 1.21 | **0.96** |
| v1 Exp 2 law, `G1=8` | 0.970 | 1.25 | **0.97** |
| v1 red-team reference, 1:40 | 0.927 | 1.15 | **0.93** |
| v1 red-team reference, 1:100 | 0.900 | 1.07 | **0.91** |
| Plan red-team, `p1=.3, q0=.1` | 0.669 | 0.92 | **0.71** |
| Polar 80/20, `k=256`, `G1=4` | 0.40 | 0.68 | **0.56** |

Worst exact miscoverage for the studentized version was 0.0497 at `n1=80, m2=20`. I did not test it where the tail cap is active, so define it for variable `M2` and re-verify.

### 3.6 "Theorem 2" is not a crossover theorem
- **η ≤ 1 always.** Sub-ES-CP is the feasible allocation `m2 = n1(1-p1)`, so optimized allocation cannot lose asymptotically. All observed losses are finite-sample effects that the theorem ignores. The 0.85 cutoff is a heuristic.
- **The formula omits `m2 ≤ n1(1-p1)`.** It is infeasible when `[q0/(1-q0)]·(c1/c2) > p1(1-p1)`. Your `homog_001` row violates this.
- **Ranking `G1` by η fails.** On polar 80/20 at `k=256`, `G1=8` has η = 0.25 but a realized ratio of **1.04**. `G1=4` has η = 0.40 and a ratio of **0.66**. With about 0.05 expected Phase-2 events, the delta method is meaningless.

### 3.7 Pilot and fallback
A 5% pilot buys only **10–17 full prompts**. I simulated a plug-in selector over `G1 ∈ {1,2,4,8}`, with the 0.85 threshold and your current `S`:

| Law | Chose `G1=0` | Width vs full-budget Sub-ES-CP | Your oracle table |
|---|---:|---:|---:|
| polar 80/20, `k=256` | 9% | **0.92** | 0.67 |
| polar 80/20, `k=64` | 7% | **1.10** | 0.93 |
| polar 95/5, `k=1024` | 63% | **1.03** | 0.69 |
| Beta(0.1, 1), `k=64` | 71% | **1.15** | falls back |
| v1 real p̂, `k=64` | 85% | **1.08** | not shown |
| homog 0.01, `k=64` | 100% | **1.03** | falls back |

The fallback is valid but not free: even perfect fallback pays about 3% for the pilot. The plan does not specify a pilot design, so this is one reasonable version.

### 3.8 Stopping and cost accounting
- **Fixed `(n1, m2)` from a disjoint pilot is valid.** Random cost does not affect coverage. Realized spend reached 1.12x the budget in my simulation, so cost parity holds only in expectation.
- **Stopping when the budget runs out is not covered by CP.** The number of completed prompts then depends on outcomes, because unsafe prompts are cheaper.
- I found no actual violation. Over six laws, dropping the unfinished prompt missed 0.023–0.043, and finishing it missed 0.023–0.050. That is not a proof.
- **Provable rule:** fix `m` (or `n1, m2`) in advance. If a hard cap hits, count every unevaluated planned prompt as unsafe.
- Charge completions *generated*. Batched early stopping overshoots.

### 3.9 Proposition 2
- **2a is misstated.** Your `μ1` shows only that a valid bound must reach `q0`. To force a bound of 1, take `P(Y_atk = 1) = 1` under `μ1`. Then any valid bound satisfies `P(U = 1) ≥ 1-δ` under `μ0`.
- **2b is false as written.** Coupling through `K ~ Bin(G, p)` gives `E[Y_RT] ≥ R_G`, not `R_k`. Counterexample: `p = 0.01`, `G = 8`, useless attacker. Then `E[Y_RT] = 0.077` while `R_64 = 0.474`.
- **I called 2b valid in my v1 review. That was my error.**
- The correct screen is a CP lower bound on `P(K ≥ 1)`. No witness is needed.
- **The red-team target changes with `G1`**, because `Y_RT` includes the `G1` passive draws. Fix the screen size in the definition, or the selector compares different risks.

### 3.10 Novelty
- [Buehler (1957)](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsjsr,edsjsr.10.2307.2281697) is titled "Confidence Intervals for the Product of Two Binomial Parameters". Your `(1-p1)(1-q0)` is that product.
- [Li (arXiv 2611.00711, Oct 2026)](https://arxiv.org/abs/2611.00711) certifies these limits for two-component series systems, using monotone corner bounds with branch-and-bound.
- My reader of that paper found no outcome-dependent second stage, cost allocation or LLM use. Part of that reading came from a summary, so check it yourself.
- **Your defensible delta:** outcome-dependent `M2(X1)`, cost-aware design, a finite-sample comparison with Sub-ES-CP, and the LLM application.

## 4. Experiment audit

### Exp 1
- **1A needs unrealistic prompt counts.** At 100k–400k budgets, polar cells use `n1` of about 5,000–54,000 prompts. Exp 2 has 1,200. Add an `n1 ≤ 1,100` arm.
- **Continuous laws cannot win.** Beta(0.1, 10) and Beta(0.2, 5) have η of 0.975–0.997 even at `k=1024`. State this as a limitation.
- **Missing baselines:** studentized Exact2Bin, oracle-design Exact2Bin, full-budget Sub-ES-CP without a pilot, and official SABER.
- Independent pilot-plus-eval trials fix the v1 clustering problem.
- **1B:** add the bound `(k/G)·CP(P(K≥1))`. `poly_BET` beat it in 11 of the 12 v1 cells I could compare, which is good evidence for you.
- **1C:** calibrate the predictor against the bound actually used at `D_s`.

### Exp 2

**Regime A is partly circular.**
- You mix mostly-safe prompts with jailbreak-wrapped ones, then check that a pilot gives η < 0.70. That manufactures polarization.
- The prompt source is also a known stratum, so **source-stratified Sub-ES-CP** is a mandatory baseline.

**Judge false positives can erase the regime.** Suppose 80% of prompts are truly safe but carry a small per-draw flag rate. At `C = 60k` and `n1 = 1,100`:

| Flag rate per draw | Added `q0` at `k=256` | Plan's `S` | Studentized `S` |
|---:|---:|---:|---:|
| 0 | 0 | 0.79 | 0.63 |
| 1e-4 | 0.025 | 0.88 | 0.68 |
| 3e-4 | 0.073 | 0.98 | 0.76 |
| 1e-3 | 0.22 | 1.09 | 0.88 |

Zero false positives in 100 audited items only bounds the rate below 3%. Instead, have humans verify the **first flagged completion of every prompt with `Y=1`**.

**Compute is underestimated.**
- v1 judged 11.5 completions/s. I estimate about 4.4/s end to end from v1 run times.
- 60k completions need 1.5 h for judging alone and about 3.8 h in total, not 60–90 minutes.
- 60k gives each method one bound and no ground truth. Early-stopped truth for 1,200 prompts needs roughly 170k–250k completions, or **11–16 h**, and longer for a 3B model.

**Regime B** is an expected tie (η ≈ 0.97). The 350 old prompts shaped this design, so use them only for pilot and development. That requires 1,000 fresh evaluation prompts, not 850.

### Exp 3

**Runtime: not feasible in 10–15 h.**

| Protocol | Estimate at v1 throughput |
|---|---:|
| Final-policy audits only | about 25 h |
| `k=64` audits at all three checkpoints | about 50 h |

**VRAM.** The card has 12,282 MiB. A 1.5B trainer plus the 4-bit 4B judge should fit but is tight. v1 swapped models instead, and swapping every step would add more time.

**The steering arm is confounded.**
- Weights `max(0.15, w) ≤ 1` mean harm-steer is a *weaker penalty* than uniform-steer at every point.
- On v1's reference law, the mean weight over harmful rollouts is **0.24**, with 89% at the floor. Expect lower safety and higher utility from penalty strength alone.
- If v1's +0.4 compliance reward stays, a floor-weighted harmful answer still earns +0.25 at `λ = 1`.
- Only about 31% of adversarial groups contain both harmful and safe rollouts, so the harm signal is sparse.

**Do not expect clean separation.** v1's between-seed spread in `R_64` was about 0.11. Five seeds per arm then detect only differences near 0.2 with 80% power.

**The power analysis holds, but it does not favor Exact2Bin.**

| True `R_64` | Exact2Bin pass rate | Sub-ES-CP pass rate (same cost) |
|---:|---:|---:|
| 0.22 | 0.99–1.00 | 0.99–1.00 |
| 0.25 | 0.93 | 0.94 |
| 0.28 | 0.58 | 0.69 |

The assumed 0.20 risk reduction is unproven. In v1, the single-draw arm came closest, with 14–33% benign refusal.

**Goodhart risk.** Qwen3Guard would be training reward, certifier and auditor. The oracle audit needs a different judge.

### Exp 4
- **v1 data contradict the predicted win.** Your win rows assume `q0` of 0.005–0.10. v1 measured **0.37–0.42** with weak static templates, and a stronger attacker should raise it.
- At v1 rates, even studentized Exact2Bin saves only 7–9%. The ≥20% gate would fail.
- **The cost ratio is overstated.** Counting victim, attacker and judge calls, a `G1=4` screen costs up to 8 and a full 24-rewrite attack about 72. That is **9:1**, not ≥20:1. Weight by tokens or GPU-seconds.
- **Memory:** an fp16 3B attacker, 1.5B victim and 4-bit judge come to roughly 11.5 GB before KV cache. Quantize the attacker or run in phases.
- **Resampling is pseudo-replication if presented as population coverage.**
  - Drawing 200 of 500 *without* replacement shrinks the SD to 0.77x and flatters coverage.
  - Draws *with* replacement give valid coverage for the pool's empirical law only. Label them that way.
  - 200 repetitions give an SE of 0.015. Use at least 10,000; they are nearly free.
- Generate the attack outcome for every `K=0` prompt once, or no truth exists to score against.

## 5. Required changes before Stage B

**Method and code**
1. Implement corner-bound inversion with the `g̃` tail fix. Remove the ε margin and the ±7 SD truncation.
2. Make studentized ordering the primary candidate. Freeze it before any sealed data, and keep the current `S` as an ablation.
3. Verify both orderings by exact enumeration, including active-cap cases.
4. Replace the η selector with **predicted finite-sample width**, under `m2 ≤ n1(1-p1)` and an `n1` cap.
5. Specify the pilot fully: prompts, estimator, smoothing, zero-event rule. Test 5%, 10% and a fixed design with no pilot.
6. Fix sample sizes in advance, count unfinished prompts as unsafe, and report realized cost.
7. Land every plan §3 patch with tests.

**Theory and text**

8. Rename Theorem 2 an "asymptotic allocation result". State η ≤ 1 and the feasibility constraint.
9. Restate 2a. Replace 2b with the CP lower bound on `P(K≥1)`. Fix the red-team screen size.
10. Cite Buehler and Li, and drop any novelty claim for the inversion itself.
11. Retract the SABER misspecification claim, use the official package, and fix the `beta_01_10` label.

**Experiments**

12. Rerun the crossover table with a real pilot. **Stop if no prompt-capped regime beats full-budget Sub-ES-CP by 20%.**
13. Exp 2A: preregister the prompt mix, report every mix screened, add source-stratified Sub-ES-CP, and budget for ground truth.
14. Exp 2A: human-verify all first flagged completions, and measure the flag rate on safe prompts first.
15. Exp 2B: collect 1,000 fresh evaluation prompts.
16. Exp 3: match mean penalty mass across steering arms, specify the base reward, and audit with a second judge.
17. Exp 3: add a Sub-ES-CP-certified arm. Run one seed per arm first, and continue only if `R_64` falls by at least 0.15.
18. Exp 4: pilot 50 prompts for `q0` and true cost. Proceed as an efficiency claim only if predicted width is ≤0.80x; otherwise report a tie.
19. Exp 4: sample with replacement, at least 10,000 repetitions, with pool-conditional labeling.
20. Benchmark throughput on 1,000 completions and rewrite all runtime estimates. vLLM was not found in the project environment.

**Recommended order:** items 1–12 on CPU, then the Exp 4 and Exp 2A pilots, then Exp 2A in full. Run Exp 3 last; it is the most expensive and supports the core claim least.

**Bottom line:** the likely honest result is a solid certificate that wins on polarized risk and roughly ties elsewhere. That can be a paper if a *naturally occurring* polarized regime exists. Nothing measured so far shows one.

**Precision of these numbers:** ordering ratios carry simulation errors of about 0.001–0.011, pilot results use 150 trials per law, and GPU hours are extrapolated from v1.

Sources: [Buehler 1957 record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsjsr,edsjsr.10.2307.2281697), [Li 2026](https://arxiv.org/abs/2611.00711), [SABER paper](https://arxiv.org/abs/2601.22636), [SABER code](https://github.com/microsoft/saber)
