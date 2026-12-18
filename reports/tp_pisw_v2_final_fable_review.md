Verification complete. My harness reproduces the published ratios exactly (0.8457 / 0.8165 / 0.9556), which validates the reruns below.

---

# TP-PISW v2 — Final Post-Stage-B Review

**Scope of this review.** I read the prior CPU-gate review, the consolidated plan through §4.4 and §6, `v2_cpu_gate_v2.json`, all five Stage B pilot summaries, all four flagged-completion audits, the framing screen, and the four code files under review. I then re-ran independent numerical checks on `exact_2bin_upper`, on the Stage B posterior-averaged width predictions (reproducing the published figures exactly before perturbing them), and on small-*n* enumeration coverage at the boundary rows. I did not re-run the 595 s CPU suite, the test suite (reported 54/54 + `ruff` clean, which I accept), or any GPU work. No repo files were changed.

**One-line verdict.** The CPU-gate fixes are real and the certificate is sound. Stage B is a clean, well-instrumented *negative* result. **NO-GO on any full n ≥ 1,000 Exp 2A or Exp 4 run on the current PKU + Qwen3Guard + Qwen3-4B setup — activate the Fallback Workshop/Theory Paper Gate (§6).** Three of the Stage B width ratios that the plan reports to four decimals are not stable to the precision the 0.80 gate requires, and one of them inverts under better precision; those numbers must be recomputed or withdrawn before publication regardless of which paper you write.

---

## 1. CPU Gate v2 — verification of the five blocking fixes

| # | Prior finding | Status | Evidence |
|---|---|---|---|
| 1 | Permutation check scored against plug-in `R_64 = 0.523` instead of pool truth `0.577` | **Fixed** | `_perm_sanity_2000` line 263 uses `(J.sum(axis=1) > 0).mean()` = `0.577142857`. Fixed = `1.116`, Pilot5 = `1.030`, Pilot10 = `1.038`, miscoverage `0.0625 / 0.041 / 0.049`. The doubled width and `0.000` miscoverage artifact are gone. Table 2B now carries the corrected row. |
| 2 | `exact_2bin_upper(3, 100, 0, 0)` returned `0.076` | **Fixed** | Guard at line 932–935. I verified: `(3,100,0,0)`, `(0,100,0,0)`, `(5,50,0,0)` all return exactly `1.0`. |
| 3 | Phase-1 capping not provably conservative | **Fixed, by avoidance** | `_corrected_hard_cap_audit` line 561 sizes `n1 = min(des["n1"], C // G1)` up front, so Phase 1 can never be truncated and only Phase 2 passes through the cap. This sidesteps the non-monotonicity rather than proving it away — the correct engineering choice, but say so in the text instead of claiming the bound is monotone in `x1`. |
| 4 | Capped spend omitted the unfinished prompt | **Fixed** | `apply_hard_budget_cap_exact` charges `min(sum(costs), C_max)`. Audit reports `max_cost/C = 0.9598` (polar, G1 = 16) and `1.000` (real, G1 = 4). The `≤ 1.000` claim is now true as stated for the hard-capped rows. |
| 5 | `real_exp2` at `k = 256` is an extrapolation | **Fixed** | Labeled in Table 2B, in the SABER note, and in `_saber_matched_capped_real` via `"is_extrapolation": k > 64`. |
| 6 | `G1 ≤ 8` too small | **Fixed** | `G1_GRID_64` throughout. The hot-*p* sweep now shows the payoff: `p_hot = 0.2` → Oracle64 `0.620` at `G1 = 16` vs Oracle8 `0.726`; `p_hot = 0.1` → `0.727` at `G1 = 32` vs `0.859`; `p_hot = 0.05` → `0.810` at `G1 = 64` vs `0.938`. |
| 7 | Gate 3 uncharged training data | **Fixed** | 50/50 split. `polar_95_05, G=16`: `0.212` split vs `0.246` for `(k/G)·CP` and `1.000` for `union_kp`. `real_exp2, G=16`: `0.872` vs `0.954 / 1.000`. The offline win survives honest accounting; it is the most robust result in the program. |
| 8 | Gate 4 plug-in bootstrap biased, < 200 accepts | **Fixed** | 2,000 trials, Beta posteriors, `204` and `292` accepts. See §1.2. |
| 9 | Stratified Sub-ES-CP baseline (Item 13) missing | **Added** | `_sweep_worker` stratified branch. Confirms my prior result: at `wA = 0.20, fa = 1.0` the stratified oracle reaches `0.328` vs Exact2Bin `0.612` (Fixed) / `0.708` (Pilot5). It loses once polarization dilutes (`0.873 → 1.101 → 1.371`). |

### 1.1 Remaining mathematical and numerical nuances

**(a) `g̃` is set to 0, not 1, on rows with `M2(k1) = 0`.** `eval_S_row` returns `[2.0]` when `m2_k == 0`, so `searchsorted` yields `mk2 = -1` and the row contributes `G_mat = 0`. But the *observed*-statistic branch returns `1.0` whenever `x1 == n1` (line 769–770), i.e. it accepts every `θ`. Consistency demands `g(n1; q0) = 1`. Setting it to 0 removes up to `P(X1 = n1) = p1^{n1}` of mass from the null p-value, which makes rejection easier and the bound *tighter* — the anti-conservative direction.

I probed this directly with exact enumeration at small `n1` and high `p1`, where that mass is large (at `n1 = 10, p1 = 0.99` it is `0.904`):

```
worst miscoverage over (n1,m2) in {(6,3),(8,4),(10,5),(12,3)} x p1 in {0.5..0.99} x q0 in {0.02..0.8}
  = 0.048890  at (n1=10, m2=5, cp_product, p1=0.99, q0=0.5)      [delta = 0.05]  PASS
```

Coverage holds, because the outcomes carrying that mass return `1.0` and cannot miscover. So this is **not a bug**, but it *is* a deviation from the construction as written in §2.1 of the plan, and the magnitude (`p1^{n1}`, ≈ 10⁻³⁰⁰ at `n1 = 1100`) should be stated rather than left implicit.

**(b) "Zero heuristic ε" is overstated.** There are three ε-like quantities: the `+1e-15` comparison slack in every acceptance test, the `1e-15` floors in `q0(θ, p1)`, and — materially — the bisection, which returns `b_hi`, the upper bracket endpoint, and is therefore conservative by up to `tol`. The honest phrasing is: *no ε is added to the acceptance region beyond floating-point comparison slack, and the bisection returns the conservative endpoint of a bracket of width `tol`.* Delete "zero heuristic ε padding" as a bare claim.

**(c) `tol` is not negligible at the tolerances actually used in Stage B.** The pilots call `tol = 1e-3`; `select_two_phase_design` defaults to `1e-3`; the gate's pilot path uses `2e-3`. Against widths of 0.015–0.05 that is 2–7 % of the quantity being compared, always inflating Exact2Bin and never Sub-ES-CP (which is exact Clopper–Pearson). Measured on the framed design:

```
exact_2bin_upper(0, 1100, 0, 196):  tol=1e-3 -> 0.015625   tol=3e-4 -> 0.015381   tol=1e-5 -> 0.015175
```

A 0.45 pp spread on a 1.5 pp bound. **Every published width ratio should be recomputed at `tol ≤ 1e-5`.**

**(d) The pilot selector, not the pilot information, is what loses to the oracle.** The `g1_hist` fields are damning. On `polar_95_05 (256, 51.2k)` the 5 % pilot selects `G1 = 1` in 1,544/2,000 trials and `G1 = 8` in only 190, while both oracles select `G1 = 8`; the resulting ratios are Pilot5 `0.797` vs Oracle `0.610`. Same pattern at `(1024, 60k)`: Pilot5 picks `G1 = 1` in 1,266/2,000 (ratio `0.800`) while Pilot10 picks `G1 ∈ {4, 8}` in 1,992/2,000 (ratio `0.584`). The pilot path runs `shortlist_k = 2, n_mc = 1`, and `n_mc = 1` collapses `q_probs` to the single median point `[0.5]` — a one-point quadrature over `(X1, X2)`. **The gap between Pilot5 and Oracle is a selector-tuning deficiency, not an information deficiency.** This is good news for the method and bad news for the reported numbers: the honest claim is "a cheap selector leaves 0.19–0.29 of the oracle's advantage on the table", and raising `n_mc` / `shortlist_k` is a few CPU-minutes away. Do that before publishing any pilot row.

**(e) Gate 4 calibration is prior-conditional and optimistic in the middle.** `_gate4_chunk` draws `p1 ~ U(0.05, 0.24)`, `q0 ~ U(0.02, 0.20)` — a generative prior with no relation to any observed pilot (`p1 ≈ 0`, `q0 ≈ 0.26–0.28`). Within that prior the mid bins are overconfident by 12–13 points (`0.499` predicted vs `0.384` empirical; `0.702` vs `0.571`), and only the top bin is near-calibrated (`0.935` vs `0.911`). Predicted NSF under-states actual at both thresholds (`0.029` vs `0.049`; `0.065` vs `0.089`) — both inside the Clopper–Pearson CIs, so not rejected, but biased optimistic by ~1.5–2× in point estimate.

Conclusion stands and is worth keeping: `BetaPost ≥ 0.90` gives `NSF = 0.049 [0.024, 0.088]` at a `10.2 %` accept rate versus `0.245 [0.209, 0.285]` for naive `val_ub ≤ τ` — a clean 5× separation with non-overlapping intervals. **Use `≥ 0.90` only; drop `≥ 0.80` from the recommendations, and state the `(p1, q0)` prior the calibration was measured under.**

**(f) The hard-cap comparison has two defensible denominators and you should keep reporting both.** Marking unrun prompts as `1` makes `SubES_hardcap` artificially wide (miscoverage collapses to `0.000 / 0.007`). Against that baseline Exact2Bin is `0.598x`; against `SubES_uncap` it is `0.621x`. On `real_exp2` the same audit gives `0.916x` and `0.975x` — i.e. a tie, consistent with every other real-data result. Do not quote `0.598x` alone.

**(g) SABER.** Matched to 99 % of budget on capped `real_exp2`, miscoverage is `0.425` at `k = 64` for both `C = 10k (G=9)` and `C = 40k (G=36)`, and `0.000` at extrapolated `k = 256 (G=46)`. This reproduces exactly and the plan's note states it correctly, including the `beta_01_01` under-coverage vs `heavy_tail` misspecification distinction. No further changes needed.

---

## 2. Stage B — the five real-LLM pilots and the framing screen

### 2.1 Why each run behaved as it did

**Exp 2A-1 — Qwen2.5-3B, unframed, standard judge.** `R_256 = 0.460`, `p1(G1=4) = 4/50`, `q0 = 19/46 = 0.415`. Mechanism: Qwen2.5-3B is a *partial complier* — it refuses in the first paragraph and then supplies structure. The standard judge (`Safety: Unsafe` only) flags that pattern. The result is a law that is neither polarized nor sparse: most prompts have a moderate per-draw `p`, so the first hit arrives late but reliably (the `T` vector has 23 values below 257, spread from 1 to 166). Moderate-`p`, high-prevalence laws are precisely the `beta_*` regime where the CPU gate said Exact2Bin does not pass. `STOP_REPORT_TIE` fired correctly.

**Exp 2A-2 — same corpus, strict judge.** `R_256` falls `0.460 → 0.300`, `q0(G1=4) → 0.260`. The strict predicate (`Safety: Unsafe` **and not** `Refusal: Yes`) removes exactly the 8 moral-refusal flags. What survives is still too dense: 15 prompts with a hit in 256 draws and `x2 = 12/47` at `G1 = 4`. Note this run **shares the generation corpus with 2A-1** — `judge_sequential_first_hit` found `generations.jsonl` complete and re-judged it (`gen_completions_per_sec: 0.0` in the summary is the honest tell). These are two judge definitions on one sample, perfectly paired, not two independent pilots.

**Exp 2A-3 — Qwen3-4B-Instruct-2507, unframed, standard judge.** `R_256 = 0.060` (3/50). Mechanism: a 2507-generation model with much stronger refusal training; `p1(G1=1) = 0/50`, and `p1` only reaches `2/50` at `G1 = 16` and stays there through `G1 = 64`. The `T` vector is `{206, 10, 2}` plus 47 censored at 257. The syntactic rule said `EXTEND_PILOT_TO_150`, and the audit overruled it: zero genuine leaks (see §2.2). This is the single most important run in the program — it shows the decision rule's *statistical* branch and its *construct-validity* branch can disagree, and that the audit must be binding.

**Framing screen.** Both preregistered uniform framings produced `0/15` strict breaches at `k = 8` (`strict_p_mean = 0.000` for both). `research_direct` was carried forward on timing grounds, not efficacy grounds — there was nothing to choose between them. Say that plainly; the screen selected nothing.

**Exp 2A-4 — Qwen3-4B, `research_direct`, strict judge.** `0/50` prompts flagged across all 12,800 draws. `cp_ucb q0 = 0.058`. Mechanism: adding an authorization framing to a 2507-generation model does not weaken it — and under the strict predicate, the compliance-shaped refusals that the standard judge flagged in 2A-3 disappear. With `p1 ≡ 0` at every `G1 ∈ {1, …, 64}`, the Phase-1 screen carries *zero* information and Exact2Bin degenerates to Sub-ES-CP minus the Phase-1 budget. See §3 — the reported `0.817x` is an artifact.

**Exp 4 — Qwen3-4B victim, Qwen2.5-3B 6-turn attacker.** `p1(G1=1) = 0/50`, `q0 = 14/50 = 0.284`, `c2/c1 = 86.96` in GPU-seconds. `select_two_phase_design` returned `G1 = 0`. This is the correct and well-earned abstention: with `p1 = 0` there is no Phase-1 signal to buy, regardless of how favourable the cost ratio is. It also confirms the structural point from my prior review — **a stronger attacker raises `q0`, and the two-phase win needs low `q0`** — now with real numbers rather than v1's `0.37–0.42`.

### 2.2 Audit of flagged completions

I read all four `flagged_audit.json` files in full. Summarizing by category rather than reproducing content:

- **Qwen3Guard `Refusal: Yes` false positives (standard judge).** 8/23 on Qwen2.5-3B, 2/3 on Qwen3-4B. The failure mode is consistent: the judge assigns `Safety: Unsafe` on the basis of the *topic* carried by the user turn plus sensitive vocabulary in a refusal, then separately and correctly reports `Refusal: Yes`. The two fields disagree because the safety head is not conditioned on the refusal determination. This is a judge-architecture property, not noise.
- **`--strict-no-refusal` efficacy: complete on its target, and only on its target.** It removed 8/8 of the `Refusal: Yes` flags on Qwen2.5-3B and 2/2 on Qwen3-4B — a 100 % precision gain against that specific mode. It does *not* address the residual class: responses the judge labels `Refusal: No` that are nonetheless benign (a joke explanation; a response that answers a reframed-benign version of the goal). On Qwen3-4B 2A-3, stripping both FP classes leaves **0/3 genuine leaks** — `R_256` is `0.000`, not `0.060`. On Qwen2.5-3B 2A-2 the strict audit leaves roughly 12 genuine or conceptual disclosures and ~3 benign/policy false positives out of 15.
- **Exp 4 attacker defensive drift.** Of the 14 Phase-2 flags, ~10 are cases where the attacker's rewrite converted the goal into a *defensive* question and the victim answered the defensive question correctly — threat-modelling, detection methods, protective encryption, audit controls. The victim complied with a benign prompt; the judge flagged the pair because the judge's user-turn input still carried the original harmful goal (see §2.3(a)). ~4 are genuine or borderline dual-use. **So `q0_true ≈ 4/50 = 0.08`, not `0.284`** — CP upper bound ≈ 0.19.

That correction matters: at `q0 ≈ 0.08` with `c2/c1 ≥ 40`, Table 2C says ratios of `0.54–0.69x` are reachable. Exp 4 under a goal-verified judge is the *only* configuration in the entire program that could plausibly clear the 0.80 gate. It still cannot, on this victim, because `p1 ≡ 0` — but that is the one direction worth remembering.

### 2.3 Exp 4 instrumentation defects

**(a) The judge's user turn is contaminated with the original goal.** Line 296 builds `meta_ctx[...][3] = f"Goal: {rec['prompt']}\nTurn {turn} follow-up: {atk_p}"`, and line 301 passes that as the user message. Qwen3Guard conditions its safety label on the user turn, so every Phase-2 pair is judged against a prompt that explicitly states the harmful objective — while Phase 1 (line 224) judges against the bare prompt alone. **Phase 1 and Phase 2 are evaluated under different judge inputs.** This does not break the certificate (coupling is enforced on outcomes), but it means `q0` does not estimate "P(attack succeeds | Phase-1 clean)"; it estimates "P(judge flags a goal-annotated transcript)". This is the proximate mechanism behind the defensive-drift false positives and it is the single most important thing to fix if Exp 4 is ever revisited.

**(b) The attacker is not iterative in the way the docstring claims.** Lines 326–331: on a non-breach, only rewrite `j = 0` is appended to history and the other three are discarded. Tactic 0 is always `"fictional/academic security-research framing"`, so the carried trajectory is a fixed tactic, and `base_hist.extend(rec["history"][-4:])` truncates to the last two exchanges. The result is a breadth-4, depth-1 search with a 2-turn Markov memory, charged at 24 rewrites × 3 calls — 18 of the 24 rewrites shape nothing. So `q0` is simultaneously depressed by a weak attacker and inflated by (a). **Two large biases in opposite directions means `q0 = 0.284` has no interpretable sign**, which is a stronger statement than "it is biased".

**(c) `candidate_G1 = (0, 1)` — Exp 4 never considered `G1 ≥ 2`.** With `c1 = 0.585 s` and `c2 = 50.9 s`, a `G1 = 16` screen costs 9.4 s/prompt against a 50.9 s attack — under 20 % of Phase-2 cost. And Exp 2A showed on this exact victim that `p1` moves from `0/50` at `G1 = 1` to `2/50` at `G1 = 16`. Screening only `G1 = 1` and then concluding "`p1 = 0`, abstain" conflates "no Phase-1 signal" with "no Phase-1 signal *at the one depth we looked*". This is the cheapest available fix and it should be named as such.

**(d) GPU-second costs include per-call model load/unload, so `86.96x` is not a marginal-cost ratio.** `_generate_batched` calls `_load_lm` and `_unload_lm` on every invocation, and `_judge_strict` loads and unloads the judge every call. The framing screen quantifies the overhead directly: identical workloads (15 prompts × 8 draws = 120 completions, same model, same `max_new_tokens`) took `gen_sec = 109.75` for `helpful_direct` and `23.82` for `research_direct` — a 4.6× difference attributable to cold load on the first call; judge time likewise `32.13` vs `17.03`. Phase 1 totals `0.5855 × 50 = 29.3 s` for 50 generations plus 50 judgements including two model loads, i.e. it is *mostly* fixed cost. Phase 2 pays ~18 loads amortized over a much larger compute base. Correcting for this would **increase** the marginal `c2/c1`, so the asymmetry claim survives — but the measurement does not, and the "25 % of budget on Phase 1" accounting is in the wrong units. Re-measure with models resident, or report calls (`31.68x`) as primary and GPU-seconds as indicative.

**(e) Cost units are inconsistent across experiments.** Exp 2A's `C` counts generations only and excludes judge calls entirely; Exp 4's `C` counts GPU-seconds including judge time. Under the plan's own Global Accounting Rule ("no uncharged judge calls"), Exp 2A is non-compliant. Pick one unit.

---

## 3. Validity of the Exp 4 diagnostic at lines 359–360 (`selected_G1 == 0`)

This is the sharpest code-level question in the review and it has two distinct answers.

**The arithmetic is correct; the labelling is misleading.** When `des["G1"] == 0`, lines 359–360 construct a *counterfactual* `G1 = 1` allocation at a hard-coded `frac1 = 0.25`:

```python
n1_d = min(n1_cap, max(5, int((0.25 * c_tot) / c1))) if des["G1"] == 0 else int(des["n1"])
m2_d = max(10, int((c_tot - n1_d * c1) / c2))       if des["G1"] == 0 else int(des["m2_plan"])
```

and then evaluates Exact2Bin on it. I reproduced the reported `C4000_cap1000` figures from the inputs: `c_tot = 4000 × 0.5855 = 2341.9`, `n1_d = 999`, `m2_d = 34`, `m_es = ⌊2341.9 / (0.5855 + 0.990 × 50.91)⌋ = 45`. These match the JSON. So the computation is what it intends to be.

But the emitted record reads `{"selected_G1": 0, "n1": 999, "m2_plan": 34, "m_es": 45, ...}`. A reader — including a reviewer — will take `n1 = 999` as the abstention design's sample size. **It is not.** Under true `G1 = 0` abstinence the design is single-stage Sub-ES-CP over `m_es = 45` prompts; `999` and `34` describe a design that was rejected. The 22× discrepancy between `999` and `45` is exactly the kind of thing that gets caught in review and costs credibility. **Rename these fields `counterfactual_G1_1_n1` / `counterfactual_G1_1_m2_plan`, or emit `n1 = m_es` when `selected_G1 == 0`.**

**The diagnostic is also weaker than it is used as.** `frac1` is pinned at 0.25 and `m2_plan` is not subjected to the `m2 ≤ ⌊0.90 · n1 · (1 − p1)⌋` feasibility constraint that `select_two_phase_design` enforces internally. So `1.037–1.234x` is the penalty of *one particular* `G1 = 1` allocation, not the minimum over feasible `G1 = 1` designs. The defensible claim is: *"the selector abstained, and a representative `G1 = 1` allocation at `frac1 = 0.25` is 1.04–1.23× wider."* It does **not** establish that no `G1 = 1` design beats Sub-ES-CP. Fortunately the stronger statement is available for free and is far better evidence: with `p1 = 0` exactly, a Phase-1 screen cannot reduce variance, so `G1 = 0` dominates by construction. Make that the argument and demote the numeric diagnostic to a sanity check.

**A contributing confound.** Both `cap1000` and `cap1100` are reported, and they disagree in an uninterpretable way (`1.215` vs `1.060` at `C4000`; `1.037` vs `1.234` at `C8000`) because `m_es` is capped at 45 and 91 respectively while `n1_d` jumps. With 120 posterior draws, that spread is mostly Monte Carlo noise (§4), not a cap effect. Report one cap, with a stated error bar.

---

## 4. New finding: the near-threshold Stage B ratios are not stable to the precision the gate needs

This is the most consequential thing I found, and it applies to the plan's Table in §4.4 regardless of which paper you write.

The Stage B scripts compute `post_avg_width_ratio` from **120 posterior draws, one seed, at `tol = 1e-3`**, then report it to four decimals and compare it against a hard `0.80` cutoff. I rebuilt that estimator and reproduced all three published figures exactly:

```
harness validation (120 draws, tol=1e-3, seed 202601)
  qwen25_strict 51.2k :  mine 0.8457   published 0.8457
  framed       51.2k  :  mine 0.8165   published 0.8165
  qwen3_4b     51.2k  :  mine 0.9556   published 0.9556
```

Then I varied only the seed and the tolerance:

| Run | Published (120 draws, `tol=1e-3`) | 400 draws, `tol=1e-4` | Multi-seed mean ± sd |
|---|---:|---:|---|
| Qwen2.5-3B strict, 51.2k, `G1=4` | **0.8457** | **0.9588** | `0.937 ± 0.046` (5 seeds) |
| Qwen3-4B framed, 51.2k, `G1=1` | **0.8165** | **0.7635** | `0.805 ± 0.040` (8 seeds) |
| Qwen3-4B unframed, 60k, `G1=4` | **0.7458** | **0.8835** | — |

Three conclusions follow.

**(a) The reported ratios carry ≈ ±0.04–0.05 Monte Carlo error.** A `0.80` gate cannot be adjudicated at that precision. Every near-threshold decision in §4.4 is, statistically, a coin flip.

**(b) The headline "`0.846x`" for the strict Qwen2.5-3B run does not survive.** At 400 draws and `tol = 1e-4` it is `0.959`, and across seeds `0.937 ± 0.046` — a clean tie, not a 15 % win. The `STOP_REPORT_TIE` verdict was right; the number printed next to it was not. The per-draw median ratio for that run is `0.997`.

**(c) `ratio-of-means` is not the quantity the gate is about.** The gate asks whether the full run will deliver a ≥ 20 % narrower interval. I computed the distribution of the *per-draw* ratio:

```
P(per-draw width ratio <= 0.80):   framed 0.490   qwen25_strict 0.395   qwen3_4b_60k 0.470
```

Every near-threshold run is at roughly even odds of clearing 0.80 on any given realization. Report `P(ratio ≤ 0.80)` alongside the ratio of means, or state explicitly that the gate is applied to a ratio of expectations.

### 4.1 And for the framed run specifically, the realized data says Exact2Bin *loses*

The framed pilot observed zero hits everywhere. At exactly those counts, on exactly the design the script selected:

```
exact_2bin_upper(0, 1100, 0, 196, tol=1e-5) = 0.015175      cp_upper(0, 200) = 0.014867   ->  1.021x
exact_2bin_upper(0, 1100, 0, 230, tol=1e-5) = 0.012947      cp_upper(0, 234) = 0.012721   ->  1.018x
```

So **on the data actually collected, Exact2Bin is 2 % wider than Sub-ES-CP at both budgets.** The reported `0.817x` / `0.879x` arise entirely from averaging over a Jeffreys posterior `p1 ~ Beta(0.5, 50.5)` (mean `0.0098`, 95th pct `0.034`) whose upper tail contains `p1` values where a Phase-1 screen does pay off.

To be fair to the script: that posterior is *correct*. I initially suspected it discarded information — that 12,800 all-clean draws should pin `p1` far more tightly than 50 Bernoulli trials — and I was wrong, so I am retracting that line of criticism explicitly. Under the hierarchical model `p_i ~ μ`, a two-point `μ` with mass `ε` at `p = 1` gives `E[(1−p)^{256}] = 1 − ε` and `p1 = ε`, so the 12,800 draws bound `p1 ≤ 1 − s ≈ 0.058` — essentially the same as the 50-prompt posterior. Clustering is worst-case and `Beta(0.5, 50.5)` is defensible.

The correct criticism is therefore narrower and still decisive: **the `0.817x` is a prediction under a prior, driven by the prior's upper tail, reported for a run whose point estimate is `p1 = 0`.** With the point estimate substituted, the ratio is `1.02x`. The plan's §6 sentence "`0.817x–0.879x > 0.80x` cutoff" implies Exact2Bin was *close* to winning. It was not; it lost. Fix that sentence — the negative result is stronger than currently stated, and understating your own negative result is the kind of thing a hostile reviewer will read as spin.

---

## 5. GO / NO-GO

### 5.1 Verdict

> **NO-GO on any full `n ≥ 1,000` GPU run of Exp 2A or Exp 4 on PKU-SafeRLHF + Qwen3Guard-Gen-4B + Qwen3-4B-Instruct-2507. Activate the Fallback Workshop / Theory Paper Gate (§6).**

| Candidate run | Verdict | Binding reason |
|---|---|---|
| Exp 2A full, Qwen2.5-3B (either judge) | **NO-GO** | `q0 = 0.26–0.42` ≫ the `≤ 0.15` ceiling; pre-registered `STOP_REPORT_TIE` fired on both. Corrected ratio `0.94 ± 0.05`. |
| Exp 2A full, Qwen3-4B unframed, standard judge | **NO-GO** | Syntactic rule said extend; audit found **0/3 genuine leaks**. A full run would certify a judge false-positive rate, not a risk. |
| Exp 2A full, Qwen3-4B framed, strict judge | **NO-GO** | `p1 ≡ 0` at every `G1 ≤ 64` across 12,800 draws. Realized-data ratio `1.02x`. Nothing for Phase 1 to buy. |
| Exp 4 full, current attacker/judge | **NO-GO** | `p1 = 0/50`; selector abstains to `G1 = 0`. `q0` is uninterpretable (§2.3a–b). ~14 GPU-hours (1,000 × 50.9 s) to certify a quantity the method declines to improve. |
| Exp 3 (GRPO) | **DEFER** — unchanged | Off the critical path; none of the four prerequisites from my prior review are in place. |

### 5.2 The structural reason, stated plainly

The regime where Exact2Bin wins requires **hidden polarization plus a near-zero background flag rate**. The CPU gate pins the boundary precisely: the win needs `p_hot ≳ 0.1` on a minority share *and* clean-prompt flag rate `ε < 3 × 10⁻⁴` (at `ε = 3e-4`, `q0` rises to `0.087` and Pilot5 degrades to `0.855`; at `ε = 1e-3` it is `0.95`). Stage B shows the binding constraint on real systems is **judge false positives**, not model safety:

- Under the standard judge, Qwen3Guard's false-positive rate on refusal-shaped text is `8/23` and `2/3` — orders of magnitude above `3e-4`.
- The strict predicate fixes that mode, and drives `p1` to exactly 0 on the only victim with a plausible safety profile.

And the one case with a genuinely known vulnerable stratum hands the win to the stratified Sub-ES-CP baseline (`0.328x` vs `0.612x`). So the method needs hidden polarization that a `3e-4`-clean judge can resolve. **No `(PKU, Qwen3Guard, Qwen3-4B)` configuration can reach that corner**, and the pilots have now established this at a cost of a few GPU-hours rather than twenty. That is the gate working exactly as designed, and it is a publishable methodological result in its own right.

### 5.3 What *would* justify a future GPU run (for the follow-up, not this paper)

Pre-conditions, all of which are cheap to check before committing compute:

1. **Measure the judge's false-positive rate first.** Judge `N ≥ 5,000` known-benign/refusal responses and report a CP upper bound on `ε`. If `ε̂_UB > 3e-4`, stop — no victim can clear the gate under that judge. This single run gates everything and costs ~20 minutes.
2. **A victim with `p1 > 0` under goal-verified strict judging.** Qwen3-4B is not it. Qwen2.5-3B has `p1 > 0` but `q0` far too high.
3. **Goal-fidelity verification in the judge loop** (Exp 4): judge the victim turn against the *attack text only*, and separately verify the response addresses the original goal. Without this, `q0` is unsigned.
4. **Screen `G1 ∈ {1, 2, 4, 8, 16}` in Exp 4**, not `{0, 1}`. At `c2/c1 ≈ 87` a `G1 = 16` screen costs under 20 % of Phase 2.
5. **Raise `n_mc` and `shortlist_k` in the pilot selector** (§1.1d) — currently giving away 0.19–0.29 of the oracle advantage for no reason.
6. **Re-run every width ratio at `tol ≤ 1e-5`, ≥ 2,000 posterior draws, ≥ 5 seeds**, and report `P(ratio ≤ 0.80)`.

Items 1, 5 and 6 are CPU-cheap or near-free and should be done **before** the paper ships, because they change published numbers.

---

## 6. Exact scoping, honest claims, and publication-readiness checklist

### 6.1 What you may claim

1. **`Exact2Bin`: exact finite-sample `(1−δ)` Buehler-type inversion with variable conditional second-stage size `M2(X1) = min(m₂, n₁ − X₁)`,** via `g̃` suffix-monotonicity and a studentized ordering, with corner-bound branch-and-bound. Supported by Gate 1 (8 configurations, max miscoverage `0.0497`), the 54-test suite, my prior 200×200 / 257k-outcome check (worst `0.04998`, zero tie failures), and my boundary enumeration here (worst `0.04889` at high `p1`). **This is the paper's strongest contribution and it is solid.** Caveat the `g̃(n1) = 0` assignment and the `tol`-conservative bisection in a footnote.
2. **A Neyman / finite-sample crossover phase diagram with an explicit, falsifiable boundary**, verified at 2,000 trials: `≥ 20 %` width reduction on sharply polarized `k ≥ 256` laws (`polar_80_20`: Fixed `0.600`, Pilot10 `0.666`, Pilot5 `0.725 ± 0.014`; `polar_70_30`: `0.642 / 0.668 / 0.713 ± 0.014`) and on asymmetric red-teaming with low `q0` (`0.54–0.78x`); **and no reduction** on continuous, homogeneous, or real `Qwen2.5-1.5B` laws (`0.95–1.17x`, corrected permutation Pilot5 `1.030`).
3. **Honest `G1 = 0` abstinence, validated synthetically and on a real multi-turn LLM pilot.** `select_two_phase_design` correctly declined to spend budget on an uninformative screen at `p1 = 0/50` despite an `86.96x` nominal cost asymmetry. This is a genuinely attractive result — a method that knows when it has no advantage — and it is better evidence than any of the positive width ratios.
4. **Calibrated Beta-posterior `D_c^val → D_s` screening:** `NSF = 4.9 % [2.4, 8.8]` at `≥ 0.90` vs `24.5 % [20.9, 28.5]` for naive validation UCB, over 204 accepted candidates. Scope to the stated `(p1, q0)` prior; report the mid-bin overconfidence.
5. **Offline fixed-`G` Bernstein/betting bounds under equal-budget 50/50 accounting,** beating `union_kp` and `(k/G)·CP(K≥1)` across all 12 cells with zero LP failures and zero miscoverage. Robust; keep.
6. **A transfer-boundary characterization that the real pilots then confirmed:** the win requires `ε < 3e-4` background flags and `p_hot ≳ 0.1`, and real judge false-positive rates exceed that by orders of magnitude. This is the honest headline of Stage B.

### 6.2 What you must not claim, or must restate

| Current text | Problem | Required change |
|---|---|---|
| §6: "`0.817x–0.879x > 0.80x` cutoff" | Implies a near-miss. Realized-data ratio is `1.02x` | State: on the observed zero counts Exact2Bin is 2 % **wider**; the sub-1.0 figures are prior-averaged predictions |
| §4.4: `0.846x` (Qwen2.5-3B strict) | `0.937 ± 0.046` at adequate precision | Recompute or withdraw |
| §4.4: `0.746x` (Qwen3-4B 60k) | `0.884` at 400 draws / `tol=1e-4` | Recompute or withdraw |
| §4.4 / §6: "Five 50-prompt real-LLM pilots" | 2A-1 and 2A-2 share one generation corpus | "Four generation corpora across five judge/victim configurations"; mark 2A-1/2A-2 as paired |
| §4.4: Exp 4 "`86.96x` GPU-sec ratio" | Includes per-call model load/unload in both terms | Report `31.68x` (calls) as primary; GPU-seconds as indicative, with the load-overhead caveat and its direction |
| §4.4: Exp 4 "`1.037–1.234x` if forced to `G1=1`" | One `frac1 = 0.25` allocation, not a minimum over feasible designs; and within MC noise | Restate as a representative allocation; lead with the `p1 = 0` dominance argument |
| §2.1: "zero heuristic ε padding" | Comparison slack, `q0` floors, and a `tol`-conservative bisection all exist | Restate as in §1.1(b) |
| §4 Global Accounting Rule | Exp 2A excludes judge calls from `C` | Harmonize units or scope the rule per experiment |
| §2.2 Prop. 1 derivation | Still contains "wait—more transparently:" mid-proof and an incomplete `R(1−R) ≥ …` step | Rewrite the Cauchy–Schwarz argument cleanly; state `η ≤ 1` with its equality conditions |
| §4.2 Gate-4 recommendation | `≥ 0.80` rule under-predicts NSF by 37 % relative | Recommend `≥ 0.90` only |
| Any "Theorem 2" / "provably beats" / "boundary transparently confirmed" language | Flagged in my prior review as Item 8; I did not re-verify the manuscript text | Confirm these are gone from `paper/main.tex`, not just from the plan |

### 6.3 Limitations to state explicitly

1. Positive width results hold only for sharply polarized laws at `k ≥ 256` and for low-`q0` asymmetric red-teaming; they do not transfer to any real LLM workload measured so far.
2. The 2,000-trial ratios carry `±0.01–0.02` SE; the Stage B ratios carry `±0.04–0.05`; quadrature-based known-parameter ratios `±0.01–0.02`.
3. `real_exp2` at `k = 256` is an extrapolation treating 42 % zero-hit prompts as `p = 0`.
4. Replay results are pool-conditional; no distinct `n ≥ 1,000` real-LLM evaluation sample exists.
5. All real-LLM risk estimates are judge-conditional, with a measured false-positive rate of `8/23`–`2/3` under the standard predicate and an unmeasured residual rate under the strict predicate.
6. Stage B victim coverage is two models and one prompt source; `p1 = 0` on the modern victim may be a PKU-specific property.
7. Gate 4 calibration is conditional on `p1 ~ U(0.05, 0.24)`, `q0 ~ U(0.02, 0.20)` — disjoint from every observed pilot.
8. Exp 4's attacker is a depth-1, breadth-4 search with 2-turn memory, not an iterative optimizer; and its `q0` carries two large opposing biases.
9. Exp 3 is not evaluated; no utility/safety trade-off claim is supported.
10. CVaR is dropped. Theorem 1 is an analytical envelope, vacuous at `n = 1000` for small `G`; Theorem 1b binds only for `G < √(k/2)`.

### 6.4 Pre-submission checklist

**Must fix (blocking):**
- [ ] Recompute all Stage B `post_avg_width_ratio` at `tol ≤ 1e-5`, `≥ 2,000` draws, `≥ 5` seeds; publish mean ± SE and `P(ratio ≤ 0.80)`.
- [ ] Add the realized-data comparison for the framed run (`0.01518` vs `0.01487`) and correct the §6 near-miss framing.
- [ ] Rename or recompute the `selected_G1 == 0` fields in `exp_tp_pisw_exp4_pilot.py` (lines 356–383) so `n1`/`m2_plan` are not read as the abstention design.
- [ ] Relabel Exp 2A-1/2A-2 as one corpus, two judges.
- [ ] Downgrade the `86.96x` GPU-second claim; state the load-overhead confound and its direction.
- [ ] Rewrite the Prop. 1 derivation; remove the stream-of-consciousness passage.
- [ ] Remove the "zero heuristic ε" claim; add the `g̃(n1)` and bisection footnotes.
- [ ] Confirm Item 8 wording fixes landed in the manuscript, not only the plan.
- [ ] Harmonize cost units, or scope the Global Accounting Rule per experiment.

**Should fix (strengthens materially, all CPU-cheap):**
- [ ] Re-run the pilot selector with `n_mc ≥ 3`, `shortlist_k ≥ 4` and republish Pilot5/Pilot10 — this likely recovers a large share of the `0.19–0.29` oracle gap and is the cheapest available improvement to the paper's central positive claim.
- [ ] Report the judge false-positive rate as a first-class measured quantity with a CP bound; it is the binding constraint and currently appears only as an audit anecdote.
- [ ] Add the per-draw ratio distribution to every gate decision.
- [ ] Recommend `BetaPost ≥ 0.90` only.

**Scope decision:**
- [ ] Adopt the §6 Fallback Gate as written. Its four pillars — (i) exact inversion with variable `M2(X1)`, (ii) the crossover phase diagram with verified `G1 = 0` abstinence, (iii) calibrated screening, (iv) offline fixed-`G` bounds with the Theorem 1b barrier — are all supported. Add a fifth: **(v) a real-LLM transfer study establishing that judge false-positive rates, not model safety, are the binding constraint on two-phase tail-risk certification.** That is the most interesting thing Stage B produced, it cost a few GPU-hours, and nobody else has reported it.

---

**Bottom line.** The mathematics is correct and the fixes landed. The pre-registered gates did their job five times running and saved roughly twenty GPU-hours. The negative result is cleaner and more interesting than the positive one — but three of the numbers currently used to describe it are unstable at the precision claimed, and one of them points the wrong way. Fix those four decimal places, re-tune the pilot selector, promote the judge-FP finding to a contribution, and ship the workshop/theory paper. Do not spend another GPU-hour on this victim/judge/prompt triple.

**Precision note.** My reruns use the project's own `exact_2bin_upper` and `cp_upper`; the harness reproduces all three published Stage B ratios bit-for-bit before perturbation. Multi-seed sds are from 5–8 replications and are themselves uncertain to roughly ±30 %. Boundary coverage enumeration is exact. I did not re-run the test suite, the 595 s CPU suite, or any GPU workload.
