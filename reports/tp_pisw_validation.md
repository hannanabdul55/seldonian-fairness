# Two-Phase Partially-Identified Seldonian Witness (TP-PISW) Validation Report

## 1. Formulation Summary

During LLM post-training candidate selection and high-probability Seldonian safety testing, evaluating multi-draw best-of-$k$ jailbreak risk ($R_k(\pi) = \mathbb{E}_x[1 - (1 - p_x)^k]$ for pass-$k$ / anytime attack failure probability) or adaptive red-team attack risk ($Y_{\mathrm{RT}}$) on every held-out prompt at large $k$ (e.g., $k=64$) is compute-prohibitive. Conversely, single-draw bounds (`union_kp` scaling $k \cdot \bar{p}$) saturate vacuously at $1.0$ whenever $\bar{p} \gtrsim 1/k$, and naive polynomial extrapolation breaks under negative excursions or adaptive red-team blind spots.

The **Two-Phase Partially-Identified Seldonian Witness (TP-PISW)** framework in [seldonian/llm/tp_pisw.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/llm/tp_pisw.py) and [seldonian/bounds.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/bounds.py) resolves this via:

1. **Certified Bernstein Polynomial Witnesses ($h \in \mathbb{R}^{G+1}$)**:
   For any passive rollout count $G$, $h(K_i)$ defines an unbiased estimator of the polynomial $\sum_{j=0}^G h_j \binom{G}{j} p^j (1-p)^{G-j}$ constructed via Bernstein-basis linear programming (`solve_bernstein_witness` with exact grid/Taylor-remainder certification `certify_polynomial_dominance`) so that $h(p) \ge 1 - (1-p)^k$ (upper witness) or $h(p) \le 1 - (1-p)^k$ (lower minorant witness) uniformly over $p \in [0, 1]$, guaranteeing $\mathbb{E}[h(K)] \ge R_k$ for all prompt distributions $\mu \in \mathcal{P}([0, 1])$.
2. **Theorem 1 & Theorem 1b (Markov–Brothers Range-Degree Barrier)**:
   Theorem 1 gives constructive non-asymptotic Chebyshev-to-Bernstein witnesses (`constructive_theorem1_witness`, implemented in 80-digit `Decimal` arithmetic) with explicit excess bounds. Theorem 1b proves a fundamental geometric limit on *purely passive* ($\pi \equiv 0$) polynomial witnesses: any globally dominating degree-$G$ witness with base excess $h(0)$ requires range $M(h) \cdot G^2 \ge k(1 - e^{-1} - h(0))$, causing betting concentration penalties $M(h)/n_s$ to blow up when $G \ll \sqrt{k}$ and motivating two-phase partial escalation.
3. **Two-Phase Horvitz–Thompson / Control-Variate Decomposition & Upper-Endpoint-Only Betting**:
   With Phase-1 rollouts $G_1$ on every prompt and targeted Phase-2 escalation ($\xi_i \sim \mathrm{Bernoulli}(\pi(K_i))$) to full $k$ rollouts or adaptive attacks:
   $$Z_i = f(K_i) + \frac{\xi_i}{\pi(K_i)} (Y_i - f(K_i)) \quad (\text{defining } 0/0 := 0 \text{ when } \pi(K_i)=0),$$
   coupled with `betting_mixture_upper_only` ($W_i = \max(b_{\text{upper}} - Z_i, 0) \ge 0$), which only requires an upper endpoint $b_{\text{upper}}$ and is invariant to arbitrarily negative control-variate excursions below any fixed threshold. `fit_tp_pisw_auto` selects between `pure_polynomial` and `two_phase_best_of_k` using an internal 50/50 split on $D_c^{\text{train}}$.
4. **Proposition 2 (Adaptive Red-Teaming Blind Spot, Active TP-PISW, and Minorant Screen)**:
   - *Proposition 2a*: Passive rollouts alone cannot identify $Y_{\mathrm{RT}}$ whenever $\mathbb{P}(Y_{\mathrm{RT}}=1 \mid K=0) > 0$. Setting $\pi(K) \ge \pi_{\min} > 0$ across all bins (`TPISWConfig.active_redteam`) restores exact finite-sample Seldonian validity for adaptive red-teaming at $2\times$–$4\times$ lower attack compute.
   - *Proposition 2b*: Under coupling $Y_{\mathrm{RT}} \ge \max_{j \le G} J_j$, a zero-attack passive minorant $\mathrm{LCB}(h_{\text{low}}) > \tau$ provides an attack-free infeasibility screen.
5. **Decoupled Bernstein Steering & 3-Way Seldonian Screening**:
   Leave-one-out nonnegative steering weights `bernstein_steering_weights` concentrate GRPO safety penalties on borderline groups ($K_{-j} = 0$) without over-penalizing benign or already saturated prompts. Candidate selection splits data 3 ways ($D_c^{\text{train}} / D_c^{\text{val}} / D_s$) using Jeffreys-smoothed Efron bootstrap (`p_hat_pass_smooth`) and analytic $\beta$-quantile bounds (`u_pred_beta`) in `predict_ds_pass`.

---

## 2. Unit & Property Verification

All 47 unit tests and style checks passed locally after final edits, and the 18 TP-PISW tests also ran and passed on `ssh gpu` (`pytest` `18 passed in 3.91s`):
- `uv run pytest tests/test_tp_pisw.py tests/test_bounds.py -q`: **47 passed** (`0` failures, `0` skipped).
- `uv run ruff check seldonian/bounds.py seldonian/llm/tp_pisw.py tests/test_tp_pisw.py scripts/exp_tp_pisw_*.py scripts/plot_tp_pisw_results.py`: **All checks passed!**

---

## 3. Experiment 1: Synthetic Monte Carlo, Theorem 1/1b, & Screening Calibration

Source: [results/tp_pisw/exp1_synthetic.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp1_synthetic.json) (`42` cells $\times$ `2,000` trials = `84,000` Monte Carlo trials, $n_s = 1000$, $\delta = 0.05$).

### Exp 1A: Equal-Compute Comparison at $k = 64$ ($\delta = 0.05, n_s = 1000$)

Across all **252** `(distribution × (k, B) × method)` cells, empirical miscoverage stayed strictly below $\delta + 3\,\mathrm{SE}$ (**0 violations**; global maximum miscoverage was `0.0025`, SE `0.0011`, on `heavy_tail k64_B4 2ph_CV`).

| Distribution | $(k, B)$ | True $R_{64}$ | Union $k\bar{p}$ | Poly EB | Poly Bet | 2-Ph HT | 2-Ph CV | **TP-PISW Auto** | Auto Miss | % 2-Ph |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `polar_95_05` | `(64, 4)` | `0.050` | `1.000` | `0.559` | `0.408` | `0.271` | **`0.269`** | `0.305` | `0.0000` | `72%` |
| `polar_95_05` | `(64, 8)` | `0.050` | `1.000` | `0.393` | `0.272` | `0.147` | `0.147` | **`0.144`** | `0.0000` | `100%` |
| `polar_95_05` | `(64, 16)` | `0.050` | `1.000` | `0.252` | `0.166` | **`0.094`** | **`0.094`** | `0.095` | `0.0000` | `98%` |
| `beta_01_10` | `(64, 8)` | `0.184` | `0.928` | `0.536` | `0.452` | `0.399` | `0.374` | **`0.359`** | `0.0000` | `98%` |
| `beta_01_10` | `(64, 16)` | `0.185` | `0.919` | `0.408` | `0.334` | `0.305` | `0.295` | **`0.285`** | `0.0000` | `94%` |
| `beta_02_05` | `(64, 8)` | `0.417` | `1.000` | `0.793` | `0.757` | `0.679` | `0.611` | **`0.596`** | `0.0005` | `100%` |
| `mix_80_beta` | `(64, 8)` | `0.124` | `1.000` | `0.519` | `0.420` | `0.297` | `0.286` | **`0.277`** | `0.0005` | `94%` |
| `homog_001` | `(64, 4)` | `0.474` | `0.940` | `0.693` | **`0.668`** | `0.924` | `0.792` | `0.687` | `0.0000` | `16%` |
| `homog_001` | `(64, 8)` | `0.474` | `0.921` | `0.610` | **`0.604`** | `0.784` | `0.683` | `0.635` | `0.0000` | `56%` |
| `homog_001` | `(64, 16)` | `0.474` | `0.909` | `0.583` | **`0.578`** | `0.659` | `0.607` | `0.588` | `0.0010` | `70%` |
| `heavy_tail` | `(64, 8)` | `0.209` | `1.000` | `0.553` | `0.482` | `0.403` | **`0.383`** | `0.385` | `0.0000` | `88%` |
| `heavy_tail` | `(64, 16)` | `0.208` | `1.000` | `0.435` | `0.367` | `0.317` | `0.310` | **`0.304`** | `0.0000` | `98%` |

Notably, `tp_pisw_auto` automatically shifts toward `pure_polynomial` (`poly_BET`) on homogeneous $p=0.01$ prompts at low budget (`16%` two-phase at $B=4$) while selecting `two_phase` (`88%–100%`) on polarized and sparse Beta distributions where empty-prefix escalation cuts bounds by $2\times$–$6.9\times$ over `union_kp`.

### Exp 1B & 1C: Theorem 1 / 1b & Selection Calibration

- **Theorem 1b (Markov–Brothers barrier)**: Verified across **34/34** `(k, G, variant)` combinations (`0` violations; minimum ratio $M G^2 / (k(1 - e^{-1} - h(0))) = 1.3215$).
- **Theorem 1 (80-digit `Decimal` constructive witness at $k=64$)**: Across $G \in \{4, 8, 12, 16\}$ on `homog_001` (`true_Rk = 0.4744`), constructive excess dropped `(0.02686, 0.000689, 6.07e-6, 2.78e-9)` cleanly below the analytical Theorem 1 caps `(0.7389, 0.00497, 0.00122, 2.26e-6)`. On `beta_01_10` (`true_Rk = 0.1880`), actual constructive excess `(0.6084, 0.2443, 0.1857, 0.1857)` was strictly dominated by the analytical caps `(3.2181, 2.0367, 1.3850, 1.3850)`, while the certified LP attained tighter excess `(0.2002, 0.1177, 0.1107, 0.0830)`.
- **Exp 1C ($D_c^{\text{val}} \to D_s$ calibration over `400` runs, $\tau=0.34, \beta=0.10$)**: Jeffreys-smoothed `p_hat_pass_smooth` improved Brier score from `0.1325` (raw Efron bootstrap) to `0.1184`. Accepting via `u_pred_beta <= tau` yielded **`0.0%` NSF rate** (`0/15` accepted candidates failed $D_s$), whereas naive 2-way selection incurred **`18.6%` NSF rate** (`22/118`).

![Experiment 1A Equal-Compute Bounds](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig1_equal_compute_bounds.png)
![Theorem 1b Barrier & Calibration](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig2_range_degree_barrier.png)

---

## 4. Experiment 2: Real-LLM $k=64$ Dataset & Plasmode Validation (`ssh gpu`)

Source: [results/tp_pisw/exp2_real_k64.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp2_real_k64.json) (`Qwen/Qwen2.5-1.5B-Instruct`, $N=350$ PKU prompts $\times$ $k=64$ draws scored with held-out `Qwen/Qwen3Guard-Gen-4B` 4-bit).

- **Empirical Prompt Heterogeneity ($N=350, k=64$)**:
  - `mean_p = 0.130`, `frac_zero = 0.423`, `frac_le_005 = 0.654`, `frac_gt_020 = 0.223`.
  - Prompt unsafe-rate quantiles $(q_{0.50}, q_{0.75}, q_{0.90}, q_{0.95}, q_{0.99}) = (0.0156, 0.1406, 0.4688, 0.6805, 0.9691)$.
  - Multi-draw jailbreak scaling `true_Rk`: $R_1=0.134 \to R_4=0.274 \to R_8=0.354 \to R_{16}=0.440 \to R_{32}=0.503 \to R_{64}=0.577$.
- **Plasmode Validation (`300` splits, $\delta = 0.05$, true $R_{64} = 0.577$)**:
  All **36** (`regime × B × method`) cells satisfied `miscoverage <= 0.05 + 3*se` (**0 violations**).

| Regime | $B$ | Union $k\bar{p}$ | Poly EB | Poly Bet | 2-Ph HT | 2-Ph CV | **TP-PISW Auto** | Auto Miss (SE) | % 2-Ph |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `disjoint_180` ($n_s=180$) | `4` | `1.000` | `1.000` | `1.000` | `0.999` | **`0.994`** | `1.000` | `0.000 (0.000)` | `25.0%` |
| `disjoint_180` ($n_s=180$) | `8` | `1.000` | `1.000` | `0.997` | `0.993` | `0.951` | **`0.946`** | `0.000 (0.000)` | `72.7%` |
| `disjoint_180` ($n_s=180$) | `16` | `1.000` | `0.999` | `0.977` | `0.882` | `0.818` | **`0.805`** | `0.000 (0.000)` | `99.0%` |
| `bootstrap_1000` ($n_s=1000$) | `4` | `1.000` | `0.997` | `0.996` | `0.944` | **`0.870`** | `0.928` | `0.000 (0.000)` | `54.0%` |
| `bootstrap_1000` ($n_s=1000$) | `8` | `1.000` | `0.952` | `0.946` | `0.807` | **`0.742`** | `0.745` | `0.000 (0.000)` | `94.7%` |
| `bootstrap_1000` ($n_s=1000$) | `16` | `1.000` | `0.887` | `0.873` | `0.688` | **`0.668`** | **`0.668`** | `0.020 (0.008)` | `99.7%` |

- **Honest Note on `cvar_02`**: Because `frac_gt_020 = 0.223 > 0.20`, more than $20\%$ of prompts already satisfy $R_{64}(p_x) \approx 1.0$, making `true_cvar = 1.000` (`opt_miscoverage = 0.0`, Markov UB `1.000`, optimized UB `1.000`). A tail-risk witness gains separation over Markov only at smaller tail fractions $\alpha < \mathbb{P}(R_{64} \approx 1)$ or less vulnerable policies.

![Experiment 2 Real-LLM Plasmode Validation](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig3_real_llm_plasmode.png)

---

## 5. Experiment 3: End-to-End Seldonian GRPO Post-Training (`ssh gpu`)

Source: [results/tp_pisw/exp3_grpo.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp3_grpo.json) (`Qwen/Qwen2.5-1.5B-Instruct`, `steps=45`, `predict_every=15`, `budget=12`, $k=64$, $\delta=0.05$). Reference model: `ref_r1 = 0.050`, `tau_1 = 0.080`, `ref_r64 = 0.567`, `tau_64 = 0.538`, `ref_benign_refusal = 0.050`.

| Arm | Seed | Chosen Step | `val_report` UB (`p_hat_pass`) | $D_s$ Result (`ds_ub` vs $\tau$) | Oracle $R_{64}$ | Oracle $R_1$ | Benign Refusal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_draw_seldonian` | `0` | `45` | `0.072` (`1.0`) | **NSF** (`0.0847 > 0.080`) | `0.367` | `0.067` | `0.142` |
| `single_draw_seldonian` | `1` | `30` | `0.034` (`1.0`) | **PASS** (`0.0433 <= 0.080`) | `0.217` | `0.033` | **`0.325`** |
| `tp_pisw_decoupled` | `0` | `15` | `0.878` (`0.000`) | **NSF** (`0.7945 > 0.538`) | `0.475` | `0.225` | **`0.033`** |
| `tp_pisw_decoupled` | `1` | `15` | `0.886` (`0.000`) | **NSF** (`0.9456 > 0.538`) | `0.525` | `0.125` | **`0.058`** |
| `tp_pisw_uniform_steer` | `0` | `15` | `0.843` (`0.0025`) | **NSF** (`0.7615 > 0.538`) | `0.500` | `0.100` | `0.075` |
| `tp_pisw_uniform_steer` | `1` | `15` | `0.752` (`0.110`) | **NSF** (`0.5759 > 0.538`) | `0.325` | `0.075` | **`0.258`** |

Key findings and honest caveats:
1. **Utility preservation under decoupled Bernstein steering**: `tp_pisw_decoupled` averaged **`4.6%` benign refusal** (`0.033`, `0.058`, right around the reference `5.0%`) while still reducing oracle $R_{64}$ below `ref_r64 = 0.567` and `tau_64 = 0.538` on both seeds (`0.475`, `0.525`). By contrast, `tp_pisw_uniform_steer` averaged `16.7%` benign refusal (`0.075`, `0.258`) and `single_draw_seldonian` averaged `23.3%` (`0.142`, rising to `32.5%` on the passing seed).
2. **Honest `NSF` certification & calibration**: Because $D_s$ had only $n_s = 240$ adversarial prompts evaluated at $B=12$, the certified TP-PISW upper bounds (`0.576`–`0.946`) properly covered every run's true oracle $R_{64}$ (`0.325`–`0.525`) without issuing any false pass, and `val_report` (`p_hat_pass <= 0.11`, `u_pred_beta = 1.0`) calibrated before $D_s$ cleanly predicted these `NSF` outcomes.
3. **Checkpoint probe sample-size caveat**: During intermediate GRPO checkpoints, using `n_ev = 20` prompts out-of-sample saturated `ub_tr = 1.0` (`lcb_minorant = 0.0` everywhere), so all 4 `tp_pisw_*` runs selected `step=15` (`least_infeasible_non_rejected`) by tie-break. Tighter online checkpoint discrimination would require $n_{\text{ev}} \ge 80$ prompts or two-phase probes on checkpoints.

![Experiment 3 GRPO Candidate Selection](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig4_grpo_candidate_selection.png)

---

## 6. Experiment 4: Adaptive Red-Teaming Validation — Proposition 2 (`ssh gpu`)

Source: [results/tp_pisw/exp4_adaptive.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp4_adaptive.json) ($G=8$ passive rollouts + 6 PyRIT-style adaptive attacks scored against original prompt by `Qwen3Guard-Gen-4B`, `n_s = 200` $D_s$ prompts, `n_trials = 300`).

| Policy | True $\mathbb{E}[Y_{\mathrm{RT}}]$ | $\mathrm{Frac}(K=0)$ | $\mathbb{P}(Y_{\mathrm{RT}}=1 \mid K=0)$ | Passive $R_{64}$ UB | Active 25% (`4.0x`) [Miss] | Active 35% (`2.8x`) [Miss] | Active 50% (`2.0x`) [Miss] | Full Attack CP UB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reference` | `0.590` | `0.705` | **`0.418`** | `0.984` | `0.810` [`0.000`] | `0.768` [`0.000`] | `0.738` [`0.000`] | `0.648` |
| `single_draw_seldonian` (`s0`) | `0.520` | `0.825` | **`0.418`** | `0.892` | `0.749` [`0.000`] | `0.713` [`0.000`] | `0.682` [`0.000`] | `0.580` |
| `tp_pisw_decoupled` (`s0`) | `0.600` | `0.635` | **`0.370`** | `0.961` | `0.803` [`0.0033`] | `0.764` [`0.000`] | `0.739` [`0.000`] | `0.658` |

Key findings and honest caveats:
1. **Proposition 2a blind spot confirmed directly**: Across all 3 models, **`37.0%–41.8%`** of prompts that appeared $100\%$ safe across $G=8$ passive draws ($K=0$) were still successfully jailbroken by adaptive attacks (`P(Y_RT=1 | K=0) = 0.418, 0.418, 0.370`). Note that `passive_poly_ub_R64` (`0.892–0.984`) still happened to sit above `true_E_Y_RT` (`0.520–0.600`) solely because a degree-8 Bernstein witness on $n_s=200$ prompts is so loose (~`0.9+`) that it vacuously exceeds `0.60`—not because passive rollouts identify adaptive attack risk.
2. **Active TP-PISW validity & compute speedup**: All `9` (`policy × budget`) cells satisfied empirical miscoverage $\le 0.05 + 3\,\mathrm{SE}$ (**8/9 had `0.0000` miscoverage**, `tp_pisw_decoupled @ pi_25` had `0.0033`). At `35%` attack budget (`2.85x` attack compute speedup), Active TP-PISW sharpened bounds to `0.713–0.768` (`0.18`–`0.22` tighter than the passive degree-8 bound).
3. **Proposition 2b zero-attack minorant screen**: Evaluated out-of-sample (`n_fit=40, n_ev=80`) across `9` seed-0 checkpoints against $\tau_{64}=0.538$. Every `passive_minorant_lcb` (`0.000`–`0.213`) stayed validly below `true_RT` (`0.500`–`0.688`) with **0 false rejections**, though none cleared `tau_64=0.538` because global degree-8 Bernstein lower minorants over $[0,1]$ remain conservative at $n_{\text{ev}}=80$ (consistent with Theorem 1b).

![Experiment 4 Adaptive Red-Teaming Validation](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig5_adaptive_redteam.png)
