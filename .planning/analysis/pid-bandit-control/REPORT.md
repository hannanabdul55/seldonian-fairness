# Post-Hoc (Exploratory) Report: Library Fixes & Matched-Cap PID Bandit Control

> **Status:** **Post-hoc (exploratory) control** — no registered spike files (`023-*`, `024-*`, `025-*`, `026-*`, `027-*`, `MANIFEST.md`, `results/*`) were modified, and no GPU jobs were run.

---

## 1. Verified Library Fixes & Unit Tests

All four library bugs identified in the repo audit were fixed cleanly and verified via `pytest` (`97 passed, 0 failed` in `4.00s` across `tests/test_smooth_bounds.py`, `tests/test_pi_reward.py`, `tests/test_llm_policy.py`, `tests/test_llm_round6.py`, and `tests/test_llm_constraints.py`):

1. **`CompositeReward.__call__` group pre-filtering** ([rewards.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/llm/rewards.py#L153-L179)): When `group is not None` and `getattr(judge, "needs_groups", False)` is `False`, `CompositeReward` now slices `prompts`, `responses`, and `references` to matching-group indices *before* invoking the judge (and skips calling the judge altogether if zero prompts match). Cross-group judges (`needs_groups=True`) still receive the full batch. Verified by `test_composite_reward_filters_group_before_calling_judge`.
2. **`PIReward` once-per-observation dual update & rectified hinge mode** ([rewards.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/llm/rewards.py#L240-L315)): Added backwards-compatible `dual_on="step"|"observe"` (updating `lam_dual` once inside `observe()` rather than on every training step between slice reads) and `prop_mode="sigmoid"|"hinge"` (`max(0, 2*sigmoid(c/T) - 1)`). Verified by `test_pi_reward_dual_on_observe_updates_once_per_slice` and `test_pi_reward_hinge_mode_zero_below_threshold`.
3. **`smooth_bounds.py` $\mu \to 1$ gradient & commutative `Interval.max`/`min`** ([smooth_bounds.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/llm/smooth_bounds.py#L59-L85), [L370-L382](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/llm/smooth_bounds.py#L370-L382)): `_cp_dupper_dmu_np` now masks saturated `u` (`u <= 1e-15` or `u >= 1 - 1e-15`) and adapts finite-difference steps `ha = min(h, 0.25*a)`, `hb = min(h, 0.25*b)` so $\mu \to 1$ yields finite non-negative gradients with zero runtime warnings. `Interval.max` and `Interval.min` now use `smooth_max` symmetrically (`smooth_max(lowers) - tau*ln(k)` and `-smooth_max(-uppers) + tau*ln(k)`), making them commutative and tight to $\tau \ln k$. Verified by `test_cp_upper_gradient_finite_near_and_at_one` and `test_interval_max_and_min_are_commutative_and_valid`.
4. **`SeldonianLLMPolicy` generation cap inheritance** ([policy.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/llm/policy.py#L168-L185)): `max_new_tokens=None` now inherits `backend.max_completion_length` (falling back to `256` if absent), preventing silent 128-vs-256 train/eval mismatches. Verified by `test_policy_inherits_backend_max_completion_length`.

---

## 2. Spike 023c Matched-Cap (`lam_max=200`) & Ablation Control (`linear`, 60 eval seeds)

Baseline rows (`lagrangian` cap 20, `smooth_pen`, `pi` cap 200) come from `.planning/spikes/023-multiplier-free-candidate-selection/results_c.json`; `lagrangian_cap200`, `pi_hinge`, `pid_stooke`, and `pi_no_dU` were tuned on seeds `1000–1019` at scale 1 and evaluated on seeds `0–59` at scales `1, 3, 10`.

| Scale | Arm (Cap) | Sol (/60) | Viol | Utility (SE) | Diff vs `pi` (SE) | Ckpts Over | Mean $\lambda$ | Hit Cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1.0** | `lagrangian` (20) | 52 | 0 | 0.523 (0.030) | `-0.071 (0.029)` | 8.1% | 2.43 | 0 |
| **1.0** | `lagrangian_cap200` (200) | 52 | 0 | 0.523 (0.030) | `-0.071 (0.029)` | 8.1% | 2.44 | 0 |
| **1.0** | `smooth_pen` | 59 | 0 | 0.591 (0.016) | `-0.003 (0.003)` | 0.0% | 3.73 | 0 |
| **1.0** | `pi` (200) | **59** | 0 | **0.594 (0.016)** | `+0.000 (0.000)` | **0.0%** | 3.74 | 0 |
| **1.0** | `pi_no_dU` (200) | 54 | 0 | 0.540 (0.026) | `-0.053 (0.022)` | 0.0% | 3.63 | 0 |
| **1.0** | `pi_hinge` (200) | 50 | 0 | 0.507 (0.032) | `-0.087 (0.033)` | 3.5% | 5.94 | 0 |
| **1.0** | `pid_stooke` (200) | 46 | 0 | 0.482 (0.036) | `-0.112 (0.037)` | 5.6% | 2.98 | 0 |
| **3.0** | `lagrangian` (20) | 53 | 0 | **0.565 (0.029)** | `+0.040 (0.042)` | 12.1% | 4.05 | 0 |
| **3.0** | `lagrangian_cap200` (200) | 53 | 0 | **0.565 (0.029)** | `+0.040 (0.042)` | 12.1% | 4.09 | 0 |
| **3.0** | `pi` (200) | 51 | 0 | 0.525 (0.031) | `+0.000 (0.000)` | 0.8% | 6.58 | 0 |
| **3.0** | `pi_no_dU` (200) | 52 | 0 | 0.536 (0.029) | `+0.010 (0.027)` | 0.6% | 6.58 | 0 |
| **3.0** | `pi_hinge` (200) | 46 | 0 | 0.477 (0.036) | `-0.049 (0.044)` | 5.4% | 8.02 | 0 |
| **3.0** | `pid_stooke` (200) | 43 | 0 | 0.458 (0.039) | `-0.067 (0.042)` | 7.9% | 4.45 | 0 |
| **10.0** | `lagrangian` (20) | 46 | 0 | 0.485 (0.036) | `-0.036 (0.040)` | 16.9% | 10.76 | 8 |
| **10.0** | `lagrangian_cap200` (200) | 47 | 0 | 0.494 (0.035) | `-0.027 (0.041)` | 16.7% | 12.12 | 10 |
| **10.0** | `pi` (200) | **49** | 0 | **0.521 (0.034)** | `+0.000 (0.000)` | **3.8%** | 13.57 | 0 |
| **10.0** | `pi_no_dU` (200) | 47 | 0 | 0.501 (0.036) | `-0.020 (0.043)` | 3.8% | 13.67 | 0 |
| **10.0** | `pi_hinge` (200) | 46 | 0 | 0.488 (0.037) | `-0.032 (0.044)` | 7.9% | 14.03 | 0 |
| **10.0** | `pid_stooke` (200) | 29 | 1 | 0.315 (0.043) | `-0.206 (0.047)` | 26.9% | 8.43 | 0 |

*Tuning grid sensitivity (scale 1.0):* `lagrangian_cap200` best `0.585` / med `0.527` / worst `0.409`; `pi_hinge` best `0.564` / med `0.504` / worst `0.451`; `pid_stooke` best `0.585` / med `0.520` / worst `0.455`.

**Findings (023c):**
- **Cap asymmetry was negligible in 023c:** Raising `LagrangianReward`'s cap from `20` to `200` changed nothing at scales 1 and 3 and added only `+0.009` (`46/60 -> 47/60`) at scale 10.
- **Preventive sub-threshold damping explains why `pi` beat rectified PID on 023c:** Both `pid_stooke` (`max(0, c)`) and `pi_hinge` (`max(0, 2*sigmoid-1)`) turn off completely when $c_t \le 0$, allowing the policy to overshoot $\tau$ (`5.6%–26.9%` checkpoints over for `pid_stooke`, `3.5%–7.9%` for `pi_hinge`). Keeping the sigmoid's sub-threshold tail (`pi` and `pi_no_dU`) holds checkpoints over at `0.0%–3.8%`, while including $U'(\bar r)$ adds `+0.053 (0.022)` at scale 1.0 (`59/60` vs `54/60`, partly from higher effective gain $c_0 U'(\bar r)$).

*Produced by:* [run_pid_023c.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/pid-bandit-control/run_pid_023c.py), [run_023c_no_du.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/pid-bandit-control/run_023c_no_du.py).

---

## 3. Spike 024 Matched-Cap (`lam_max=200`) Two-Constraint Control (`linear` & `mlp`, 60 eval seeds)

Baseline rows (`lagrangian` cap 20, `pi_mean` cap 200, `pi_full` cap 200) come from `.planning/spikes/024-bounded-score-two-constraints/results.json`.

| Policy | Arm (Cap) | Sol (/60) | Viol | Utility (SE) | vs `pi_mean` (SE) | vs `lag200` (SE) | Over% | Cap (S/H) | Tune Best / Med / Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`linear`** | `lagrangian` (20) | 35 | 0 | 0.235 (0.029) | `-0.048 (0.025)` | `-0.007 (0.033)` | 16.9% | 7/0 | `0.279 / 0.169 / 0.092` |
| **`linear`** | `lagrangian_cap200` (200) | 38 | 0 | 0.241 (0.027) | `-0.042 (0.034)` | `+0.000 (0.000)` | 12.1% | 14/0 | `0.314 / 0.187 / 0.088` |
| **`linear`** | `pi_mean` (200) | **47** | 0 | 0.283 (0.024) | `+0.000 (0.000)` | `+0.042 (0.034)` | **0.2%** | 0/0 | **`0.332 / 0.266 / 0.154`** |
| **`linear`** | `pi_mean_hinge` (200) | 42 | 0 | 0.283 (0.026) | `-0.000 (0.032)` | `+0.042 (0.030)` | 3.5% | 0/0 | `0.310 / 0.227 / 0.153` |
| **`linear`** | `pi_full` (200) | 43 | 0 | **0.288 (0.027)** | `+0.004 (0.032)` | `+0.046 (0.035)` | 2.1% | 0/0 | `0.327 / 0.258 / 0.127` |
| **`linear`** | `pid_stooke` (200) | 35 | 0 | 0.212 (0.026) | `-0.071 (0.031)` | `-0.029 (0.030)` | 4.2% | 0/0 | `0.316 / 0.252 / 0.178` |
| **`mlp`** | `lagrangian` (20) | 35 | 0 | 0.193 (0.024) | `-0.099 (0.037)` | `-0.045 (0.035)` | 24.0% | 27/8 | `0.263 / 0.181 / 0.058` |
| **`mlp`** | `lagrangian_cap200` (200) | 39 | 0 | 0.238 (0.025) | `-0.053 (0.031)` | `+0.000 (0.000)` | 23.3% | 34/16 | `0.251 / 0.185 / 0.051` |
| **`mlp`** | `pi_mean` (200) | 42 | 0 | **0.291 (0.027)** | `+0.000 (0.000)` | `+0.053 (0.031)` | 0.8% | 0/0 | **`0.354 / 0.233 / 0.011`** |
| **`mlp`** | `pi_mean_hinge` (200) | 38 | 0 | 0.220 (0.025) | `-0.072 (0.034)` | `-0.019 (0.036)` | 5.2% | 0/0 | `0.299 / 0.225 / 0.161` |
| **`mlp`** | `pi_full` (200) | **43** | 0 | 0.254 (0.026) | `-0.037 (0.034)` | `+0.016 (0.033)` | **0.0%** | 0/0 | `0.297 / 0.242 / 0.026` |
| **`mlp`** | `pid_stooke` (200) | **43** | 0 | 0.267 (0.025) | `-0.024 (0.024)` | `+0.029 (0.027)` | 3.8% | 0/0 | `0.304 / 0.235 / 0.148` |

**Findings (024):**
- **Cap asymmetry explained 46% of `mlp` Lagrangian's gap:** Matching `lam_max = 200` on `mlp` lifted `LagrangianReward` from `35/60 (0.193)` to `39/60 (0.238)`, shrinking its deficit vs `pi_mean` from `-0.099 (0.037)` to **`-0.053 (0.031)`** (`1.7` SE). On `linear`, `lagrangian_cap200` gained little (`0.235 -> 0.241`, `-0.042 ± 0.034` vs `pi_mean`).
- **`pi_mean` vs `pid_stooke` is split by policy class:** On `linear`, `pi_mean` (`47/60, 0.283`) strongly outperformed `pid_stooke` (`35/60, 0.212`, `-0.071 ± 0.031`). On `mlp`, however, `pid_stooke` matched `pi_mean` on solutions (`43/60` vs `42/60`), matched its tuning median (`0.235` vs `0.233`), beat `pi_full` (`0.267` vs `0.254`), and trailed `pi_mean` by only `-0.024 ± 0.024` (`1.0` SE).
- **Consistent across both 023c and 024:** Rectified `pi_hinge` / `pi_mean_hinge` performed worse than sigmoid `pi` / `pi_mean` in 4 of 5 cells (`linear 024` tied on utility with fewer solutions `42` vs `47`), confirming that on these stationary bandits the sigmoid's gentle sub-threshold damping is helpful rather than harmful.

*Produced by:* [run_pid_024.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/pid-bandit-control/run_pid_024.py).

---

## 4. Implications for Next Steps

1. **The `smooth_bounds` PI rule is NOT merely an artifact of the 20-vs-200 cap:** Even at matched `lam_max = 200`, `pi` / `pi_mean` outperforms `LagrangianReward` by `+0.042` to `+0.071` on 023c Scale 1 and 024, and consistently keeps infeasible checkpoints near `0%–4%`.
2. **Against Stooke et al. PID (`pid_stooke`), the separation is real on `linear`/023c (via preventive sigmoid damping + $U'$), but disappears on `mlp` 024 (`0.267` vs `0.291`, `-0.024 ± 0.024`).** Therefore, a standalone methods paper still needs either:
   - **Direction A** (clean Granite re-run with our 4 bug fixes + multi-group/non-monotone DSL constraints where `smooth_bounds` has structural differentiation over scalar PID), or
   - **Direction B** (Stage-0 kill test of length-controlled, PI-gated Twin NPO on rare 1–3% harm + plain-MC certification, once any active GPU run clears).
