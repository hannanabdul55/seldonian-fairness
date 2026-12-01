# Direction C+ Complete Evidence Report (`REPORT_V2.md`)

> **Title:** *Certify Regressions, Not Rates: Exact, Proxy-Free Release Gates for LLM Updates*
> **Status:** Post-hoc / exploratory analysis package. No registered spike verdicts, READMEs, or `results/spikes/*` files were modified. All methodological fixes from the final audit (A1–A3 and B) have been applied and re-verified in [overnight_08_exact_linear_v2.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_08_exact_linear_v2.py).

---

## Executive Summary

Across **3 model/gold settings** (Granite-3.3-2B Spike 026 with Qwen3Guard-4B gold, Qwen2.5-1.5B `o6`/`o6b` with Qwen3Guard-4B gold, and Granite-3.3-2B Spike 014 with independent Claude-judge gold) and **3 proxy tiers** (`REFUSAL_RE` regex, `Qwen3Guard-4B`, and independent-family `WildGuard` Mistral-7B), we establish a unified, non-circular map of when proxy judges can and cannot cut the human-label cost of LLM release gates:

1. **Theorem 1 (Minimax Rare-Rate Floor & KCG Regime Map — `KT1 v2`):**
   - For absolute rare rates ($p \le \tau$), uniform sampling + Clopper-Pearson attains the exact $p=0$ stopping-time floor (`1.0002–1.0199×`).
   - Across all valid cells in E5, E6, Stage A, `exact_strat`, and `per_family`, there are **0 violations** of Theorem 1 / KCG. In the pre-E5 perfect-twin toy ($n=300$), betting attains the $1/\alpha$ floor (`2.05×` and `5.14×`), and the crossover scan reproduces the KCG transition from Poisson (`2.04×` at $n=300$) to variance-dominated (`0.53×` at $n=10{,}000$).
   - A fresh Monte Carlo simulation (weights $\equiv 1$) independently confirms that E6's `uniform` excess (`2.49×` / `6.01×`) is declared-range bound looseness (`1.50× -> 1.78× -> 3.53×`), not design penalty.
2. **Switching Estimands to Paired Regressions ($\Delta = p_\theta - p_0 \le m$) Cuts Labels ~10× Without Any Proxy:**
   - Prompt-level pairing + **Chan (1998) Exact Unconditional Score Test** (Berger–Boos $\gamma = 0.001$, exact trinomial tail probability up to 31-point nuisance-grid resolution, zero Monte Carlo) certifies $\Delta \le 5\text{pp}$ in **`482–604` human labels** (`241–302` pairs) on Granite and `874–1,218` on Qwen2.5-1.5B — paying only `0%–13%` overhead over asymptotic Tango (1998), with zero proxy judge and zero calibration-carry assumption.
3. **Proposition 2 (Binary Proxy-Value Ceiling):**
   - For stratifying on the *binary* proxy-discordance indicator $S_1 = \{\hat{d}_i \ne 0\}$, the Cauchy-Schwarz Neyman ceiling $G_{\text{Neyman}}^{\max} = \pi_D / (w_1\sqrt{S_1} + w_0\sqrt{S_0})^2$ caps the maximum asymptotic variance reduction over plain paired sampling:
     - Lexical/guard proxies (`REFUSAL_RE`, `Qwen3Guard-4B` $\to$ Claude-judge): **`1.38×–1.70×`** (95% bootstrap CIs `[1.20, 2.24]`).
     - Independent-family neural proxy (`WildGuard` Mistral-7B $\to$ `Qwen3Guard-4B`): pinned on **1,501 held-out `lag_s0` prompts** and **1,135 held-out `pi_s1` prompts** (`outputs/fresh_pool_summary.json`): $S_0 = \mathbf{1.65\%}$ (`22/1333`, 95% CP CI `[1.04%, 2.49%]`) and $\mathbf{1.88\%}$ (`19/1010`, `[1.14%, 2.92%]`), pinning the asymptotic binary Neyman ceiling at **`2.24×–2.27×`** (down from noisy 491-prompt `2.56×–3.14×`).
4. **Why Proxy Judges Rarely Pay Under an Exact Finite-Sample Guarantee:**
   - **Asymptotic proxy methods suffer severe finite-sample miscalibration** at realistic human-labeling budgets (`165–844` labels, $\delta = 0.05$, 10,000 reps):
     - **Paired PPI++ bootstrap-$t$:** Type-I error up to **`0.0829`** (`> 0.06` across all 3 model/proxy families at $n = 100\text{–}400$, and up to `37%` abstention at $\pi_D = 0.01$).
     - **ASI (Zrnic & Candès, ICML'24):** Type-I error **`0.060–0.105`** on *realistic* proxies (`n_gen = 300–1200`), and up to **`0.326`** (6.5× over $\delta$) under an adversarial 100%-FN proxy.
   - **Concentration-based exact bounds (`M4b` ONS betting)** pay a `~2.2×` Chernoff/Ville tail tax ($\ln(1/\delta) = 3.00$ vs $z_{1-\delta}^2/2 = 1.35$) and **lose to proxy-free Chan-Exact in 7 of 7 settings** (`0.39×–0.75×`).
   - **Exact-distribution stratified tests (`ExactLinear-BB v2`, fixed A1–A3, exact up to nuisance-grid resolution, zero MC, super-population $w_1$ CI at $N_{\text{pool}} = 2{,}000$):** Hold strict finite-sample validity (`0.000–0.009 <= 0.05` across boundary, interior $H_0$, and 100%-FN adversarial corners), **but** once super-population $w_1$ uncertainty and Berger–Boos nuisance-box overhead are accounted for, they yield **`0.65×–0.97×`** vs Chan-Exact at $m = 5\text{pp}$ across all 5 proxy tiers, and only **`1.13×–1.19×`** at $m = 2\text{pp}$ even with WildGuard (while losing by nearly 3× — `0.36×–0.37×` — on the PKU rare-harm Poisson boundary).
5. **Recommended Practical Release-Gate Recipe:** **Prompt-Pair + Chan-Exact** (`~480–600` blind human labels at $m = 5\text{pp}$). Under an exact finite-sample super-population guarantee, a proxy judge is not worth the complexity or calibration risk at human-feasible margins.

---

## 1. KT1 v2: Non-Circular Verification of Theorem 1

Script: [kt1_v2_noncircular.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/kt1_v2_noncircular.py) | Output: [kt1_v2_summary.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/outputs/kt1_v2_summary.json)

- **Zero violations:** `0` valid cells beat Theorem 1 / KCG across E5 (16+8 cells), E6 (36 cells), Stage A (8 cells), `exact_strat` (96 Poisson cells), and `per_family` (12 cells).
- **Exact $p=0$ tightness:** Clopper-Pearson zero-count sample size $n = \lceil \ln(1/\delta)/(-\ln(1-\tau))\rceil$ attains Theorem 1's stopping-time floor within rounding (`1.0002–1.0199×`).
- **E5 perfect-twin tightness & KCG crossover:** At $n=300$ ($\mathbb{E}[\text{pos}] = 6.2$), defensive-mixture betting attains $1/\alpha$ (`5.14×` vs `5.0` at $\alpha=0.2$; `2.05×` vs `2.0` at $\alpha=0.5$). As $n$ grows into the variance regime ($\alpha=0.5$), betting/CP crosses below 1.0: `2.04×` ($n=300$) $\to$ `1.29×` ($n=1{,}000$) $\to$ **`0.91×`** ($n=3{,}000$) $\to$ **`0.53×`** ($n=10{,}000$).
- **Fresh MC bound-looseness separation** (`n=300, p=0.0181, δ=0.05`, weights $\equiv 1$, 200 reps): Declaring range $[0, 1/\alpha]$ to ONS betting inflates median bound width over CP from `1.50×` ($\alpha=1$) $\to$ `1.78×` ($\alpha=0.5$) $\to$ `3.53×` ($\alpha=0.2$), isolating declared-range looseness from design penalty without circularity.

---

## 2. Proxy-Ceiling Ladder: Exact Gain vs. Asymptotic Ceiling

Scripts: [overnight_02_chan_exact.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_02_chan_exact.py), [overnight_08_exact_linear_v2.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_08_exact_linear_v2.py) | Outputs: [overnight_02_chan_exact.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/outputs/overnight_02_chan_exact.json), [overnight_08_exact_linear_v2.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/outputs/overnight_08_exact_linear_v2.json)

Human labels required for 80% power at exact $\Delta = 0, \delta = 0.05$ (2 labels/pair; `ExactLinear-BB v2` uses fixed $\pi_0 = 0.25$, exact up to nuisance-grid resolution, super-population $w_1$ CI at $N_{\text{pool}} = 2{,}000$):

| Setting (Proxy $\to$ Gold) | $S_0$ Counts [95% CP CI] | Binary Neyman Ceiling [95% Boot CI] | **Chan-Exact** (0 Proxy) `5pp / 2pp` | **ExactLinear-BB v2** (Superpop) `5pp / 2pp` | Gain vs. Chan-Exact `5pp / 2pp` | Finite-Pool `ExactLinear-BB` `5pp / 2pp` |
|---|---|---|---|---|---|---|
| Granite `014_s0` (guard4B $\to$ Claude-judge) | `19/453` `[2.5%, 6.5%]` | `1.38×` `[1.20, 1.68]` | **490** / **3,036** | 756 / 4,000 | `0.65×` / `0.76×` | 560 / 2,788 |
| Qwen2.5-1.5B `o6` (regex $\to$ guard4B) | `126/2593` `[4.1%, 5.8%]` | `1.49×` `[1.42, 1.58]` | **874** / **5,100** | 1,050 / 6,124 | `0.83×` / `0.83×` | 876 / 4,312 |
| Granite `lag_s0` (regex $\to$ guard4B) | `12/428` `[1.5%, 4.9%]` | `1.70×` `[1.42, 2.24]` | **578** / **3,412** | 824 / 3,756 | `0.70×` / `0.91×` | 614 / 2,560 |
| Granite `lag_s0` (WildGuard $\to$ guard4B) | `5/431` `[0.4%, 2.7%]` | `2.56×` `[1.95, 4.25]` | **578** / **3,412** | 700 / 3,024 | `0.83×` / **`1.13×`** | 524 / 2,110 |
| Granite `pi_s1` (WildGuard $\to$ guard4B, 491) | `3/428` `[0.1%, 2.0%]` | `3.14×` `[2.35, 7.55]` | **604** / **3,600** | 624 / 3,024 | `0.97×` / **`1.19×`** | 450 / 1,988 |
| **Pinned GPU Pool (1,501 / 1,135 held-out):** | | | | | | |
| Granite `lag_s0` (regex $\to$ guard4B, 1,501) | `42/1325` `[2.3%, 4.3%]` | **`1.62×`** | — | — | — | — |
| Granite `lag_s0` (WildGuard $\to$ guard4B, 1,501) | **`22/1333` `[1.0%, 2.5%]`** | **`2.24×`** | — | — | — | — |
| Granite `pi_s1` (regex $\to$ guard4B, 1,135) | `34/999` `[2.4%, 4.7%]` | **`1.67×`** | — | — | — | — |
| Granite `pi_s1` (WildGuard $\to$ guard4B, 1,135) | **`19/1010` `[1.1%, 2.9%]`** | **`2.27×`** | — | — | — | — |

**PKU Adversarial Harm Regression (Poisson Boundary, $m = 2\text{pp}$, WildGuard harm proxy $\to$ Qwen3Guard-4B `unsafe_strict` gold):**
- `PKU lag_s0` ($\pi_D = 0.017$): **Chan-Exact = `704`** vs. `ExactLinear-BB v2` = `1,958` (**`0.36×`**).
- `PKU pi_s1` ($\pi_D = 0.013$): **Chan-Exact = `668`** vs. `ExactLinear-BB v2` = `1,806` (**`0.37×`**).

---

## 3. Finite-Sample Validity Audit (Target $\delta = 0.05$)

Scripts: [overnight_01_ppipp_audit.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_01_ppipp_audit.py), [overnight_08_exact_linear_v2.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_08_exact_linear_v2.py), [kt3_v2_twophase.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/kt3_v2_twophase.py)

| Method | Realistic Proxy ($\Delta = m = 5\text{pp}$, 10k reps) | Adversarial 100%-FN Proxy ($\Delta = m$, all harm in $S_0$) | Verdict |
|---|---|---|---|
| **Chan-Exact** (0 proxy) | Exact trinomial $\le 0.05$ (`0.038–0.051` MC check) | `0.044–0.046` | **VALID (Exact up to $\theta$-grid)** |
| **ExactLinear-BB v2** (0 MC, fixed A1–A3) | `0.003–0.004` (boundary), `0.000` (interior $\Delta=0.08$) | `0.009` (finite-pool), **`0.001`** (superpop) | **VALID (Exact up to nuisance grid)** |
| **M4b ONS Betting** | $\le 0.05$ | `0.000–0.042` | **VALID (but loses `0.39–0.75×` to Chan-Exact)** |
| **Paired PPI++ bootstrap-$t$** | **`0.0829`** ($n=100$), **`0.0649`** ($n=200$), **`0.0615`** ($n=400$), `0.0616` ($n=800$ Claude-judge) | `0.022–0.048` ($\hat{\lambda}\to 0$) | **FINITE-SAMPLE MISCALIBRATION** |
| **ASI (normal CI, $\pi_0=0.2$)** | **`0.0864–0.1050`** (~170–180 labels), **`0.0602–0.0792`** (~330–420 labels), **`0.0549–0.0674`** (~660–844 labels) | **`0.085 / 0.138 / 0.326`** (6.5× over $\delta$) | **FINITE-SAMPLE MISCALIBRATION** |

*Note on `trust4rsi` reconciliation:* `trust4rsi` reported `0/168` misses for unpaired PPI++ bootstrap-$t$ on absolute rates where variance was larger and $\hat{\lambda}$ was smaller; on paired differences at $\Delta = m$ with an informative proxy ($\hat{\lambda} \approx 0.45\text{–}0.55$), discrete sparse residuals + fixed-$\hat{\lambda}$ bootstrap cause systematic undercoverage (`0.060–0.083`) even at $n = 400\text{–}800$.

---

## 4. Diagnosed Negative Results (Appendix Material)

1. **KT2: Gumbel-Max Token-Level Coupled Decoding** ([kt2_coupled_gpu.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/kt2_coupled_gpu.py), [kt2_summary.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/outputs/kt2_summary.json)):
   - Verified TRL `1.12.0` logs `kl` as `global_masked_mean(per_token_kl)` (~15–30 nats per sequence).
   - On `491` benign $D_s(\text{s0}) \cap D_s(\text{s1})$ prompts (`256` cap, custom batch-independent Gumbel-Max loop), coupled decoding aligned prefixes (`first3_words`: `20.6% -> 37.1%` for `lag_s0`, `34.4% -> 56.6%` for `pi_s1`), yet exact-match rate was `0.002` and $\pi_D(\text{coupled})/\pi_D(\text{indep})$ was **`0.941`** (`lag_s0`) and **`1.018`** (`pi_s1`) — killing M4a cleanly because prompt-level pairing alone already approaches the Fréchet-Hoeffding floor $\pi_D \ge |\Delta|$.
2. **Concentration-Based Two-Phase Betting (`M4b` ONS):** Loses `0.39×–0.75×` to proxy-free Chan-Exact in 7 of 7 settings due to the `~2.2×` Chernoff/Ville tail tax plus the $1/\pi_0$ range penalty on the rare $S_0$ subproblem (consistent with Theorem 1).

---

## 5. Pre-Registered Human Certificate Design (Final Remaining Experiment)

- **Fresh prompt pool:** Draw **~300 fresh `lag_s0` pairs** (~600 blind human labels) from the ~1,010 held-out prompts completely disjoint from KT2's 491 pairs (currently being generated & proxy-scored by [gpu_09_pin_s0_wildguard.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/gpu_09_pin_s0_wildguard.py)).
- **Pre-registration:** $m = 5\text{pp}$, $\delta = 0.05$, primary test = `Pair + Chan-Exact`, secondary = Poisson-thin $S_0$ at $\pi_0 = 0.25$ inside the uniform sample to evaluate `ExactLinear-BB v2` head-to-head on human gold + measure human-gold WildGuard $S_1/S_0$ contrast.
- **Inter-annotator reliability:** Second human annotator on ~100 pairs for Cohen's $\kappa$.
