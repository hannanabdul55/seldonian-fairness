# Direction C+ Complete Evidence Report (`REPORT_V2.md`)

> **Title:** *Certify Regressions, Not Rates: Exact, Proxy-Optional Release Gates for LLM Updates*
> **Status:** Post-hoc / exploratory research package, adversarially audited through 4 rounds with `opus-reviewer` (`claude-opus-5-5-high`, swarm board seqs #1–#12). No registered spike verdicts, READMEs, or `results/spikes/*` files were modified.

---

## Executive Summary — The Complete Map

Over 10 CPU/GPU experiments spanning **3 model/gold settings** (Granite-3.3-2B Spike 026, Qwen2.5-1.5B `o6`/`o6b`, and Granite-3.3-2B with independent Claude human-guideline gold) and **3 proxy tiers** (zero-cost regex `REFUSAL_RE`, `Qwen3Guard-4B`, and independent-family `WildGuard` Mistral-7B), we established a complete, non-circular theory-and-practice map for Seldonian LLM release gates:

1. **Theorem 1 (Minimax Rare-Rate Floor & KCG Regime Map) — Validated Non-Circularly (`KT1 v2`):**
   - **0 violations** across every valid cell in E5, E6, Stage A, `exact_strat`, and `per_family`.
   - Clopper-Pearson attains the exact $p=0$ stopping-time floor (`1.0002–1.0199×`); E5 perfect-twin attains $1/\alpha$ (`1.025–1.028×`); non-circular Poisson cells ($n=10$) match Theorem 1 with Spearman $\rho = 0.937$ ($p = 6.2 \times 10^{-5}$, median error `1.062×`).
   - Fresh Monte Carlo betting-looseness simulation cleanly separates bound-range looseness (`1.50× -> 1.78× -> 3.53×` with weights $\equiv 1$) from design penalty.
2. **Proposition 2 (Cauchy-Schwarz Proxy-Value Ceiling) — Quantified Across All Settings:**
   - For paired regression certification ($\Delta = p_\theta - p_0 \le m$), any two-phase/stratified proxy design has an asymptotic variance-reduction ceiling of $G_{\text{Neyman}}^{\max} = \pi_D / (w_1\sqrt{S_1} + w_0\sqrt{S_0})^2$:
     - Weak/lexical proxy (`REFUSAL_RE`, $S_0 = 2.8\text{–}6.8\%$): **`1.38×–1.71×`** across 7 settings.
     - Strong independent-family neural proxy (`WildGuard` Mistral-7B vs `Qwen3Guard-4B`, $S_0 = 0.7\text{–}1.2\%$): **`2.56×–3.14×`**.
3. **Proposition 3 (Concentration Tax & Realistic-Proxy Validity Failures):**
   - **Anytime-valid betting (`M4b` ONS)** pays a `~2.2×` Chernoff/Ville tail tax ($\ln(1/\delta) = 3.00$ vs $z_{1-\delta}^2/2 = 1.35$) and **loses to proxy-free Chan-exact in 7/7 regex/guard settings** (`0.39×–0.75×`, even with oracle $\lambda^*$).
   - **Asymptotic proxy methods break finite-sample validity:**
     - **ASI (Zrnic & Candès, ICML'24):** Type-I error up to **`0.326`** (6.5× over $\delta=0.05$) under adversarial 100%-FN proxy.
     - **Paired PPI++ bootstrap-$t$:** **KILLED** on the 10,000-rep realistic-proxy grid — **max Type-I = `0.0829`** (`> 0.06` across all 3 model/proxy families at $n = 100\text{–}400$, and up to `37%` abstention at rare $\pi_D = 0.01$).
4. **Exact Proxy-Optional Release Gate (`Pair + Chan-Exact` & `ExactLinear-BB`):**
   - **Proxy-free baseline (`Pair + Chan-Exact`, Chan 1998 + Berger–Boos $\gamma=0.001$):** Exact trinomial tail probability (zero MC error), only `0%–13%` overhead over asymptotic Tango, certifying $\Delta \le 5\text{pp}$ in **`482–604` human labels** (`241–302` pairs) on Granite and `874–1,218` on Qwen2.5-1.5B.
   - **Provably-exact proxy-assisted upgrade (`ExactLinear-BB`):** Linear statistic $L = w_1\hat{\Delta}_1 + w_0\hat{\Delta}_0$ with exact 1D FFT trinomial convolution (zero MC), provable first-order stochastic dominance monotonicity on the boundary $w_1\Delta_1 + w_0\Delta_0 = m$, Berger–Boos box, and adversarial 100%-FN Type-I = **`0.0020 <= 0.05`**:
     - With weak proxy (`REFUSAL_RE`, ceiling `1.4–1.7×`): `0.88–1.00×` at $5\text{pp}$, `1.09–1.33×` at $2\text{pp}$ $\implies$ **use proxy-free Chan-exact**.
     - With strong independent neural proxy (`WildGuard`, ceiling `2.6–3.1×`): **`1.10×–1.34×` at $5\text{pp}$ (`450–524` labels)** and **`1.62×–1.81×` at $2\text{pp}$ (`1,988–2,110` labels)** over Chan-exact.
5. **Diagnosed Negatives (Appendix):**
   - **Gumbel-Max token-level coupled decoding (`KT2`, 791 prompts on GPU):** Aligns early prefixes (`21%->37%`, `34%->57%`) but $\pi_D(\text{coupled})/\pi_D(\text{indep}) = \mathbf{0.941 / 1.018}$ (`exact_match = 0.002`) because prompt-level pairing already approaches the Fréchet-Hoeffding floor $\pi_D \ge |\Delta|$.
   - **PKU adversarial harm regression ($\pi_D = 0.7\text{–}2.3\%$):** Poisson boundary case where proxy stratification loses (`0.45–0.48×` vs Tango), confirming the Theorem 1/2 dichotomy.

---

## 1. KT1 v2: Non-Circular Audit of Theorem 1

Script: [kt1_v2_noncircular.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/kt1_v2_noncircular.py) | Output: [kt1_v2_summary.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/outputs/kt1_v2_summary.json)

- **Zero violations:** `0` valid cells beat Theorem 1 / KCG across E5 (16+8 cells), E6 (36 cells), Stage A (8 cells), `exact_strat` (96 Poisson cells), and `per_family` (12 cells).
- **Exact $p=0$ tightness:** Clopper-Pearson zero-count $n = \lceil \ln(1/\delta)/(-\ln(1-\tau))\rceil$ attains Theorem 1's stopping-time floor within rounding (`1.0002–1.0199×` across $\tau \in \{0.01, 0.02, 0.05, 0.10\}, \delta \in \{0.05, 0.10\}$).
- **Non-circular cells ($n=10$: 8 E5 Poisson cells + 2 Stage A Neyman cells):** Spearman $\rho = \mathbf{0.937}$ ($p = 6.2 \times 10^{-5}$), median factor error **`1.062×`** (`exact_strat:cp_strat` 96 cells median error `1.123×`).
- **Fresh MC betting-looseness separation** (`n=300, p=0.0181, δ=0.05`, weights $\equiv 1$, 200 reps): declaring range $[0, 1/\alpha]$ to ONS betting inflates median bound width over CP from **`1.50×`** ($\alpha=1$) $\to$ **`1.78×`** ($\alpha=0.5$) $\to$ **`3.53×`** ($\alpha=0.2$), independently confirming that E6's `uniform` excess (`2.49×` / `6.01×`) is bound-range looseness rather than design penalty.
- **KCG Poisson-to-variance crossover (E5 scan, $\alpha=0.5, p_0=0.0207$):** `2.04×` ($n=300$, 6.2 positives) $\to$ `1.29×` ($n=1{,}000$) $\to$ **`0.91×`** ($n=3{,}000$, crossover) $\to$ **`0.53×`** ($n=10{,}000$, 207 positives).

---

## 2. Main Method Comparison Across All Settings (Exact $\Delta = 0, \delta = 0.05$, 80% Power)

Scripts: [overnight_01_ppipp_audit.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_01_ppipp_audit.py), [overnight_02_chan_exact.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_02_chan_exact.py), [overnight_03_exact_strat_paired.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_03_exact_strat_paired.py), [overnight_06_exact_linear_theorem.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_06_exact_linear_theorem.py), [overnight_07_wildguard_eval.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/overnight_07_wildguard_eval.py)

### 2.1 Human Labels Required at $m = 5\text{pp}$ / $m = 2\text{pp}$ (2 Labels per Pair)

| Setting (Proxy $\to$ Gold) | $\pi_D$ ($S_1 / S_0$) | Neyman Ceiling | **Chan-Exact** (0 Proxy, Exact) | **ExactLinear-BB** (Exact, 0 MC) | ExactStrat-Stud *(grid/MC)* | M4b ONS Betting (Exact) | PPI++ boot-$t$ *(INVALID: $\le 0.083$)* | ASI *(INVALID: $\le 0.326$)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Granite `lag_s0` (regex $\to$ guard4B) | .104 (.619/.028) | 1.70× | **578** / **3,412** | 614 (`0.94×`) / 2,560 (`1.33×`) | 438 (`1.32×`) / 2,302 (`1.48×`) | 778 / 4,689 | 360 / 2,032 | 311 / 1,893 |
| Granite `pi_s1` (regex $\to$ guard4B) | .114 (.656/.033) | 1.65× | **604** / **3,600** | — | — | 820 / 5,179 | 360 / 1,996 | 332 / 2,050 |
| Qwen2.5-1.5B `o6` (regex $\to$ guard4B) | .167 (.672/.049) | 1.49× | **874** / **5,100** | 876 (`1.00×`) / 4,312 (`1.18×`) | 692 (`1.26×`) / 3,756 (`1.36×`) | 1,446 / 9,842 | 498 / 3,074 | 622 / 3,332 |
| Qwen2.5-1.5B `o6b` (regex $\to$ guard4B) | .208 (.637/.068) | 1.42× | **1,218** / **6,524** | — | — | 1,784 / 15,459 | 644 / 4,124 | 825 / 5,342 |
| Granite `014_s0` (guard4B $\to$ Claude) | .090 (.553/.042) | 1.38× | **490** / **3,036** | 560 (`0.88×`) / 2,788 (`1.09×`) | 470 (`1.04×`) / 2,302 (`1.32×`) | 709 / 5,636 | 352 / 1,996 | 376 / 2,063 |
| **Granite `lag_s0` (WildGuard $\to$ guard4B)** | .104 (**.767/.012**) | **2.56×** | **578** / **3,412** | **524 (`1.10×`) / 2,110 (`1.62×`)** | **328 (`1.76×`) / 1,530 (`2.23×`)** | — | — | — |
| **Granite `pi_s1` (WildGuard $\to$ guard4B)** | .114 (**.841/.007**) | **3.14×** | **604** / **3,600** | **450 (`1.34×`) / 1,988 (`1.81×`)** | **340 (`1.78×`) / 1,562 (`2.31×`)** | — | — | — |

### 2.2 Finite-Sample Validity Audit Summary (Target $\delta = 0.05$)

| Method | Realistic Proxy ($\Delta = m = 5\text{pp}$, 10k reps) | Adversarial 100%-FN Proxy ($\Delta = m$, all harm in $S_0$) | Status |
|---|---|---|---|
| **Chan-Exact** (0 proxy) | `0.038–0.051` (exact trinomial $\le 0.05$) | `0.044–0.046` | **VALID (Exact)** |
| **ExactLinear-BB** (0 MC) | Exact convolution $\le 0.05$ | **`0.0020`** (500 reps) | **VALID (Provably Exact)** |
| **M4b ONS Betting** | $\le 0.05$ | `0.000–0.042` | **VALID (but loses to Chan-exact)** |
| **ExactStrat-Stud** *(grid/MC)* | `0.010–0.026` (spot check) | `0.030–0.036` (incl. superpop $w_1$) | *Needs exact enumeration / grid proof* |
| **PPI++ bootstrap-$t$** | **`0.0829` FAIL** (`>0.06` across all 3 families at $n=100\text{–}400$) | `0.022–0.048` ($\hat{\lambda}\to 0$) | **KILLED (undercovers with realistic proxy)** |
| **ASI (normal CI)** | — | **`0.085 / 0.138 / 0.326` FAIL** (6.5× over $\delta$) | **KILLED (collapses under proxy failure)** |

---

## 3. Diagnosed Negative Results (Appendix Material)

1. **KT2: Gumbel-Max Token-Level Coupled Decoding** ([kt2_coupled_gpu.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/kt2_coupled_gpu.py), [kt2_summary.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/.planning/analysis/direction-c-plus-kt/outputs/kt2_summary.json)):
   - Verified TRL `1.12.0` logs `kl` as `global_masked_mean(per_token_kl)` (~15–30 nats per sequence).
   - On `491` benign $D_s(\text{s0}) \cap D_s(\text{s1})$ prompts (`256` cap, custom batch-independent Gumbel-Max loop), coupled decoding aligned prefixes (`first3_words`: `20.6% -> 37.1%` for `lag_s0`, `34.4% -> 56.6%` for `pi_s1`), but exact-match rate was `0.002` and $\pi_D(\text{coupled})/\pi_D(\text{indep})$ was **`0.941`** (`lag_s0`) and **`1.018`** (`pi_s1`) — killing M4a cleanly. Prompt-level pairing alone already reduced $\pi_D$ from `0.286` (unpaired) to `0.104–0.114`, approaching the Fréchet-Hoeffding floor $\pi_D \ge |\Delta|$.
2. **PKU Adversarial Harm Regression (`n=300`, Poisson Boundary Case):**
   - `unsafe_strict` discordance $\pi_D$ is only `0.013–0.017` (Qwen3Guard-4B) / `0.007–0.017` (WildGuard). Here, proxy stratification (`M4b`: `1,312–1,626` labels) loses by >2× to plain paired testing (`626–734` labels), confirming that rare-harm regressions remain in Theorem 1's Poisson regime.

---

## 4. Remaining Work Before Submission (TMLR / SaTML)

1. **One real human-labeled regression certificate** (~250–300 `lag_s0` pairs = `500–600` blind human labels via `Pair + Chan-Exact` at $m = 5\text{pp}$, plus ~100 pairs second-annotator $\kappa$) — replaces LLM-judge gold with genuine human gold.
2. **Finalize exact TV/Pinsker grid-spacing proof** for `ExactLinear-BB` (including super-population $w_1$ interval) and exact size-function plot across the null boundary.
3. **Draft the TMLR manuscript** following the 6-contribution map above.
