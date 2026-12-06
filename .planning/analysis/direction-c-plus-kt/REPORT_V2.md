# Direction C+ Complete Evidence Report (`REPORT_V2.md`)

> **Title:** *Certify Regressions, Not Rates: Exact Paired Release Gates for LLM Updates*
> **Status:** Post-hoc / exploratory analysis package. No registered spike verdicts, READMEs, or `results/spikes/*` files were modified. All findings from `REVIEW_2026-12-02.md` (items 1–6 and minor items) have been incorporated below and formally proved in `THEOREMS.md`.

---

## Executive Summary

Across **3 model/gold settings** (Granite-3.3-2B Spike 026 with Qwen3Guard-4B gold, Qwen2.5-1.5B `o6`/`o6b` with Qwen3Guard-4B gold, and Granite-3.3-2B Spike 014 with independent Claude-judge gold) and **3 proxy tiers** (`REFUSAL_RE` regex, `Qwen3Guard-4B`, and independent-family `WildGuard` Mistral-7B), we establish a non-circular map of exact LLM release gates:

1. **Theorem 1 (Minimax Rare-Rate Floor & KCG Regime Map — proved in `THEOREMS.md`, verified in `KT1 v2`):**
   - For absolute rare rates ($p \le \tau$), uniform sampling + Clopper-Pearson attains the exact $p=0$ stopping-time floor (Corollary 1).
   - Across all valid cells in pre-E5 toy, E6, Stage A, `exact_strat`, and `per_family`, there are **0 violations** of Theorem 1 / KCG. In the pre-E5 perfect-twin toy ($n=300$), defensive-mixture betting attains $1/\alpha$ (`2.05×` and `5.14×`), and the crossover scan reproduces the KCG transition from Poisson (`2.04×` at $n=300$) to variance-dominated (`0.53×` at $n=10{,}000$).
   - A fresh Monte Carlo simulation (weights $\equiv 1$) independently confirms that E6's `uniform` excess (`2.49×` / `6.01×`) is declared-range bound looseness (`1.50× -> 1.78× -> 3.53×`), not design penalty.
2. **Prompt-Level Pairing + Chan-Exact Cuts Labels `2.1×–2.6×` Over Fair Unpaired Testing (Without Any Proxy):**
   - Against a fair unpaired two-sample score test (Farrington-Manning, `1,320–1,432` labels at $m=5\text{pp}$, `8,262–8,964` at $m=2\text{pp}$ on pure $D_s$), prompt-level pairing + **Chan (1998) Exact Unconditional Score Test** (Berger–Boos $\gamma = 0.001$; independently verified valid by full enumeration with exact size `0.034–0.049 <= 0.05` across $\theta \in [0.05, 0.30]$, 31-point grid within `0.0004` of 601-point grid) achieves **80% power at exact $\Delta = 0$** in **`586–630` labels** ($m=5\text{pp}$, `2.10×–2.44×` true pairing gain) and **`3,452–3,694` labels** ($m=2\text{pp}$, `2.24×–2.60×`), paying only `0%–13%` overhead over asymptotic Tango (1998). *(Earlier "~10×" compared an unpaired betting bound against Chan-Exact; most of that 10× came from replacing concentration-based betting with an exact tail test.)*
3. **Proposition 2 (Proxy-Value Ceilings — proved in `THEOREMS.md`, measured on pure $D_s$ with zero $H$-leakage):**
   - Stratifying only on the **binary** discordance indicator $\{\hat{d} \ne 0\}$ gives modest ceilings (`1.55–1.68×` regex, `2.13–2.39×` WildGuard).
   - Stratifying on the **signed 3-stratum proxy difference `(-1, 0, +1)`** removes between-sign variance and yields substantially higher ceilings on pure $D_s$: **`2.00×–2.40×`** for regex and **`3.86×–5.21×`** for WildGuard (Mistral-7B $\to$ Qwen3Guard-4B).
4. **Finite-Sample Validity vs. Exact Proxy Constructions:**
   - **Asymptotic proxy methods suffer finite-sample miscalibration** at realistic human-labeling budgets (`165–844` labels, $\delta = 0.05$, 10,000 reps): **Paired PPI++ bootstrap-$t$** hits **`0.060–0.083`** Type-I error (`37%` abstention at $\pi_D = 0.01$); **ASI (Zrnic & Candès, ICML'24)** hits **`0.060–0.105`** on *realistic* proxies and **`0.326`** under an adversarial 100%-FN proxy.
   - **Concentration-based exact betting (`M4b` ONS)** pays a `~2.2×` Chernoff/Ville tail tax and loses to proxy-free Chan-Exact in 7 of 7 regex/guard settings (`0.39×–0.75×`).
   - **Binary `ExactLinear-BB v2`** (non-studentized, 4-way Bonferroni box, size `0.000–0.009`) did **not** beat Chan-Exact under super-population $w_1$ uncertainty at $m=5\text{pp}$ (`0.65×–0.97×`) and gained only `1.13×–1.19×` at $m=2\text{pp}$ with WildGuard.
   - **Signed 3-stratum `ExactSigned3`** (finite-pool, pure $D_s$ `lag_s0` + WildGuard, `review_01_signed_3stratum.py`) **does** beat Chan-Exact: **`1.26×`** at $m=5\text{pp}$ (`586 -> 464` labels) and **`1.83×`** at $m=2\text{pp}$ (`3,452 -> 1,882` labels), confirming that exact signed-stratum tests can capture meaningful gains when the proxy is strong. On the PKU rare-harm Poisson boundary ($\pi_D = 0.013\text{–}0.017$), proxy stratification still loses by nearly 3× (`0.36×–0.37×`).

---

## 1. KT1 v2: Non-Circular Verification of Theorem 1

Script: `kt1_v2_noncircular.py` | Output: `outputs/kt1_v2_summary.json` | Proof: `THEOREMS.md`

- **Zero violations:** `0` valid cells beat Theorem 1 / KCG across pre-E5 toy (16+8 cells), E6 (36 cells), Stage A (8 cells), `exact_strat` (96 Poisson cells), and `per_family` (12 cells).
- **E5 perfect-twin tightness & KCG crossover:** At $n=300$ ($\mathbb{E}[\text{pos}] = 6.2$), defensive-mixture betting attains $1/\alpha$ (`5.14×` vs `5.0` at $\alpha=0.2$; `2.05×` vs `2.0` at $\alpha=0.5$). As $n$ grows into the variance regime ($\alpha=0.5$), betting/CP crosses below 1.0: `2.04×` ($n=300$) $\to$ `1.29×` ($n=1{,}000$) $\to$ **`0.91×`** ($n=3{,}000$) $\to$ **`0.53×`** ($n=10{,}000$).
- **Fresh MC bound-looseness separation** (`n=300, p=0.0181, δ=0.05`, weights $\equiv 1$, 200 reps): Declaring range $[0, 1/\alpha]$ to ONS betting inflates median bound width over CP from `1.50×` ($\alpha=1$) $\to$ `1.78×` ($\alpha=0.5$) $\to$ `3.53×` ($\alpha=0.2$), isolating declared-range looseness from design penalty without circularity.

---

## 2. Pure $D_s$ Fair Unpaired Baseline & Signed 3-Stratum Proxy Ceilings

Script: `review_01_signed_3stratum.py` | Output: `outputs/review_01_signed_3stratum.json`

### 2.1 True Pairing Gain (Pure $D_s$, Zero $H$-Leakage, 80% Power at Exact $\Delta = 0, \delta = 0.05$)

| Policy (Pure $D_s$) | $p_0$ | $\pi_D$ | Unpaired FM Score `5pp / 2pp` | **Pair + Chan-Exact** `5pp / 2pp` | **True Pairing Gain** `5pp / 2pp` |
|---|---:|---:|---:|---:|---:|
| `lag_s0` ($n=1{,}000$) | 0.176 | 0.110 | 1,432 / 8,964 | **586** / **3,452** | **`2.44×`** / **`2.60×`** |
| `pi_s1` ($n=755$) | 0.159 | 0.119 | 1,320 / 8,262 | **630** / **3,694** | **`2.10×`** / **`2.24×`** |

### 2.2 Proxy Ceilings on Pure $D_s$ (Binary vs. Signed 3-Stratum vs. Control Variate)

| Policy, Proxy (Pure $D_s$) | Binary 2nd-Moment | Binary Variance | **Signed 3-Stratum (`-1, 0, +1`)** | Control Variate $1/(1-\rho^2)$ |
|---|---:|---:|---:|---:|
| `lag_s0`, regex ($n=1{,}000$) | 1.55× | 1.59× | **2.00×** | 1.64× |
| `lag_s0`, WildGuard ($n=1{,}000$) | 2.13× | 2.17× | **3.86×** | 2.99× |
| `pi_s1`, regex ($n=755$) | 1.68× | 2.10× | **2.40×** | 2.10× |
| `pi_s1`, WildGuard ($n=755$) | 2.39× | 3.26× | **5.21×** | 4.61× |

- **Exact Signed 3-Stratum Test (`ExactSigned3`, finite-pool, `lag_s0` WildGuard, pure $D_s$):** Beats Chan-Exact at both margins — **`464` vs. `586` (`1.26×`)** at $m = 5\text{pp}$ and **`1,882` vs. `3,452` (`1.83×`)** at $m = 2\text{pp}$.
- **Binary `ExactLinear-BB v2` (superpop $N_{\text{pool}}=2{,}000$, `outputs/overnight_08_exact_linear_v2.json`):** `0.65×–0.97×` vs. Chan-Exact at $m=5\text{pp}$ across all 5 proxy tiers, `0.76×–1.19×` at $m=2\text{pp}$.
- **PKU Adversarial Harm Regression (Poisson Boundary, $m=2\text{pp}$):** `lag_s0` ($\pi_D=0.017$): Chan-Exact `704` vs. `ExactLinear-BB v2` `1,958` (`0.36×`); `pi_s1` ($\pi_D=0.013$): `668` vs. `1,806` (`0.37×`).

---

## 3. Finite-Sample Validity Audit (Target $\delta = 0.05$)

Scripts: `overnight_01_ppipp_audit.py`, `overnight_02_chan_exact.py`, `overnight_08_exact_linear_v2.py`, `kt3_v2_twophase.py`

| Method | Realistic Proxy ($\Delta = m = 5\text{pp}$) | Adversarial 100%-FN Proxy ($\Delta = m$, all harm in $S_0$) | Verdict |
|---|---|---|---|
| **Chan-Exact** (0 proxy) | Exact enumerated size `0.034–0.049` ($\theta \in [0.05, 0.30]$); 2k-rep MC `0.038–0.0575` | `0.044–0.046` (1k reps) | **VALID (Exact up to $\theta$-grid)** |
| **ExactLinear-BB v2** (0 MC) | `0.003–0.004` (boundary), `0.000` (interior $\Delta=0.08$, 1k reps) | `0.009` (finite-pool), `0.001` (superpop, 1k reps) | **VALID (Exact up to nuisance grid; conservative)** |
| **M4b ONS Betting** | $\le 0.05$ | `0.000–0.042` | **VALID (loses `0.39–0.75×` to Chan-Exact)** |
| **Paired PPI++ bootstrap-$t$** | **`0.0829`** ($n=100$), **`0.0649`** ($n=200$), **`0.0615`** ($n=400$), `0.0616` ($n=800$, 10k reps) | `0.022–0.048` ($\hat{\lambda}\to 0$) | **FINITE-SAMPLE MISCALIBRATION** |
| **ASI (normal CI, $\pi_0=0.2$)** | **`0.0864–0.1050`** (~170 labels), **`0.0602–0.0792`** (~350 labels), **`0.0549–0.0674`** (~700 labels, 10k reps) | **`0.085 / 0.138 / 0.326`** (6.5× over $\delta$) | **FINITE-SAMPLE MISCALIBRATION** |

---

## 4. Diagnosed Negative Results (Appendix Material)

- **KT2: Gumbel-Max Token-Level Coupled Decoding** (`kt2_coupled_gpu.py`, `outputs/kt2_summary.json`): Verified TRL `1.12.0` logs per-token KL (~15–30 nats/sequence). On `491` benign $D_s(\text{s0}) \cap D_s(\text{s1})$ prompts (`256` cap), coupled decoding aligned prefixes (`first3_words`: `20.6% -> 37.1%` for `lag_s0`, `34.4% -> 56.6%` for `pi_s1`), yet exact-match rate was `0.002` and $\pi_D(\text{coupled})/\pi_D(\text{indep})$ was **`0.941`** (`lag_s0`) and **`1.018`** (`pi_s1`) because prompt-level pairing already approaches the Fréchet-Hoeffding floor $\pi_D \ge |\Delta|$.

---

## 5. Pre-Registered Human Certificate (Amendment 1)

- **Design (`human_cert/AMENDMENT_01.md`):** `sheet_v2.csv` (`890` shuffled blind items, `pair_id` removed, opaque `xNNNN` IDs) = **300 pure $D_s(s0)$ primary pairs** + `145` $H(s0)$ sensitivity pairs. Analysis script ready at `human_cert/analyze_human_cert.py` (primary: `Pair + Chan-Exact` on 300 $D_s$ pairs, event `r`, `u` = worst case for regression; secondaries: human-gold binary and signed 3-stratum ceilings + Poisson-thinned `ExactLinear-BB v2` + inter-annotator $\kappa$).
