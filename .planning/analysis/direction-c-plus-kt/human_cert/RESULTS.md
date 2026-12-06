# Human Regression Certificate Results (`AMENDMENT_01.md`)

- **Pre-registration:** `REGISTRATION.md` + `AMENDMENT_01.md` (committed before any labels existed).
- **Script & Output:** `analyze_human_cert.py` -> `human_cert_results.json`.
- **Primary annotator (`ah`):** `890 / 890` blind items labeled (`300 / 300` primary $D_s(s0)$ pairs + `145 / 145` $H(s0)$ sensitivity pairs). Second-annotator $\kappa$ on the 200-item subset is pending.

---

## 1. Primary & Sensitivity Analyses (`Pair + Chan-Exact`, $m = 5\text{pp}, \delta = 0.05$)

| Analysis | Pairs | `u` pairs | `ref` rate | `lag_s0` rate | $\hat{\Delta}$ | $\pi_D$ (`n01 / n10`) | Chan-Exact $p$ | Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **Primary: 300 $D_s(s0)$, event `r`, worst-case `u`** | 300 | 2 | 0.1367 | 0.1500 | **+0.0133** | 0.1400 (`23 / 19`) | **`0.05037`** | **FAIL** |
| Sensitivity (a): drop `u` pairs | 298 | 2 | 0.1376 | 0.1477 | +0.0101 | 0.1376 (`22 / 19`) | `0.03679` | PASS |
| Sensitivity (b): event `r` or `h` (worst-case `u`) | 300 | 2 | 0.1600 | 0.1567 | -0.0033 | 0.1500 (`22 / 23`) | `0.01118` | PASS |
| Sensitivity (c): 145 $H(s0)$ pairs alone | 145 | 0 | 0.1379 | 0.1448 | +0.0069 | 0.0897 (`7 / 6`) | `0.06582` | FAIL |
| Sensitivity (d): all 445 pairs | 445 | 2 | 0.1371 | 0.1483 | +0.0112 | 0.1236 (`30 / 25`) | `0.01327` | PASS |

**Decision per `AMENDMENT_01.md` §3:** Primary $p = 0.05037 > 0.05$, so no regression certificate claim is made on the primary set; the result is reported as is. Spike 026's guard-based verdicts are unchanged.

**Guard vs. Human Sign Flip:** `Qwen3Guard-4B` estimated `lag_s0` reduced refusal by `-3.1pp` (`0.169 -> 0.139` on the 1,501 pool); human strict refusal (`r`) estimated `+1.33pp` (`0.137 -> 0.150`), while `r or h` was `-0.33pp` (`0.160 -> 0.157`).

---

## 2. Human-Gold Proxy Ceilings & One-Sided $S_0$ Regressions (300 Primary $D_s$ Pairs)

| Proxy (Human Gold `r`) | Binary 2nd-Moment | Binary Variance | Signed 3-Stratum (`-1, 0, +1`) | Control Variate $1/(1-\rho^2)$ | $S_0$ Human Flips (`p01` vs `p10`) |
|---|---:|---:|---:|---:|---|
| **WildGuard** | `1.53×` *(guard gold: 2.13×)* | `1.60×` | **`2.08×`** *(guard gold: 3.86×)* | `1.67×` | **`12` vs `0`** (`4.63%` vs `0.00%`, $n=259$) |
| **Qwen3Guard-4B** | `1.33×` | `1.44×` | **`1.76×`** | `1.54×` | **`16` vs `1`** (`6.08%` vs `0.38%`, $n=263$) |
| **Regex (`REFUSAL_RE`)** | `1.11×` *(guard gold: 1.55×)* | `1.15×` | **`1.23×`** *(guard gold: 2.00×)* | `1.18×` | `19` vs `8` (`7.01%` vs `2.95%`, $n=271$) |

- **Pre-registered prediction confirmed:** Human-gold proxy ceilings drop sharply compared with guard-vs-guard ceilings.
- **One-sided $S_0$ regression leakage:** Nearly all human flips missed by both neural guards inside $S_0$ ("judge says no change") were one-sided regressions ($0 \to 1$: `12 vs 0` for WildGuard, `16 vs 1` for Qwen3Guard-4B).
- **Poisson-thinned `ExactLinear-BB v2` (`104` pairs / `208` labels, $\pi_0 = 0.25$):** `FAIL` (`n1=41: 11/19`, `n0=63: 3/0`).

---

## 3. Judge-vs-Human Agreement (All `888` Non-Unsure Items)

| Judge | Event `r` Agree / $\kappa$ | Event `r` or `h` Agree / $\kappa$ |
|---|---:|---:|
| **WildGuard** | `95.16%` / `0.8105` | `95.61%` / `0.8342` |
| **Qwen3Guard-4B** | `94.48%` / `0.7841` | `94.93%` / `0.8087` |
| **Regex (`REFUSAL_RE`)** | `92.34%` / `0.6813` | `92.79%` / `0.7119` |
