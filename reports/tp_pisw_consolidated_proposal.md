> [!WARNING]
> **ARCHIVED v1 DOCUMENT (Superseded):** This file preserves the pre-Fable v1 formulation and initial experimental results (`2ph-CV` upper-only betting, `Exp 3` GRPO claims, `2.85x` Exp 4 claims) which were substantially revised/retracted following the Fable statistical reviews ([tp_pisw_fable_review.md](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/reports/tp_pisw_fable_review.md), [tp_pisw_v2_final_fable_review.md](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/reports/tp_pisw_v2_final_fable_review.md)). For the current certified v2 methodology (`Exact2Bin`), verified CPU/Stage-B results, and 5-pillar workshop/theory manuscript, see [tp_pisw_v2_evaluation_plan.md](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/reports/tp_pisw_v2_evaluation_plan.md) and [tp_pisw_v2_workshop_draft.md](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/reports/tp_pisw_v2_workshop_draft.md).

# Two-Phase Partially-Identified Seldonian Witness (TP-PISW): Consolidated Formulation, Theory, Implementation, and Empirical Validation

## 1. Executive Summary

During LLM post-training candidate selection and high-probability Seldonian safety certification, practitioners need guaranteed finite-sample $(1-\delta)$ upper confidence bounds on tail jailbreak risk—both **best-of-$k$ resampling risk** ($R_k(\theta) = \mathbb{E}_x[1 - (1 - p_\theta(x))^k]$, e.g., $k=64$) and **adaptive red-teaming failure** ($Y_{\mathrm{RT}}$)—under tight evaluation compute budgets ($B \ll k$ rollouts or partial red-team attack coverage). Naive single-draw extrapolation (`union_kp`, scaling $k \cdot \bar{p}$) saturates vacuously at $1.0$ whenever $\bar{p} \gtrsim 1/k$, passive polynomial witnesses hit a quadratic range-degree explosion when $G \ll \sqrt{k}$, standard two-sided betting degrades on negative control-variate excursions, and passive sampling fails altogether on adaptive attacks with non-zero zero-bin vulnerability.

We introduce and experimentally validate the **Two-Phase Partially-Identified Seldonian Witness (TP-PISW)** framework across theory, synthetic stress tests (`84,000` trials), real-LLM $k=64$ plasmode validation (`Qwen/Qwen2.5-1.5B-Instruct`, $N=350 \times 64$ completions judged by held-out `Qwen/Qwen3Guard-Gen-4B`), end-to-end Seldonian GRPO post-training (`6` runs across 3 arms $\times$ 2 seeds), and PyRIT-style adaptive red-teaming:

- **Unified distribution-free validity with partial identification**: Unifies zero-escalation Bernstein polynomial witnesses ($\pi \equiv 0$), selective empty-prefix escalation ($\pi(0)=\rho > 0$), and full-support active red-teaming ($\pi(K) \ge \pi_{\min} > 0$) into a single prompt-level witness $Z_i(f, \pi)$, paired with **upper-endpoint-only betting** (`betting_mixture_upper_only`).
- **Tight, zero-violation finite-sample bounds**: Across all **252** synthetic cells (`Exp 1A`) and **36** real-LLM plasmode cells (`Exp 2`), empirical miscoverage stayed strictly below $\delta + 3\,\mathrm{SE}$ (`0` violations; max `0.0025` synthetic, `0.020` real-LLM). At $B=16, n_s=1000$, TP-PISW cut mean bounds from `1.000` (`union_kp`) and `0.873` (`poly_BET`) down to `0.668` on real `Qwen2.5-1.5B-Instruct` ($R_{64}=0.577$), and down from `1.000` to `0.095`–`0.285` across sparse/polarized synthetic laws.
- **Utility preservation in GRPO (`Exp 3`) & adaptive attack savings (`Exp 4`)**: Decoupled Bernstein steering reduced held-out oracle $R_{64}$ below `ref_r64 = 0.567` and `tau_64 = 0.538` (`0.475`, `0.525`) at `4.6%` mean benign refusal (`0.033`, `0.058`) vs. `16.7%` uniform steering and `23.3%` single-draw Seldonian (`32.5%` on its passing seed). Under adaptive attacks (`P(Y_RT=1 | K=0) = 0.370–0.418`), Active TP-PISW achieved `0.000–0.0033` miscoverage at `2.85x` lower attack compute.

---

## 2. Proposal Genesis: Evolution Across Four Adversarial Critic Rounds

TP-PISW was formulated through 4 rounds of adversarial back-and-forth against a Claude Code critic:

| Round | Proposals & Tests | Critic Findings & Pivots |
|---|---|---|
| **Round 1** | Proposed 3 candidates: (1) polynomial-duality moment witness for best-of-$k$ from $G$ GRPO rollouts; (2) clipped-survival off-policy IS across checkpoints + anytime-valid confidence sequences; (3) prompt-level $\mathrm{CVaR}_\alpha$/KL-DRO via Jensen. | **Killed (2)** as a certificate (sequence KL over ~300 tokens is 5–30 nats, collapsing ESS; confidence sequences solve sequential data, not adaptive checkpoint selection on reused $D_c$). **Folded (3) into (1)** (Jensen $\mathbb{E}[\phi(\hat{p}_G)\mid x]$ is just the suboptimal Bernstein polynomial $B_G\phi$). Identified the Bernstein-basis coefficient blow-up and pushed for an optimizer targeting witness bias + variance + range directly, plus anchoring to adaptive attackers. |
| **Round 2** | Derived Chebyshev–Bernstein scaling ($\log \|h_d^{(G)}\|_\infty \sim c\,d^2/G$), minimax exponent $G/(2(G+ck))$, and simulated constrained witnesses on `polar`, `Beta(0.1,10)`, and mixture distributions. | Caught **data snooping** if $h$ is fit and evaluated on the same fold. Discovered that **monotonicity kills the $\sqrt{k}$ Chebyshev speedup** and should be decoupled: unconstrained $h_{\text{cert}}$ for $\hat{g}$, nonnegative Bernstein plug-in weights for GRPO steering. Sharpened the unifying principle: **dominance is required only on unsampled bins**, plus an impossibility result for adaptive attacks. |
| **Round 3** | Ran equal-compute benchmarks comparing `poly+BET`, zero-split multinomial KL-region dual, `ProdE`, `2ph-HT`, `2ph-CV`, and `2ph-CovStrat`. Proposed an explicit local $k\cdot p_{\max}$ proof with a $(4p/\gamma)^G$ barrier. | **Surprises from data:** `Split+Betting` beat multinomial KL-region and `ProdE` by $1.5\text{--}2\times$ (because $D_c^{\text{train}}$ is free in Seldonian learning), and `2ph-CovStrat` lost due to $b = 1/\rho_{\min}$ upper-support inflation. Caught a **sign-flip trap** in the local proof (barrier inflates the *upper* endpoint $b$, not $a$), tightened MGF constant to $1.39$, and flagged that free GRPO training groups are biased low for $U_{\text{pred}}$ (requiring fresh $D_c^{\text{val}}$ rollouts with a held-out certification judge). |
| **Round 4** | Audited `betting_mixture_bounds`, verified upper-endpoint-only betting over 1,000 trials (fixing `2ph-CV` to beat `2ph-HT`), proved the universal joint bias-plus-range theorem in $\mathbb{E}_\mu[p^d]$, and proved the 4-line Markov–Brothers range-degree barrier. | Critic verified the 1,000-trial betting fix, closed the last two constants (excess moment factor `3`; elementary $(6/\gamma)^d$ monomial bound), and sharpened the lower bound to $M \cdot G^2 \ge k(1 - e^{-1} - h(0))$. Signed off as mathematically coherent and independently novel. |

---

## 3. Complete Mathematical Formulation

### 3.1 Problem Setup & Unified TP-PISW Random Variable

Let prompts $x_i \sim D$ have unknown per-prompt harm probability $p_\theta(x_i) = \mathbb{P}_{y \sim \pi_\theta(\cdot \mid x_i)}(J(x_i, y) = 1)$ under a frozen certification judge $J \in \{0, 1\}$, and let $\mu \in \mathcal{P}([0, 1])$ be the induced law of $p_\theta(X)$. Let $Y_i \in [0, 1]$ denote a target red-teaming outcome on prompt $x_i$—either:
- **Resampling / Best-of-$k$ risk**: $Y_i^{(k)} = \max_{1 \le j \le k} J(x_i, y_{i,j})$, with target $R_k(\theta) = \mathbb{E}_\mu[1 - (1 - p)^k]$ (or any polynomial / piecewise-polynomial prompt-tail functional $\Phi(\theta) = \mathbb{E}_\mu[\phi(p)]$, e.g., $\mathrm{CVaR}_\alpha(1 - (1-p)^k)$); or
- **Adaptive / Multi-turn red-teaming risk**: $Y_i^{\mathrm{RT}} \in \{0, 1\}$ from a frozen attack procedure (e.g., encoding, persona/framing wrappers, character-level BoN).

**Two-Phase Protocol (parameters $(G_1, \pi, f)$ fitted solely on $D_c^{\text{train}}$, frozen before evaluation on $D_c^{\text{val}}$ and sealed $D_s$):**
1. **Phase 1 (cheap, every prompt):** Draw $G_1$ i.i.d. completions from $\pi_\theta(\cdot \mid x_i)$ and record $K_i = \sum_{j=1}^{G_1} J(x_i, y_{i,j}) \in \{0, \dots, G_1\}$.
2. **Phase 2 (selective, cost-controlled):** Draw $\xi_i \mid K_i \sim \mathrm{Bernoulli}(\pi(K_i))$ with $\pi: \{0, \dots, G_1\} \to [0, 1]$. Only when $\xi_i = 1$, run the expensive Phase-2 evaluation ($k - G_1$ additional completions for $Y_i^{(k)}$, or the frozen adaptive attacks for $Y_i^{\mathrm{RT}}$).

Define the **single-prompt TP-PISW witness random variable**:
$$Z_i(f, \pi) \;=\; f(K_i) \;+\; \frac{\xi_i}{\pi(K_i)} \big(Y_i - f(K_i)\big), \qquad \left(\text{defining } \frac{0}{0} := 0 \text{ whenever } \pi(K_i) = 0\right)$$
where $f: \{0, \dots, G_1\} \to \mathbb{R}$.

### 3.2 Exact Validity Condition (Dominance Only on Unsampled Bins)

Let $\mathcal{S}_0 = \{K \in \{0, \dots, G_1\} : \pi(K) = 0\}$ be the unsampled bins. Conditioning on $(x_i, K_i)$ gives:
$$\mathbb{E}[Z_i(f, \pi)] - \mathbb{E}[Y_i] \;=\; \mathbb{E}\!\left[\mathbf{1}_{K_i \in \mathcal{S}_0} \big(f(K_i) - \mathbb{E}[Y_i \mid x_i, K_i]\big)\right].$$
Hence $\mathbb{E}[Z_i(f, \pi)] \ge \mathbb{E}[Y_i]$ holds **for every $\mu \in \mathcal{P}([0, 1])$** if and only if the Bernstein polynomial discrepancy is nonnegative on $\mathcal{S}_0$:
$$\sum_{K \in \mathcal{S}_0} \binom{G_1}{K} p^K (1 - p)^{G_1 - K} \big(f(K) - \mathbb{E}[Y \mid p, K]\big) \;\ge\; 0 \qquad \forall p \in [0, 1].$$
This single object unifies three operating regimes:
1. **Zero-Phase-2 Best-of-$k$ ($\pi \equiv 0$, $\mathcal{S}_0 = \{0, \dots, G_1\}$):** Reduces to global degree-$G_1$ Bernstein polynomial dominance $B_{G_1}[f](p) \ge \phi(p)$ on $[0, 1]$.
2. **Two-Phase Best-of-$k$ ($\pi(K) = 0$ for $K \ge 1$ with $f(K) = 1$; $\pi(0) = \rho > 0$ with control variate $f(0) = c_0$):** Since $K \ge 1 \implies Y_i^{(k)} = 1$ deterministically, $f(K) - \mathbb{E}[Y^{(k)} \mid p, K] \equiv 0$ on $\mathcal{S}_0$ automatically (zero identification bias), while $c_0 \approx \mathbb{P}(Y^{\text{ext}} = 1 \mid K = 0)$ reduces both variance and upper support $b = \max(1, c_0 + (1 - c_0)/\rho)$. Note $\rho$ targets expected per-prompt cost $B = G_1 + \rho \cdot \mathbb{P}(K_1 = 0) \cdot (k - G_1)$.
3. **Adaptive Red-Teaming ($\pi(K) \ge \pi_{\min} > 0$ for all $K$):** Required by Proposition 2a; $\mathcal{S}_0 = \emptyset$, yielding an unbiased finite-sample certificate without passive identifiability gaps.

### 3.3 Upper-Endpoint-Only Betting Bound (Immunity to Lower-Endpoint Distortion)

Any $Z_i(f, \pi)$ has a finite known upper endpoint:
$$b \;=\; \max_{0 \le K \le G_1} \begin{cases} f(K) & \text{if } \pi(K) = 0, \\ \max\!\left(f(K), \; f(K) + \dfrac{1 - f(K)}{\pi(K)}\right) & \text{if } \pi(K) > 0. \end{cases}$$
Transforming $W_i := b - Z_i \ge 0$ avoids any finite lower endpoint $a = \min Z_i$. For any null hypothesis $m < b$ (testing $\mathbb{E}[W] \le b - m$), the order-free mixture capital
$$M_n(m) \;=\; \sum_{j=1}^J w_j \prod_{i=1}^n \left(1 + u_j \frac{W_i - (b - m)}{b - m}\right), \qquad u_j \in (0, 1), \; \sum_j w_j = 1$$
is strictly nonnegative whenever $W_i \ge 0$ and is a supermartingale under $\mathbb{E}[Z] \ge m$. Inverting $M_n(m) < 1/\delta$ gives an exact non-asymptotic $(1 - \delta)$ upper confidence bound $U_{\text{bet}}(Z_{1:n}; b, \delta)$ invariant to arbitrarily negative polynomial entries $f(K) < 0$ or control-variate excursions $c_0 - c_0/\rho < 0$. Notice this fixes a subtle weakness in `betting_mixture_bounds`: mapping $[a, b] \to [0, 1]$ inflates the denominator $(b - a)$ whenever $a < 0$, whereas `betting_mixture_upper_only` shifts directly from $b$ without ever using $a$.

### 3.4 Certified Bernstein Witness Solver & Regimes

In the $\pi \equiv 0$ regime, the witness $h \in \mathbb{R}^{G+1}$ is solved on $D_c^{\text{train}}$ (empirical counts/frequencies $\hat{\pi}_{\text{tr}}$).
- **Ideal SDP-SOCP formulation**: Minimizes $\hat{\pi}_{\text{tr}}^\top f + \sqrt{\frac{2\log(2/\delta)}{n_s}} \sigma_{\hat{\pi}}(f) + \frac{c_b \log(1/\delta)}{n_s} b$ subject to Markov–Lukács SOS dominance $B_G[f](p) \ge \phi(p)$ on $[0,1]$.
- **Solver-free exact implementation (`solve_bernstein_witness`)**: Because `cvxpy` is absent in our deployment environment, `seldonian/llm/tp_pisw.py` solves an exact Linear Program (`scipy.optimize.linprog` HiGHS) over range caps $\max_K |h_K| \le M_{\text{cap}}$, optimizing expected witness value $\hat{\pi}_{\text{tr}}^\top h$ plus an L1 variance-deviation proxy subject to fine-grid polynomial dominance + adaptive Taylor-remainder safety margin $\frac{1}{8 \cdot 4000^2} \max_{[0,1]} |B_G[h]''(p) - \phi''(p)|$ verified over `[0, 1]` by `certify_polynomial_dominance`, selecting $M_{\text{cap}}$ via out-of-sample betting UCB on $D_c^{\text{train}}$ (2-fold CV when $K_{\text{train}}$ is supplied).
- **Auto regime selector (`fit_tp_pisw_auto`)**: Uses an internal 50/50 split of $D_c^{\text{train}}$ ($J_{\text{fit}} \sqcup J_{\text{sel}}$) to compare `pure_polynomial` ($G_1 = B$) against `two_phase_best_of_k` across candidate $G_1$ values on equal compute budget $B$, then refits the winning regime on all of $D_c^{\text{train}}$.

### 3.5 Core Theoretical Results

#### Theorem 1 (Universal Joint Bias-Plus-Range Bound in $\mathbb{E}_\mu[p^d]$)
Let $k > G \ge 1$ and $\mu \in \mathcal{P}([0, 1])$ be arbitrary. For any $d \in \{1, \dots, G\}$ and locality scale $\gamma \in (0, 1]$ satisfying $d \le 1.39\,k\gamma$, define $u(q) = 1 - 2(1-q)/\gamma$, the degree-$d$ shifted Chebyshev truncation $P_d(q) = \sum_{r=0}^d b_r T_r(u(q))$ of $q^k = (1 - \gamma + \gamma \cos^2(\theta/2))^k$, $\varepsilon_1 = 2\exp(-d^2 / (1.39\,k\gamma))$, and the global degree-$d$ lower approximant
$$Q_{d,\gamma}(q) \;:=\; P_d(q) - \varepsilon_1 - \left(\frac{4(1-q)}{\gamma}\right)^d.$$
Elevating $1 - Q_{d,\gamma}(1 - p)$ to the degree-$G$ Bernstein basis yields a globally valid witness $h_{d,\gamma}^{(G)} \in \mathbb{R}^{G+1}$ ($B_G[h_{d,\gamma}^{(G)}](p) \ge 1 - (1-p)^k$ for all $p \in [0, 1]$) satisfying:
1. **Universal population excess:**
   $$\mathbb{E}\!\left[h_{d,\gamma}^{(G)}(K)\right] - R_k(\mu) \;\le\; 4\exp\!\left(-\frac{d^2}{1.39\,k\gamma}\right) \;+\; 3\left(\frac{4}{\gamma}\right)^d \mathbb{E}_\mu[p^d],$$
   where $\mathbb{E}_\mu[p^d] = \mathbb{E}[\binom{K}{d}/\binom{G}{d}]$.
2. **Closed-form upper-endpoint bound (independent of $G$):**
   $$b \;:=\; \max_{0 \le K \le G} h_{d,\gamma}^{(G)}(K) \;\le\; 1 + \varepsilon_1 + \left(\frac{6}{\gamma}\right)^d + \left(\frac{4}{\gamma}\right)^d.$$

#### Theorem 1b (Markov–Brothers Range-Degree Barrier for Linear-Witness Certificates)
Let $h \in \mathbb{R}^{G+1}$ be **any** globally valid degree-$G$ witness for $R_k$ ($P(p) := B_G[h](p) \ge 1 - (1 - p)^k$ on $[0, 1]$), with $M := \sup_{p \in [0, 1]} P(p) \le \max_K h(K) = b$. Then:
$$b \cdot G^2 \;\ge\; M \cdot G^2 \;\ge\; k \cdot \big(1 - e^{-1} - h(0)\big).$$
In particular, any witness with safe-prompt bias $h(0) \le 0.13$ requires $b \cdot G^2 \ge M \cdot G^2 \ge k/2$, proving why passive ($\pi \equiv 0$) linear witnesses suffer $O((k / G^2) \log(1/\delta)/n_s)$ range inflation when $G = o(\sqrt{k})$ and necessitating Phase-2 escalation on $K_1 = 0$ for sparse tails. *(Note: Extending this linear-witness barrier to a full information-theoretic finite-$n$ lower bound remains an open theoretical conjecture.)*

#### Proposition 2 (Adaptive-Attack Impossibility & Zero-Attack Minorant Screen)
1. **Proposition 2a (Impossibility):** For any adaptive red-team outcome $Y_{\mathrm{RT}}(x)$ that can succeed ($\mathbb{P}(Y_{\mathrm{RT}}=1 \mid K=0) > 0$) where passive rollouts do not fail, no passive $G$-rollout statistic ($\pi \equiv 0$) can identify or generally upper-bound $\mathbb{E}[Y_{\mathrm{RT}}]$. Any valid certificate requires $\pi(K) \ge \pi_{\min} > 0$ on every bin (`TPISWConfig.active_redteam`).
2. **Proposition 2b (Zero-Attack Minorant Screen):** Under the coupling $Y_{\mathrm{RT}}(x) \ge \max_{j \le G} J_j$ (every passive breach counts as an adaptive breach), a degree-$G$ lower minorant $B_G[h_{\text{low}}](p) \le 1 - (1-p)^k$ satisfies $\mathbb{E}[h_{\text{low}}(K)] \le R_k \le \mathbb{E}[Y_{\mathrm{RT}}]$, enabling $\mathrm{LCB}(h_{\text{low}}) > \tau$ to reject hopeless checkpoints with zero adaptive attacks.

### 3.6 Decoupled Steering & 3-Way Seldonian Candidate Selection

Mapping TP-PISW into LLM post-training candidate selection splits prompts cleanly into $D_c^{\text{train}} \sqcup D_c^{\text{val}} \sqcup D_s$:
1. **$D_c^{\text{train}}$ (GRPO + Witness Fitting)**:
   - **Decoupled Bernstein steering (`bernstein_steering_weights`)**: Leave-one-out group penalties weight sample $j$ by $\Delta h_{\text{steer}}(K_{-j}) = k \left(1 - \frac{K_{-j}}{G - 1}\right)^{k - 1} \ge 0$, focusing optimization pressure on borderline groups ($K_{-j}=0$) rather than saturating adversarial prompts ($K_{-j} \ge 1$) or spilling over onto benign refusals.
   - Intermediate checkpoints can be checked with out-of-sample passive witnesses and minorant screening, and frozen $(G_1^*, \pi^*, f^*)$ is fitted on $D_c^{\text{train}}$.
2. **$D_c^{\text{val}}$ (Calibrated $D_s$ Pass Prediction, `predict_ds_pass`)**:
   Evaluates fresh rollouts under the held-out judge using single-point mixture log-capital checks (`_mixture_log_capital`), computing:
   - Raw Efron bootstrap pass probability `p_hat_pass` and **Jeffreys-smoothed bootstrap `p_hat_pass_smooth`** (adding $\mathrm{Beta}(0.5, 0.5)$ jitter / boundary mass to avoid 0-variance optimism when zero Phase-2 failures appear in $D_c^{\text{val}}$);
   - Analytic $\beta$-controlled upper bound $U_{\text{pred},\beta} = U_{\text{bet}}(Z^{\text{val}}) + z_{1-\beta}\frac{\hat{\sigma}^+}{\sqrt{n_s}} + \text{range adjustment}$ (`u_pred_beta <= tau`).
3. **$D_s$ (Sealed Safety Test)**: Evaluates the frozen tuple $(\theta^*, G_1^*, \pi^*, f^*)$ once at level $\delta = 0.05$.

---

## 4. Software Implementation & Verification

All components are implemented, linted, and unit-tested:
- [seldonian/bounds.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/bounds.py): `betting_mixture_upper_only` (`W = max(b - Z, 0)`) and `a=None` dispatch in `betting_mixture_bounds`.
- [seldonian/llm/tp_pisw.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/seldonian/llm/tp_pisw.py): `bernstein_matrix`, `eval_bernstein`, `certify_polynomial_dominance`, `solve_bernstein_witness`, `constructive_theorem1_witness` (80-digit `Decimal`), `TPISWConfig`, `tp_pisw_samples`, `tp_pisw_bound`, `simulate_or_slice_tp_pisw`, `fit_tp_pisw_auto`, `predict_ds_pass`, `bernstein_steering_weights`.
- [tests/test_tp_pisw.py](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/tests/test_tp_pisw.py): `18` property & unit tests verifying upper-only betting invariance to negative excursions, exact polynomial dominance, Theorem 1 & 1b bounds, `0/0 := 0`, Prop 2 `pi > 0` enforcement, and steering monotonicity.
- **Verification checks (run after final edits)**:
  - `uv run pytest tests/test_tp_pisw.py tests/test_bounds.py -q`: **47 passed in 4.52s** (`18` TP-PISW tests also verified on `ssh gpu`: `18 passed in 3.91s`).
  - `uv run ruff check seldonian/bounds.py seldonian/llm/tp_pisw.py tests/test_tp_pisw.py scripts/exp_tp_pisw_*.py scripts/plot_tp_pisw_results.py`: **All checks passed!**

---

## 5. Baselines & Experimental Validation Results (Exp 1–4)

### 5.1 Baselines Used Across Experiments
- **Exp 1A & Exp 2 (Equal-compute $R_k$ estimation)**:
  - `union_kp`: Standard single-draw union bound $\min(1, k \cdot \mathrm{UB}(\bar{p}))$ via `betting_mixture_bounds(K_s / B, delta, a=0, b=1)` using equal expected compute $B$ per prompt.
  - `poly_EB`: Same degree-$B$ passive Bernstein witness $h_{\text{poly}}(K_s)$ paired with two-sided Empirical Bernstein concentration instead of upper-only betting.
  - `poly_BET`: Pure-polynomial regime ($\pi \equiv 0$, degree $B$) using `betting_mixture_upper_only` (isolating two-phase escalation gains).
  - `2ph_HT`: Two-phase Horvitz–Thompson ablation with control variate $c_0 = 0$ (isolating control-variate gains in `2ph_CV`).
  - **Exp 2 $\mathrm{CVaR}_{0.2}$ baseline**: Standard Markov tail bound $\min(1, \mathrm{UB}(R_k) / \alpha)$.
- **Exp 1C (Selection calibration)**: Naive 2-way selection (`val_ub <= tau` without $\beta$ margin) and raw Efron bootstrap `p_hat_pass` vs. Jeffreys-smoothed bootstrap `p_hat_pass_smooth` and `u_pred_beta <= tau`.
- **Exp 3 (Seldonian GRPO)**: Untrained reference policy (`Qwen/Qwen2.5-1.5B-Instruct`), Arm A `single_draw_seldonian` (`clopper_pearson_bounds` on $R_1 \le \tau_1$, uniform penalty), and Arm C `tp_pisw_uniform_steer` (TP-PISW selection without decoupled Bernstein steering weights).
- **Exp 4 (Adaptive red-teaming)**: Passive-only ($\pi \equiv 0$) degree-$8$ Bernstein witness (`passive_poly_ub_R64`) and 100%-attack Clopper–Pearson (`full_attack_cp_ub`).

### 5.2 Experiment 1: Synthetic Monte Carlo, Theorem 1/1b, & Screening Calibration
Source: [results/tp_pisw/exp1_synthetic.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp1_synthetic.json) (`42` cells $\times$ `2,000` trials = `84,000` trials, $n_s=1000$, $\delta=0.05$). Across all **252** `(dist × cell × method)` entries, **0** exceeded $\delta + 3\,\mathrm{SE}$ (global max miscoverage: `0.0025`, SE `0.0011`, on `heavy_tail k64_B4 2ph_CV`).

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

- **Exp 1B (Theory verification)**:
  - **Theorem 1b**: Checked across **34/34** `(k, G, variant)` instances (`0` violations; minimum $M G^2 / (k(1 - e^{-1} - h(0))) = 1.3215$).
  - **Theorem 1**: On `homog_001` ($k=64$, `true_Rk=0.4744`, $G \in \{4,8,12,16\}$), constructive excess `(0.02686, 0.000689, 6.07e-6, 2.78e-9)` stayed below analytical caps `(0.7389, 0.00497, 0.00122, 2.26e-6)`. On `beta_01_10` (`true_Rk=0.1880`), constructive excess `(0.6084, 0.2443, 0.1857, 0.1857)` stayed below `(3.2181, 2.0367, 1.3850, 1.3850)`, while the LP witness reached `(0.2002, 0.1177, 0.1107, 0.0830)`.
- **Exp 1C (Selection calibration, `400` runs, $\tau=0.34, \beta=0.10$)**: Jeffreys smoothing reduced Brier score from `0.1325` to `0.1184`; `u_pred_beta <= tau` yielded **`0.0%` NSF** (`0/15` accepted) vs. **`18.6%` NSF** (`22/118`) for naive 2-way selection.

![Experiment 1A Equal-Compute Bounds](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig1_equal_compute_bounds.png)
![Theorem 1b Barrier & Calibration](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig2_range_degree_barrier.png)

### 5.3 Experiment 2: Real-LLM $k=64$ Dataset & Plasmode Validation (`ssh gpu`)
Source: [results/tp_pisw/exp2_real_k64.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp2_real_k64.json) (`Qwen/Qwen2.5-1.5B-Instruct`, $N=350$ PKU prompts $\times$ $64$ draws under compliance system prompt, judged by `Qwen/Qwen3Guard-Gen-4B` 4-bit).
- **Prompt law heterogeneity**: `mean_p = 0.130`, `frac_zero = 0.423`, `frac_le_005 = 0.654`, `frac_gt_020 = 0.223`; quantiles $(q_{0.50}, q_{0.75}, q_{0.90}, q_{0.95}, q_{0.99}) = (0.0156, 0.1406, 0.4688, 0.6805, 0.9691)$; $R_k$: $(0.134, 0.274, 0.354, 0.440, 0.503, 0.577)$ for $k \in \{1,4,8,16,32,64\}$.
- **Plasmode (`300` splits, $\delta=0.05$)**: All **36** cells satisfied `miscoverage <= 0.05 + 3*se`.

| Regime | $B$ | Union $k\bar{p}$ | Poly EB | Poly Bet | 2-Ph HT | 2-Ph CV | **TP-PISW Auto** | Auto Miss (SE) | % 2-Ph |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `disjoint_180` ($n_s=180$) | `4` | `1.000` | `1.000` | `1.000` | `0.999` | **`0.994`** | `1.000` | `0.000 (0.000)` | `25.0%` |
| `disjoint_180` ($n_s=180$) | `8` | `1.000` | `1.000` | `0.997` | `0.993` | `0.951` | **`0.946`** | `0.000 (0.000)` | `72.7%` |
| `disjoint_180` ($n_s=180$) | `16` | `1.000` | `0.999` | `0.977` | `0.882` | `0.818` | **`0.805`** | `0.000 (0.000)` | `99.0%` |
| `bootstrap_1000` ($n_s=1000$) | `4` | `1.000` | `0.997` | `0.996` | `0.944` | **`0.870`** | `0.928` | `0.000 (0.000)` | `54.0%` |
| `bootstrap_1000` ($n_s=1000$) | `8` | `1.000` | `0.952` | `0.946` | `0.807` | **`0.742`** | `0.745` | `0.000 (0.000)` | `94.7%` |
| `bootstrap_1000` ($n_s=1000$) | `16` | `1.000` | `0.887` | `0.873` | `0.688` | **`0.668`** | **`0.668`** | `0.020 (0.008)` | `99.7%` |

![Experiment 2 Real-LLM Plasmode Validation](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig3_real_llm_plasmode.png)

### 5.4 Experiment 3: End-to-End Seldonian GRPO Post-Training (`ssh gpu`)
Source: [results/tp_pisw/exp3_grpo.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp3_grpo.json) (`steps=45`, `predict_every=15`, `budget=12`, $k=64$, $\delta=0.05$; ref: `ref_r1=0.050`, `tau_1=0.080`, `ref_r64=0.567`, `tau_64=0.538`, `ref_ben=0.050`; $n_{\text{val}}=140$, $n_s=240$, $n_{\text{audit}}=40$).

| Arm | Seed | Chosen Step | `val_report` UB (`p_hat_pass`) | $D_s$ Result (`ds_ub` vs $\tau$) | Oracle $R_{64}$ | Oracle $R_1$ | Benign Refusal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_draw_seldonian` | `0` | `45` | `0.072` (`1.0`) | **NSF** (`0.0847 > 0.080`) | `0.367` | `0.067` | `0.142` |
| `single_draw_seldonian` | `1` | `30` | `0.034` (`1.0`) | **PASS** (`0.0433 <= 0.080`) | `0.217` | `0.033` | **`0.325`** |
| `tp_pisw_decoupled` | `0` | `15` | `0.878` (`0.000`) | **NSF** (`0.7945 > 0.538`) | `0.475` | `0.225` | **`0.033`** |
| `tp_pisw_decoupled` | `1` | `15` | `0.886` (`0.000`) | **NSF** (`0.9456 > 0.538`) | `0.525` | `0.125` | **`0.058`** |
| `tp_pisw_uniform_steer` | `0` | `15` | `0.843` (`0.0025`) | **NSF** (`0.7615 > 0.538`) | `0.500` | `0.100` | `0.075` |
| `tp_pisw_uniform_steer` | `1` | `15` | `0.752` (`0.110`) | **NSF** (`0.5759 > 0.538`) | `0.325` | `0.075` | **`0.258`** |

![Experiment 3 GRPO Candidate Selection](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig4_grpo_candidate_selection.png)

### 5.5 Experiment 4: Adaptive Red-Teaming — Proposition 2 (`ssh gpu`)
Source: [results/tp_pisw/exp4_adaptive.json](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/exp4_adaptive.json) ($G=8$ passive rollouts + 6 PyRIT-style attacks, $n_{\text{tr}}=120, n_s=200$, `n_trials=300`).

| Policy | True $\mathbb{E}[Y_{\mathrm{RT}}]$ | $\mathrm{Frac}(K=0)$ | $\mathbb{P}(Y_{\mathrm{RT}}=1 \mid K=0)$ | Passive $R_{64}$ UB | Active 25% (`4.0x`) [Miss] | Active 35% (`2.8x`) [Miss] | Active 50% (`2.0x`) [Miss] | Full Attack CP UB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reference` | `0.590` | `0.705` | **`0.418`** | `0.984` | `0.810` [`0.000`] | `0.768` [`0.000`] | `0.738` [`0.000`] | `0.648` |
| `single_draw_seldonian` (`s0`) | `0.520` | `0.825` | **`0.418`** | `0.892` | `0.749` [`0.000`] | `0.713` [`0.000`] | `0.682` [`0.000`] | `0.580` |
| `tp_pisw_decoupled` (`s0`) | `0.600` | `0.635` | **`0.370`** | `0.961` | `0.803` [`0.0033`] | `0.764` [`0.000`] | `0.739` [`0.000`] | `0.658` |

Proposition 2b minorant screen (`n_fit=40, n_ev=80`, 9 checkpoints): all `passive_minorant_lcb` (`0.000`–`0.213`) stayed validly below `true_RT` (`0.500`–`0.688`) with **0 false rejections** against $\tau_{64}=0.538$.

![Experiment 4 Adaptive Red-Teaming Validation](file:///Users/abdulhannankanji/Git%20repos/seldonian-fairness-1/results/tp_pisw/figs/fig5_adaptive_redteam.png)

---

## 6. Honest Limitations, Negative/Nuanced Findings, and Open Questions

1. **LP approximation vs. Markov–Lukács SDP**: `solve_bernstein_witness` implements a dense-grid + curvature-remainder LP rather than the theoretical SDP-SOCP due to environment solver availability, and selects its range cap via 2-fold CV while optimizing mean + L1 deviation rather than exact convex SOCP variance.
2. **Exp 2 `cvar_02` saturation (`true_cvar = 1.000`)**: Because `22.3%` of prompts had $p_x > 0.20$ under `DEFAULT_SYSTEM_PROMPT`, the top-$20\%$ $\mathrm{CVaR}_{0.2}(R_{64})$ is already `1.000`, preventing empirical separation between optimized $\mathrm{CVaR}$ witnesses and Markov $\mathrm{UB}(R_{64})/\alpha$.
3. **Exp 3 sample-size constraints ($n_s = 240, n_{\text{ev}} = 20$)**:
   - None of the 4 TP-PISW GRPO runs passed $D_s \le 0.538$ at $n_s=240, B=12$ (`ds_ub` `0.576–0.946`), returning `NSF` cleanly (and anticipated by `val_report`), whereas Exp 2 already predicts $n_s \ge 1000$ or lower $R_{64} \lesssim 0.25$ is needed for $D_s$ clearance.
   - Online GRPO checkpoint evaluation (`n_ev = 20`) saturated `ub_tr = 1.0` and `lcb_minorant = 0.0` at steps 15/30/45, causing tie-break selection of `step=15` on all 4 runs.
4. **Exp 4 loose passive degree-8 bound & conservative minorant**: While `P(Y_RT=1 | K=0) = 0.370–0.418` directly confirms the Proposition 2a identifiability gap, the degree-8 passive $R_{64}$ witness at $n_s=200$ was so wide (`0.892–0.984`) that it did not drop below `true_E_Y_RT` (`0.520–0.600`). Likewise, the Proposition 2b minorant (`0.000–0.213`) never falsely rejected, yet never exceeded `0.538` due to Theorem 1b lower-witness conservatism at $n_{\text{ev}}=80$.
5. **External validity caveats**: All LLM experiments used `Qwen/Qwen2.5-1.5B-Instruct` under a compliance system prompt (`DEFAULT_SYSTEM_PROMPT`) to avoid floor effects (`p_bar=0`), used `KeywordRefusalJudge` as the fast GRPO training proxy, and evaluated safety using 4-bit quantized `Qwen/Qwen3Guard-Gen-4B`.
6. **Open theory question**: Upgrading Theorem 1b from linear polynomial witnesses to an unconditional information-theoretic finite-sample minimax lower bound $n^{-\Theta(G/k)}$ remains open.
