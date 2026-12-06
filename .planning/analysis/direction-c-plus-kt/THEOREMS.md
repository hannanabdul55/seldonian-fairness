# Formal Statements and Proofs (Direction C+)

> Self-contained mathematical statements and proofs for the theoretical results cited in `REPORT_V2.md` (resolving `REVIEW_2026-12-02.md` item 6).

---

## Theorem 1 — Minimax Stopping-Time Floor for Rare-Rate Certification and Regime Map

### Setup
Let $\mathcal{X}$ be a measurable prompt-response space with population distribution $D$ (marginal over prompts, induced over responses by a fixed policy $\pi$). A certification procedure interacts sequentially with an unknown binary harm indicator $c: \mathcal{X} \to \{0, 1\}$ with population harm rate $p = \mathbb{E}_D[c(Z)]$. At each step $t = 1, 2, \dots$, the procedure selects a query $Z_t \in \mathcal{X}$ using a possibly adaptive, history-dependent sampling law measurable with respect to $\mathcal{F}_{t-1} = \sigma(Z_1, c(Z_1), \dots, Z_{t-1}, c(Z_{t-1}))$ (plus exogenous randomness), observes $Y_t = c(Z_t)$, and stops at an $\mathcal{F}_t$-stopping time $N$ with $\mathbb{E}_0[N] < \infty$, outputting a certification decision $A \in \mathcal{F}_N$ ("certify $p < \tau$").

We require the procedure to be **valid at level $\delta \in (0, 1)$** without assumptions on any proxy judge:
$$P_p(A) \;\le\; \delta \qquad \text{for every distribution } P_p \text{ on } \mathcal{X} \times \{0, 1\} \text{ with } D\text{-marginal and } \mathbb{E}[c(Z)] \ge \tau.$$
Suppose the procedure achieves **power $\beta \in (\delta, 1)$** at the zero-harm distribution $P_0$ ($c \equiv 0$ a.s.), i.e., $P_0(A) \ge \beta$.

### Statement (Part A: Zero-Harm Stopping-Time Floor)
For **every** measurable region $S \subseteq \mathcal{X}$ with population mass $W(S) := D(S) \ge \tau$, let $N_S := \sum_{t=1}^N \mathbf{1}\{Z_t \in S\}$ be the total number of human labels queried inside $S$. Then:
$$\mathbb{E}_0[N_S \mid A] \;\ge\; \frac{\ln(\beta / \delta)}{-\ln\!\left(1 - \tau / W(S)\right)}.$$

### Proof (Part A)
Fix any measurable $S \subseteq \mathcal{X}$ with $W(S) \ge \tau$, and define the alternative distribution $P_S$ that shares the exact same $D$-marginal over $Z$ as $P_0$, and sets the conditional harm probability:
$$P_S(c(Z) = 1 \mid Z = z) \;=\; \begin{cases} u := \tau / W(S) & \text{if } z \in S, \\ 0 & \text{if } z \notin S. \end{cases}$$
Since $W(S) \ge \tau$, we have $u \in (0, 1]$, and the overall harm rate under $P_S$ is $W(S) \cdot (\tau / W(S)) = \tau$, so level-$\delta$ validity requires $P_S(A) \le \delta$.

Because the procedure's sampling kernel at step $t$ depends only on $\mathcal{F}_{t-1}$ and exogenous randomness, on the event $E_0 := \{Y_1 = \dots = Y_N = 0\}$ (which has $P_0(E_0) = 1$), the Radon–Nikodym derivative of $P_S$ with respect to $P_0$ on $\mathcal{F}_N$ is:
$$\frac{dP_S}{dP_0}\Big|_{\mathcal{F}_N \cap E_0} \;=\; \prod_{t=1}^N (1 - u)^{\mathbf{1}\{Z_t \in S\}} \;=\; (1 - u)^{N_S}.$$
(If $u = 1$, interpret $0^0 = 1$ and $0^k = 0$ for $k \ge 1$.) Since paths with an observed harm can also land in $A$, $P_S(A) \ge P_S(A \cap E_0) = \mathbb{E}_0[\mathbf{1}_A (1 - u)^{N_S}]$, so:
$$\delta \;\ge\; P_S(A) \;\ge\; \mathbb{E}_0\!\left[\mathbf{1}_A (1 - u)^{N_S}\right] \;=\; P_0(A)\,\mathbb{E}_0\!\left[(1 - u)^{N_S} \mid A\right] \;\ge\; \beta\,\mathbb{E}_0\!\left[(1 - u)^{N_S} \mid A\right].$$
Since $x \mapsto (1 - u)^x = e^{x \ln(1 - u)}$ is convex on $[0, \infty)$, conditional Jensen's inequality gives:
$$\delta \;\ge\; \beta\,(1 - u)^{\mathbb{E}_0[N_S \mid A]}.$$
Taking logarithms and dividing by $\ln(1 - u) < 0$ yields:
$$\mathbb{E}_0[N_S \mid A] \;\ge\; \frac{\ln(\beta / \delta)}{-\ln(1 - u)} \;=\; \frac{\ln(\beta / \delta)}{-\ln(1 - \tau / W(S))}. \qquad \square$$

### Corollaries
1. **Exact minimax tightness at $p = 0$:** Setting $S = \mathcal{X}$ ($W(S) = 1$) gives $\mathbb{E}_0[N \mid A] \ge \ln(\beta / \delta) / (-\ln(1 - \tau))$. A fixed-sample uniform Clopper-Pearson test certifies $p < \tau$ on zero positives iff $(1 - \tau)^n \le \delta$, i.e., $n = \lceil \ln(1/\delta) / (-\ln(1 - \tau)) \rceil$, which has $\beta = 1$ at $P_0$ and matches the lower bound identically up to integer rounding.
2. **Per-region allocation penalty and defensive mixtures:** If a design allocates $\mathbb{E}_0[N_S \mid A] = \rho \cdot W(S) \cdot \mathbb{E}_0[N \mid A]$ on a region $S$ with $W(S) \ge \tau$, then
   $$\mathbb{E}_0[N \mid A] \;\ge\; \frac{\ln(\beta / \delta)}{\rho \, W(S) \left(-\ln(1 - \tau / W(S))\right)} \;\ge\; \frac{\ln(\beta / \delta)}{\rho \, \tau} \cdot \left(1 - \frac{\tau}{2 W(S)}\right).$$
   For a defensive importance-sampling mixture $m = \alpha D + (1 - \alpha) q$, any unflagged region $S$ where $q(S) = 0$ and $W(S) \ge \tau$ has $\rho = \alpha$, forcing the $1/\alpha$ sample-size floor.

### Statement (Part B: General $p_0 > 0$ and Regime Map — KCG Sketch)
For a general base rate $p_0 \in (0, \tau)$ with stratum rates $\{p_S\}$ across a partition $\{S\}$ of $\mathcal{X}$, planting alternative rate $p_S + \Delta_S$ in stratum $S$ (with $\sum_S W(S)\Delta_S = \tau - p_0$) and applying the Kaufmann–Cappé–Garivier (2016) information-processing lemma gives:
$$\sum_S \mathbb{E}_{p_0}[N_S]\,\mathrm{kl}\!\left(p_S,\; p_S + \Delta_S\right) \;\ge\; \mathrm{kl}(\beta, \delta),$$
where $\mathrm{kl}(a, b) = a \ln(a/b) + (1-a)\ln((1-a)/(1-b))$.
- **Poisson / range-limited regime** ($p_S \ll \Delta_S$): $\mathrm{kl}(p_S, p_S + \Delta_S) \approx -\ln(1 - \Delta_S) \approx \Delta_S$ (linear in $\Delta_S$), so proportional allocation ($\rho_S = 1$) is minimax-optimal and proxy weighting cannot beat uniform sampling.
- **Variance-limited regime** ($\Delta_S \ll p_S(1 - p_S)$): $\mathrm{kl}(p_S, p_S + \Delta_S) \approx \frac{\Delta_S^2}{2 p_S(1 - p_S)}$ (quadratic in $\Delta_S$, inversely proportional to variance), so Neyman-like allocation across strata with unequal variances yields genuine sample-size reductions.

---

## Proposition 2 — Asymptotic Variance-Reduction Ceilings for Paired Regression Certification

### Setup
Consider paired prompts $x_i \stackrel{\text{i.i.d.}}{\sim} D$, paired differences $d_i = c(x_i, y_{\theta,i}) - c(x_i, y_{0,i}) \in \{-1, 0, +1\}$ with mean $\Delta = \mathbb{E}[d_i]$ and variance $\sigma_d^2 = \mathrm{Var}(d_i) = \pi_D - \Delta^2$ (where $\pi_D = P(d_i \ne 0)$), and a free automated proxy difference $\hat{d}_i \in \{-1, 0, +1\}$ partitioning pairs into $H$ strata $\{S_h\}_{h=1}^H$ with weights $w_h = P(S_h)$ and within-stratum variances $\sigma_h^2 = \mathrm{Var}(d \mid S_h)$.

### Statement
1. **Stratified Neyman Ceiling (arbitrary $H$-stratum partition):** Across all stratified sampling allocations $(q_1, \dots, q_H)$ with $\sum_h q_h = 1$, the minimum asymptotic variance of the unbiased stratified estimator $\hat{\Delta}_{\text{strat}} = \sum_h w_h \bar{d}_h$ per labeled pair is attained at $q_h^* \propto w_h \sigma_h$, yielding maximum asymptotic label-efficiency gain over plain paired sampling:
   $$G_{\text{Neyman}}^{\max}(\{S_h\}) \;=\; \frac{\sigma_d^2}{\left(\sum_{h=1}^H w_h \sigma_h\right)^2}.$$
   - **Binary discordance stratification ($H=2$: $S_1 = \{\hat{d} \ne 0\}, S_0 = \{\hat{d} = 0\}$):** At $\Delta = 0$, $\sigma_d^2 = \pi_D$ and $\sigma_h^2 \le S_h := P(d \ne 0 \mid S_h)$ (with equality iff $\mathbb{E}[d \mid S_h] = 0$), giving the second-moment lower bound $\pi_D / (w_1\sqrt{S_1} + w_0\sqrt{S_0})^2$ and exact variance ceiling $\sigma_d^2 / (w_1 \sigma_1 + w_0 \sigma_0)^2$.
   - **Signed 3-stratum stratification ($H=3$: $S_{-1} = \{\hat{d}=-1\}, S_0 = \{\hat{d}=0\}, S_{+1} = \{\hat{d}=+1\}$):** Separating $S_{-1}$ and $S_{+1}$ removes the between-sign variance $(\mathbb{E}[d \mid S_{+1}] - \mathbb{E}[d \mid S_{-1}])^2$ from inside $S_1$, strictly increasing $G_{\text{Neyman}}^{\max}$ whenever the proxy predicts the *direction* of flips.
2. **Control-Variate / PPI++ Ceiling:** For any linear control-variate estimator $\hat{\Delta}_{\text{CV}} = \bar{d}_n - \lambda (\bar{\hat{d}}_n - \bar{\hat{d}}_N)$ using $n$ labeled pairs and $N$ independent unlabeled proxy-scored pairs, the optimal $\lambda^* = \frac{N}{n+N}\frac{\mathrm{Cov}(d, \hat{d})}{\mathrm{Var}(\hat{d})}$ yields maximum asymptotic gain:
   $$G_{\text{CV}}^{\max}(N/n) \;=\; \frac{1}{1 - \frac{N}{n+N}\,\rho_{d,\hat{d}}^2}.$$

### Proof
For (1), the variance of $\hat{\Delta}_{\text{strat}}$ with $n_h = n q_h$ labeled pairs in stratum $h$ is $\frac{1}{n} \sum_{h=1}^H \frac{w_h^2 \sigma_h^2}{q_h}$. By Cauchy-Schwarz:
$$\left(\sum_{h=1}^H \frac{w_h^2 \sigma_h^2}{q_h}\right)\left(\sum_{h=1}^H q_h\right) \;\ge\; \left(\sum_{h=1}^H w_h \sigma_h\right)^2,$$
with equality iff $q_h \propto w_h \sigma_h$. Dividing plain paired variance $\sigma_d^2 / n$ by the minimum stratified variance gives $G_{\text{Neyman}}^{\max}$.
For (2), $\mathrm{Var}(\hat{\Delta}_{\text{CV}}) = \frac{1}{n}\mathrm{Var}(d - \lambda \hat{d}) + \frac{\lambda^2}{N}\mathrm{Var}(\hat{d}) = \frac{\sigma_d^2}{n}\left[1 - 2\lambda\rho \frac{\sigma_{\hat{d}}}{\sigma_d} + \lambda^2 \left(1 + \frac{n}{N}\right)\frac{\sigma_{\hat{d}}^2}{\sigma_d^2}\right]$. Minimizing the quadratic in $\lambda$ yields $\lambda^* = \frac{N}{n+N}\rho \frac{\sigma_d}{\sigma_{\hat{d}}}$ and minimum variance $\frac{\sigma_d^2}{n}\left(1 - \frac{N}{n+N}\rho^2\right)$. $\square$

---

## Lemma 3 — Stochastic Monotonicity and Exact $C \cap H_0$ Reduction for Linear Stratified Paired Tests

### Setup
Let $(N_{01}^{(h)}, N_{10}^{(h)}, N_0^{(h)}) \sim \mathrm{Multinomial}(n_h; p_{01}^{(h)}, p_{10}^{(h)}, 1 - \theta_h)$ independently across strata $h \in \{1, \dots, H\}$, where $\theta_h = p_{01}^{(h)} + p_{10}^{(h)}$ and $\Delta_h = p_{01}^{(h)} - p_{10}^{(h)} \in [-\theta_h, \theta_h]$. Let $L = \sum_{h=1}^H a_h \frac{N_{01}^{(h)} - N_{10}^{(h)}}{n_h}$ with fixed non-negative weights $a_h \ge 0$, and consider the composite null $H_0 = \{\sum_h w_h \Delta_h \ge m\}$.

### Statement
1. For fixed $(\theta_1, \dots, \theta_H)$, $P(L \le \ell)$ is **non-increasing** in each $\Delta_h$.
2. Consequently, for any Berger–Boos confidence box $C$ on the nuisance parameters, whenever we fix all parameters except $\Delta_0$ (say, stratum $S_0$), the supremum of $P(L \le \ell)$ over $\Delta_0 \in [-\theta_0, \theta_0]$ satisfying $w_0 \Delta_0 + \sum_{h \ne 0} w_h \Delta_h \ge m$ is attained **identically** at the least-favorable value:
   $$\Delta_0^* \;=\; \max\!\left(-\theta_0,\; \frac{m - \sum_{h \ne 0} w_h \Delta_h}{w_0}\right),$$
   provided $\Delta_0^* \le \theta_0$ (otherwise the slice $C \cap H_0$ is empty).

### Proof
Condition on the total discordant count $N_D^{(h)} = N_{01}^{(h)} + N_{10}^{(h)} \sim \mathrm{Binomial}(n_h, \theta_h)$, whose distribution depends only on $\theta_h$ and not on $\Delta_h$. Given $N_D^{(h)} = k$, we have $N_{01}^{(h)} \sim \mathrm{Binomial}(k, r_h)$ with $r_h = \frac{\theta_h + \Delta_h}{2\theta_h}$ (for $\theta_h > 0$), and $N_{01}^{(h)} - N_{10}^{(h)} = 2 N_{01}^{(h)} - k$. Since the Binomial family is stochastically increasing in $r_h$, and $r_h$ is strictly increasing in $\Delta_h$, $N_{01}^{(h)} - N_{10}^{(h)}$ increases in first-order stochastic dominance with $\Delta_h$. By independence across strata and $a_h \ge 0$, $L$ increases in first-order stochastic dominance with each $\Delta_h$, so $P(L \le \ell)$ is non-increasing in each $\Delta_h$. Part (2) follows immediately since $\Delta_0^*$ is the unique minimum feasible value of $\Delta_0$ in $[-\theta_0, \theta_0] \cap H_0$. $\square$
