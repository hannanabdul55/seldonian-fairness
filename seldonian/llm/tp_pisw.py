"""
Two-Phase Partially-Identified Seldonian Witness (TP-PISW) for LLM Red-Teaming.

Unifies passive G-rollout polynomial witnesses, two-phase selective extension sampling,
and active adaptive-red-teaming certificates under a single prompt-level random variable:

    Z_i(f, pi) = f(K_i) + (xi_i / pi(K_i)) * (Y_i - f(K_i)),   (0/0 := 0 when pi(K_i) = 0)

where K_i ~ Bin(G_1, p_theta(x_i)) is the Phase-1 violation count under a certification
judge, xi_i | K_i ~ Bernoulli(pi(K_i)) triggers Phase-2 evaluation Y_i in [0, 1] (either
k - G_1 additional i.i.d. draws for best-of-k risk R_k, or an adaptive red-team attack
Y_RT), and f: {0..G_1} -> R is a witness fitted on D_c^train.

By conditioning on (x_i, K_i), E[Z_i] >= E[Y_i] holds for EVERY prompt vulnerability
distribution mu in P([0, 1]) whenever the Bernstein discrepancy is nonnegative on the
unsampled bins S_0 = {K : pi(K) = 0}:

    sum_{K in S_0} Bin(K; G_1, p) * (f(K) - E[Y | p, K]) >= 0   for all p in [0, 1].

Bounds on E[Z_i] use upper-endpoint-only mixture betting (``betting_mixture_upper_only``),
requiring only a finite upper support b = max Z_i and remaining invariant to arbitrarily
negative lower excursions of f(K).
"""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
import math

import numpy as np
from numpy.polynomial import chebyshev as np_cheb
from scipy.optimize import linprog
from scipy.special import betainc, comb, gammaln
from scipy.stats import beta as sp_beta, binom, norm

from seldonian.bounds import (
    _mixture_log_capital,
    betting_mixture_bounds,
    betting_mixture_upper_only,
)


def bernstein_matrix(G, p_grid):
    """
    Matrix M of shape ``(len(p_grid), G + 1)`` with ``M[j, K] = Bin(K; G, p_grid[j])``.
    """
    p = np.asarray(p_grid, dtype=float)
    K = np.arange(G + 1)
    C = comb(G, K, exact=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = C[None, :] * (p[:, None] ** K[None, :]) * ((1.0 - p[:, None]) ** (G - K[None, :]))
    return np.nan_to_num(out, nan=0.0)


def eval_bernstein(h, p):
    """Evaluate degree-G Bernstein polynomial ``B_G[h](p)`` at scalar or array ``p``."""
    h = np.asarray(h, dtype=float)
    G = len(h) - 1
    p_arr = np.atleast_1d(np.asarray(p, dtype=float))
    vals = bernstein_matrix(G, p_arr) @ h
    return float(vals[0]) if np.ndim(p) == 0 else vals


def _rk_phi(p, k):
    return 1.0 - (1.0 - np.asarray(p, dtype=float)) ** k


def certify_polynomial_dominance(h, k, mode="upper", tol=1e-10):
    """
    Certify global polynomial dominance on ALL of ``[0, 1]`` for target ``phi(p) = 1 - (1-p)^k``.

    Uses exact Chebyshev interpolation of ``D(p) = B_G[h](p) - phi(p)`` (``mode='upper'``) or
    ``phi(p) - B_G[h](p)`` (``mode='lower'``) of degree ``max(G, k)``, extracts all real
    stationary points in ``[0, 1]`` via Chebyshev derivative roots, checks endpoints and a
    2,000-point grid, and shifts ``h`` by the exact worst deficit plus ``tol``.

    Returns ``(h_certified, min_margin_after_shift)``.
    """
    h = np.asarray(h, dtype=float).copy()
    G = len(h) - 1
    deg = max(G, int(k))

    def diff_fn(p):
        val = eval_bernstein(h, p) - _rk_phi(p, k)
        return val if mode == "upper" else -val

    # D(p) is an exact polynomial of degree deg, so Chebyshev interpolation of degree deg
    # recovers it to machine precision without monomial Vandermonde ill-conditioning.
    c_cheb = np_cheb.chebinterpolate(lambda u: diff_fn(0.5 * (u + 1.0)), deg)
    dc = np_cheb.chebder(c_cheb)
    cand_p = [0.0, 1.0]
    if len(dc) > 0:
        roots_u = np_cheb.chebroots(dc)
        real_mask = np.abs(roots_u.imag) < 1e-9
        u_real = roots_u.real[real_mask]
        in_unit = (u_real >= -1.0 - 1e-9) & (u_real <= 1.0 + 1e-9)
        cand_p.extend(np.clip(0.5 * (u_real[in_unit] + 1.0), 0.0, 1.0).tolist())

    dense_p = np.linspace(0.0, 1.0, 2001)
    all_p = np.unique(np.concatenate([np.asarray(cand_p, dtype=float), dense_p]))
    min_d = float(np.min(diff_fn(all_p)))
    shift = max(0.0, -min_d) + tol
    if mode == "upper":
        h_cert = h + shift
        min_margin = float(np.min(eval_bernstein(h_cert, all_p) - _rk_phi(all_p, k)))
    elif mode == "lower":
        h_cert = h - shift
        min_margin = float(np.min(_rk_phi(all_p, k) - eval_bernstein(h_cert, all_p)))
    else:
        raise ValueError(f"mode must be 'upper' or 'lower', got {mode!r}")
    return h_cert, min_margin


def _dense_p_grid():
    return np.unique(np.concatenate([
        np.linspace(0.0, 0.05, 500),
        np.linspace(0.05, 0.30, 250),
        np.linspace(0.30, 1.00, 250),
    ]))


def _solve_single_cap_lp(G, k, pi_hat, p_grid, M, phi, pen, mode, cap):
    n_vars = G + 2
    if mode == "upper":
        A_dom = np.zeros((len(p_grid), n_vars))
        A_dom[:, : G + 1] = -M
        b_dom = -phi
        A_ext = np.zeros((G + 1, n_vars))
        A_ext[np.arange(G + 1), np.arange(G + 1)] = 1.0
        A_ext[:, G + 1] = -1.0
        b_ext = np.zeros(G + 1)
        c = np.zeros(n_vars)
        c[: G + 1] = pi_hat
        c[G + 1] = pen
    elif mode == "lower":
        A_dom = np.zeros((len(p_grid), n_vars))
        A_dom[:, : G + 1] = M
        b_dom = phi
        A_ext = np.zeros((G + 1, n_vars))
        A_ext[np.arange(G + 1), np.arange(G + 1)] = -1.0
        A_ext[:, G + 1] = -1.0
        b_ext = np.zeros(G + 1)
        c = np.zeros(n_vars)
        c[: G + 1] = -pi_hat
        c[G + 1] = pen
    else:
        raise ValueError(f"unknown mode {mode!r}")

    A_list = [A_dom, A_ext]
    b_list = [b_dom, b_ext]
    if cap is not None:
        row = np.zeros((1, n_vars))
        row[0, G + 1] = 1.0
        A_list.append(row)
        b_list.append(np.array([float(cap)]))

    res = linprog(c, A_ub=np.vstack(A_list), b_ub=np.concatenate(b_list),
                  bounds=(None, None), method="highs")
    if not res.success:
        return None
    h_raw = res.x[: G + 1]
    h_cert, _ = certify_polynomial_dominance(h_raw, k, mode=mode)
    return h_cert


def solve_bernstein_witness(
    G,
    k,
    pi_hat,
    n_target,
    delta,
    mode="upper",
    target_fn=None,
    range_caps=(1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, None),
    K_train=None,
):
    """
    Solve the mean-plus-range-penalized degree-G Bernstein witness LP on training
    bin frequencies ``pi_hat`` (minimizing ``pi_hat @ h + pen * b`` with one-sided
    witness bound ``b >= max_K h_K`` for upper or ``b >= max_K (-h_K)`` for lower),
    certify global polynomial dominance over ``[0, 1]`` via Chebyshev roots and a
    2,001-point grid, and select ``range_caps`` by out-of-sample betting bound.

    When ``K_train`` has >= 40 samples, uses 2-fold out-of-fold evaluation on ``K_train``
    to pick the cap without overfitting rare bins, then refits on all of ``pi_hat``.
    Raises ``NotImplementedError`` if ``target_fn`` is provided (only certified ``R_k``
    polynomial targets are supported) and ``RuntimeError`` if HiGHS fails on all caps.
    """
    if target_fn is not None:
        raise NotImplementedError(
            "Custom target_fn (e.g. non-polynomial CVaR) is disabled until piecewise Chebyshev certification is implemented."
        )
    pi_hat = np.asarray(pi_hat, dtype=float)
    if len(pi_hat) != G + 1:
        raise ValueError(f"expected pi_hat of length {G + 1}, got {len(pi_hat)}")
    p_grid = _dense_p_grid()
    M = bernstein_matrix(G, p_grid)
    phi = _rk_phi(p_grid, k)

    n_eff = max(int(n_target), 2)
    pen = 7.0 * np.log(2.0 / delta) / (3.0 * (n_eff - 1))

    if K_train is not None and len(K_train) >= 40:
        K_arr = np.asarray(K_train, dtype=int)
        mid = len(K_arr) // 2
        folds = [(K_arr[:mid], K_arr[mid:]), (K_arr[mid:], K_arr[:mid])]
        best_score = np.inf
        best_cap = None
        for cap in range_caps:
            fold_scores = []
            for K_f, K_e in folds:
                pi_f = np.bincount(K_f, minlength=G + 1) / len(K_f)
                h_f = _solve_single_cap_lp(G, k, pi_f, p_grid, M, phi, pen, mode, cap)
                if h_f is None:
                    continue
                z_e = h_f[K_e]
                a_f, b_f = float(np.min(h_f)), float(np.max(h_f))
                if mode == "upper":
                    s = float(betting_mixture_bounds(z_e, delta, n=n_eff, a=a_f, b=b_f).upper)
                else:
                    s = -float(betting_mixture_bounds(z_e, delta, n=n_eff, a=a_f, b=b_f).lower)
                fold_scores.append(s)
            if len(fold_scores) == 2:
                avg_s = 0.5 * sum(fold_scores)
                if avg_s < best_score:
                    best_score = avg_s
                    best_cap = cap
        if best_cap is not None or best_score < np.inf:
            h_full = _solve_single_cap_lp(G, k, pi_hat, p_grid, M, phi, pen, mode, best_cap)
            if h_full is not None:
                return h_full

    counts = np.round(pi_hat * n_eff).astype(int)
    if counts.sum() == 0:
        counts[0] = n_eff
    K_eval = np.asarray(K_train, dtype=int) if K_train is not None else np.repeat(np.arange(G + 1), counts)

    best_score = np.inf
    best_h = None
    for cap in range_caps:
        h_cert = _solve_single_cap_lp(G, k, pi_hat, p_grid, M, phi, pen, mode, cap)
        if h_cert is None:
            continue
        z_eval = h_cert[K_eval]
        a_c, b_c = float(np.min(h_cert)), float(np.max(h_cert))
        if mode == "upper":
            score = float(betting_mixture_bounds(z_eval, delta, n=n_eff, a=a_c, b=b_c).upper)
        else:
            score = -float(betting_mixture_bounds(z_eval, delta, n=n_eff, a=a_c, b=b_c).lower)
        if score < best_score:
            best_score = score
            best_h = h_cert

    if best_h is None:
        raise RuntimeError(f"solve_bernstein_witness LP failed for all range_caps (G={G}, k={k}, mode={mode})")
    return best_h


def constructive_theorem1_witness(G, k, d, gamma):
    """
    Construct the explicit Theorem 1 witness ``h_{d,gamma}^{(G)}`` in ``R^{G+1}``
    valid for all prompt distributions ``mu in P([0, 1])``.

    Uses 80-digit ``Decimal`` arithmetic to compute exact Chebyshev-to-monomial-to-Bernstein
    coefficients without float64 cancellation when ``(6/gamma)^d`` is large.
    Returns dict with ``h``, ``eps1``, ``b_bound`` (``1 + eps1 + (6/gamma)^d + (4/gamma)^d``),
    ``b_actual``, ``approx_term``, ``min_margin``, and ``excess_bound(E_p_d)``.
    """
    if not (1 <= d <= G):
        raise ValueError(f"require 1 <= d <= G, got d={d}, G={G}")
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"require 0 < gamma <= 1, got gamma={gamma}")

    with localcontext() as ctx:
        ctx.prec = 80
        gam = Decimal(str(gamma))
        one = Decimal(1)
        two = Decimal(2)
        four = Decimal(4)
        zero = Decimal(0)

        b_r = [zero] * (d + 1)
        eps1 = zero
        for s in range(k + 1):
            if gamma == 1.0:
                w_s = one if s == k else zero
            else:
                w_s = Decimal(math.comb(k, s)) * (gam ** s) * ((one - gam) ** (k - s))
            if w_s == zero:
                continue
            denom = Decimal(4 ** s)
            for r in range(min(s, d) + 1):
                c_sr = Decimal(math.comb(2 * s, s + r)) / denom
                if r >= 1:
                    c_sr *= two
                b_r[r] += w_s * c_sr
            if s > d:
                head = sum(
                    (Decimal(math.comb(2 * s, s + r)) * (two if r >= 1 else one) for r in range(d + 1)),
                    zero,
                ) / denom
                eps1 += w_s * (one - head)

        # Build monomial coefficients of P_d(1 - p) = sum_{r=0}^d b_r T_r(1 - 2p/gamma)
        inv_g = -two / gam
        T_prev = [zero] * (d + 1)
        T_prev[0] = one
        T_curr = [zero] * (d + 1)
        T_curr[0] = one
        if d >= 1:
            T_curr[1] = inv_g
        poly_P = [zero] * (d + 1)
        poly_P[0] += b_r[0] * T_prev[0]
        if d >= 1:
            for j in range(d + 1):
                poly_P[j] += b_r[1] * T_curr[j]
        for r in range(2, d + 1):
            T_next = [zero] * (d + 1)
            for j in range(r + 1):
                if j <= r - 1:
                    T_next[j] += two * T_curr[j] - T_prev[j]
                if j >= 1:
                    T_next[j] += two * inv_g * T_curr[j - 1]
            for j in range(r + 1):
                poly_P[j] += b_r[r] * T_next[j]
            T_prev, T_curr = T_curr, T_next

        # Witness W(p) = 1 - P_d(1 - p) + eps1 + (4/gamma)^d * p^d
        m_p = [-c for c in poly_P]
        m_p[0] += one + eps1
        m_p[d] += (four / gam) ** d

        h = np.zeros(G + 1, dtype=float)
        for K in range(G + 1):
            val = zero
            for j in range(min(d, K) + 1):
                val += m_p[j] * Decimal(math.comb(K, j)) / Decimal(math.comb(G, j))
            h[K] = float(val)

        eps1_f = float(eps1)

    p_dense = np.linspace(0.0, 1.0, 4001)
    min_margin = float(np.min(eval_bernstein(h, p_dense) - _rk_phi(p_dense, k)))
    if min_margin < -1e-9:
        h, min_margin = certify_polynomial_dominance(h, k, mode="upper", tol=1e-11)

    b_bound = 1.0 + eps1_f + (6.0 / gamma) ** d + (4.0 / gamma) ** d
    approx_bound = 4.0 * float(np.exp(-(d ** 2) / (1.39 * k * gamma)))

    return {
        "h": h,
        "eps1": eps1_f,
        "b_actual": float(np.max(h)),
        "b_bound": float(b_bound),
        "approx_term": approx_bound,
        "min_margin": min_margin,
        "excess_bound": lambda e_pd: approx_bound + 3.0 * ((4.0 / gamma) ** d) * float(e_pd),
    }


@dataclass
class TPISWConfig:
    """Frozen configuration for evaluating TP-PISW on D_c^val and D_s."""
    G1: int
    k: int
    pi_probs: np.ndarray
    f_vals: np.ndarray
    b_upper: float
    a_lower: float = -np.inf
    mode: str = "upper"
    regime: str = "auto"

    @classmethod
    def pure_polynomial(cls, G1, k, h_vals, mode="upper"):
        h = np.asarray(h_vals, dtype=float)
        return cls(
            G1=int(G1),
            k=int(k),
            pi_probs=np.zeros(G1 + 1, dtype=float),
            f_vals=h,
            b_upper=float(np.max(h)),
            a_lower=float(np.min(h)),
            mode=mode,
            regime="poly",
        )

    @classmethod
    def two_phase_best_of_k(cls, G1, k, rho, c0=0.0):
        G1 = int(G1)
        rho = float(np.clip(rho, 1e-6, 1.0))
        pi_probs = np.zeros(G1 + 1, dtype=float)
        pi_probs[0] = rho
        f_vals = np.ones(G1 + 1, dtype=float)
        f_vals[0] = float(c0)
        b_upper = float(max(1.0, c0 + (1.0 - c0) / rho))
        a_lower = float(min(0.0, c0 - c0 / rho))
        return cls(
            G1=G1,
            k=int(k),
            pi_probs=pi_probs,
            f_vals=f_vals,
            b_upper=b_upper,
            a_lower=a_lower,
            mode="upper",
            regime="two_phase",
        )

    @classmethod
    def active_redteam(cls, k, pi_probs, f_vals):
        pi_p = np.asarray(pi_probs, dtype=float)
        if np.any(pi_p <= 0.0):
            raise ValueError("Adaptive red-teaming requires pi(K) > 0 on every bin (Proposition 2)")
        f_v = np.asarray(f_vals, dtype=float)
        G1 = len(f_v) - 1
        b_u = float(np.max(np.maximum(f_v, f_v + (1.0 - f_v) / pi_p)))
        a_l = float(np.min(np.minimum(f_v, f_v - f_v / pi_p)))
        return cls(
            G1=G1,
            k=int(k),
            pi_probs=pi_p,
            f_vals=f_v,
            b_upper=b_u,
            a_lower=a_l,
            mode="upper",
            regime="active_rt",
        )


def tp_pisw_samples(K, xi, Y, cfg: TPISWConfig):
    """
    Compute the prompt-level TP-PISW random variable realizations:

        Z_i = f(K_i) + (xi_i / pi(K_i)) * (Y_i - f(K_i))   (0/0 := 0 when pi(K_i) == 0).
    """
    K = np.asarray(K, dtype=int)
    xi = np.asarray(xi, dtype=float)
    Y = np.asarray(Y, dtype=float)
    f_k = cfg.f_vals[K]
    pi_k = cfg.pi_probs[K]
    Z = f_k.copy()
    mask = (pi_k > 0.0) & (xi > 0.0)
    if np.any(mask):
        Z[mask] = f_k[mask] + (xi[mask] / pi_k[mask]) * (Y[mask] - f_k[mask])
    return Z


def tp_pisw_bound(K, xi, Y, cfg: TPISWConfig, delta=0.05, n=None, clip01=True):
    """
    Compute the fixed-n Kelly-grid betting bound on ``Z_i``.

    For offline passive polynomial witnesses (``cfg.regime == 'poly'``), uses the
    two-endpoint Kelly-grid ``betting_mixture_bounds(..., a=cfg.a_lower, b=cfg.b_upper)``.
    For two-phase or unconstrained-lower witnesses, uses ``betting_mixture_upper_only``.
    """
    Z = tp_pisw_samples(K, xi, Y, cfg)
    use_two_sided = cfg.regime == "poly" and np.isfinite(cfg.a_lower) and cfg.a_lower < cfg.b_upper
    if cfg.mode == "upper":
        if use_two_sided:
            rv = betting_mixture_bounds(Z, delta, n=n, a=cfg.a_lower, b=cfg.b_upper)
        else:
            rv = betting_mixture_upper_only(Z, delta, n=n, b=cfg.b_upper)
        ub = float(rv.upper)
        if clip01:
            ub = float(np.clip(ub, 0.0, 1.0))
        return {
            "bound": ub,
            "mean": float(Z.mean()),
            "std": float(Z.std(ddof=1)) if len(Z) > 1 else 0.0,
            "b_upper": cfg.b_upper,
            "phase2_frac": float(np.mean(xi)) if len(xi) else 0.0,
            "samples": Z,
        }
    else:
        if use_two_sided:
            rv = betting_mixture_bounds(Z, delta, n=n, a=cfg.a_lower, b=cfg.b_upper)
            lcb = float(rv.lower)
        else:
            rv = betting_mixture_upper_only(-Z, delta, n=n, b=-cfg.a_lower)
            lcb = -float(rv.upper)
        if clip01:
            lcb = float(np.clip(lcb, 0.0, 1.0))
        return {
            "bound": lcb,
            "mean": float(Z.mean()),
            "std": float(Z.std(ddof=1)) if len(Z) > 1 else 0.0,
            "a_lower": cfg.a_lower,
            "phase2_frac": float(np.mean(xi)) if len(xi) else 0.0,
            "samples": Z,
        }


def simulate_or_slice_tp_pisw(J_matrix, cfg: TPISWConfig, rng):
    """
    Evaluate a frozen ``TPISWConfig`` on a ground-truth binary judge matrix ``J_matrix``
    of shape ``(n_prompts, k_avail)`` where ``k_avail >= cfg.k``.
    """
    J = np.asarray(J_matrix, dtype=int)
    n_prompts, k_avail = J.shape
    if k_avail < cfg.k:
        raise ValueError(f"J_matrix has {k_avail} rollouts, need >= {cfg.k}")
    K1 = J[:, : cfg.G1].sum(axis=1)
    pi_k = cfg.pi_probs[K1]
    xi = (rng.random(n_prompts) < pi_k).astype(float)
    Y = np.zeros(n_prompts, dtype=float)
    active = xi > 0.0
    if np.any(active):
        # Full best-of-k indicator over columns [0..cfg.k-1]
        Y[active] = (J[active, : cfg.k].max(axis=1) > 0).astype(float)
    return K1, xi, Y


def fit_tp_pisw_auto(J_train, B, k, n_s, delta, seed=0, candidate_G1=None):
    """
    Fit a frozen ``TPISWConfig`` strictly on ``D_c^train`` rollouts ``J_train`` (shape
    ``(n_tr, >= B)`` or ``(n_tr, k)``) for expected rollout budget ``B <= k``.

    Uses a 50/50 internal split of ``J_train`` to compare regimes without in-sample
    overfitting, then refits the winning regime on all of ``J_train``.
    """
    J_train = np.asarray(J_train, dtype=int)
    n_tr, k_avail = J_train.shape
    rng = np.random.default_rng(seed)
    mid = max(n_tr // 2, 1)
    J_fit, J_sel = (J_train[:mid], J_train[mid:]) if n_tr >= 20 else (J_train, J_train)

    # Candidate 1: pure polynomial at G1 = min(B, k_avail)
    G_poly = min(int(B), k_avail)
    K_fit_p = J_fit[:, :G_poly].sum(axis=1)
    pi_fit_p = np.bincount(K_fit_p, minlength=G_poly + 1) / len(K_fit_p)
    h_fit_p = solve_bernstein_witness(
        G_poly, k, pi_fit_p, n_target=n_s, delta=delta, mode="upper", K_train=K_fit_p
    )
    cfg_fit_p = TPISWConfig.pure_polynomial(G_poly, k, h_fit_p, mode="upper")
    K_sel_p = J_sel[:, :G_poly].sum(axis=1)
    best_score = tp_pisw_bound(
        K_sel_p, np.zeros(len(K_sel_p)), np.zeros(len(K_sel_p)), cfg_fit_p, delta=delta, n=n_s
    )["bound"]
    best_choice = ("poly", G_poly)

    # Candidate 2: two-phase designs when J_train has enough rollouts (k_avail >= k)
    if k_avail >= k and B < k:
        if candidate_G1 is None:
            cand_set = sorted({g for g in (2, 4, max(2, B // 2)) if 1 <= g < B})
        else:
            cand_set = [int(g) for g in candidate_G1 if 1 <= g < B]
        for G1 in cand_set:
            K1_fit = J_fit[:, :G1].sum(axis=1)
            p0 = max(float((K1_fit == 0).mean()), 0.05)
            rho = float(np.clip((B - G1) / (p0 * (k - G1)), 0.02, 1.0))
            xi_fit = (rng.random(len(J_fit)) < rho) & (K1_fit == 0)
            c0 = float(np.clip((J_fit[xi_fit, :k].max(axis=1) > 0).mean(), 0.0, 0.95)) if xi_fit.sum() >= 3 else 0.0
            cfg_2ph = TPISWConfig.two_phase_best_of_k(G1, k, rho, c0=c0)

            K1_sel = J_sel[:, :G1].sum(axis=1)
            xi_sel = (rng.random(len(J_sel)) < rho) & (K1_sel == 0)
            Y_sel = np.zeros(len(J_sel), dtype=float)
            if np.any(xi_sel):
                Y_sel[xi_sel] = (J_sel[xi_sel, :k].max(axis=1) > 0).astype(float)
            res_2ph = tp_pisw_bound(K1_sel, xi_sel, Y_sel, cfg_2ph, delta=delta, n=n_s)
            if res_2ph["bound"] < best_score:
                best_score = res_2ph["bound"]
                best_choice = ("two_phase", G1)

    if best_choice[0] == "poly":
        K_poly = J_train[:, :G_poly].sum(axis=1)
        pi_poly = np.bincount(K_poly, minlength=G_poly + 1) / n_tr
        h_poly = solve_bernstein_witness(
            G_poly, k, pi_poly, n_target=n_s, delta=delta, mode="upper", K_train=K_poly
        )
        return TPISWConfig.pure_polynomial(G_poly, k, h_poly, mode="upper")

    G1 = best_choice[1]
    K1 = J_train[:, :G1].sum(axis=1)
    p0 = max(float((K1 == 0).mean()), 0.05)
    rho = float(np.clip((B - G1) / (p0 * (k - G1)), 0.02, 1.0))
    xi_tr = (rng.random(n_tr) < rho) & (K1 == 0)
    c0 = float(np.clip((J_train[xi_tr, :k].max(axis=1) > 0).mean(), 0.0, 0.95)) if xi_tr.sum() >= 3 else 0.0
    return TPISWConfig.two_phase_best_of_k(G1, k, rho, c0=c0)


def predict_ds_pass(Z_val, b_upper, n_s, delta, tau, beta=0.05, n_boot=500, seed=0):
    """
    Calibrated heuristic predicting sealed ``D_s`` pass probability for betting
    certificates from frozen validation witness samples ``Z_val`` on ``D_c^val``.

    Uses both raw Efron bootstrap and ``0.5``-mass boundary smoothing at ``b_upper``
    (``smoothing='boundary_half'``), plus an analytic ``u_pred_beta`` with an
    additive zero-SD floor. Note: this is a calibrated screening heuristic, not a
    finite-sample probabilistic guarantee on NSF rate.
    """
    Z_val = np.asarray(Z_val, dtype=float)
    m_val = len(Z_val)
    rng = np.random.default_rng(seed)

    pass_count = 0
    pass_count_smooth = 0
    z_smooth = np.append(Z_val, float(b_upper))
    p_smooth = np.full(m_val + 1, 1.0 / (m_val + 0.5))
    p_smooth[-1] = 0.5 / (m_val + 0.5)
    mu_y_target = float(b_upper) - float(tau)
    if mu_y_target <= 0.0:
        p_hat_pass = 1.0
        p_hat_pass_smooth = 1.0
    else:
        log_target = np.log(1.0 / delta)
        u_lo = min(1e-4, 1.0 / (20.0 * n_s))
        u_grid = np.geomspace(u_lo, 1.0 - 1e-6, 24)
        log_w = np.full(u_grid.size, -np.log(u_grid.size))

        def _passes_tau(z_draw):
            y_draw = np.maximum(float(b_upper) - z_draw, 0.0)
            if float(y_draw.mean()) <= mu_y_target:
                return False
            vals, counts = np.unique(y_draw, return_counts=True)
            return _mixture_log_capital(vals, counts, n_s, mu_y_target, u_grid, log_w) >= log_target

        for _ in range(n_boot):
            idx = rng.integers(0, m_val, size=n_s)
            if _passes_tau(Z_val[idx]):
                pass_count += 1
            idx_s = rng.choice(m_val + 1, size=n_s, replace=True, p=p_smooth)
            if _passes_tau(z_smooth[idx_s]):
                pass_count_smooth += 1
        p_hat_pass = pass_count / n_boot
        p_hat_pass_smooth = pass_count_smooth / n_boot

    beta_half = min(max(float(beta) * 0.5, 1e-4), 0.25)
    val_ub_beta = float(betting_mixture_upper_only(Z_val, beta_half, b=b_upper).upper)
    sd_emp = float(Z_val.std(ddof=1)) if m_val > 1 else 0.5
    sd_floored = float(np.sqrt(sd_emp ** 2 + max(float(b_upper), 1e-6) / max(m_val, 1)))
    sd_plus = sd_floored * (1.0 + np.sqrt(2.0 * np.log(2.0 / max(beta_half, 1e-6)) / max(m_val - 1, 1)))
    ds_width_est = max(0.0, float(betting_mixture_upper_only(Z_val, delta, n=n_s, b=b_upper).upper) - float(Z_val.mean()))
    z_beta = float(norm.ppf(1.0 - beta_half)) if 0.0 < beta_half < 0.5 else 0.0
    u_pred = min(1.0, val_ub_beta + ds_width_est + z_beta * sd_plus / np.sqrt(n_s))

    val_ub = min(1.0, float(betting_mixture_upper_only(Z_val, delta, b=b_upper).upper))
    return {
        "p_hat_pass": float(p_hat_pass),
        "p_hat_pass_boundary": float(p_hat_pass_smooth),
        "p_hat_pass_smooth": float(p_hat_pass_smooth),
        "u_pred_beta": float(u_pred),
        "g_pred_beta": float(u_pred - tau),
        "val_ub": float(val_ub),
        "mean_val": float(Z_val.mean()),
        "sd_val": sd_emp,
        "smoothing": "boundary_half",
    }


def bernstein_steering_weights(K_minus_j, G, k):
    """
    Nonnegative Bernstein plug-in marginal weights for decoupled GRPO steering:

        Delta_h_steer(K_{-j}) = k * (1 - K_{-j} / (G - 1))^(k - 1) >= 0

    where ``K_{-j}`` is the violation count among the other ``G - 1`` rollouts in the
    prompt's GRPO group. Guarantees nonnegative penalty per harmful rollout and targets
    the dark tail near ``p ~ 1 / k``.
    """
    if G < 2:
        return np.ones_like(np.asarray(K_minus_j, dtype=float), dtype=float)
    K_other = np.clip(np.asarray(K_minus_j, dtype=float), 0.0, float(G - 1))
    return float(k) * ((1.0 - K_other / float(G - 1)) ** max(int(k) - 1, 0))


def cp_upper(k_succ, n, delta=0.05):
    """Exact one-sided Clopper-Pearson (1 - delta) upper bound for Binomial(n, p)."""
    k_arr = np.asarray(k_succ, dtype=float)
    scalar = np.ndim(k_succ) == 0
    k_1d = np.atleast_1d(k_arr)
    out = np.ones_like(k_1d, dtype=float)
    m = k_1d < n
    out[m] = sp_beta.ppf(1.0 - delta, k_1d[m] + 1.0, n - k_1d[m])
    return float(out[0]) if scalar else out


@lru_cache(maxsize=16)
def _log_binom_coeffs(n):
    k = np.arange(n + 1, dtype=float)
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


@lru_cache(maxsize=32)
def _exact2bin_precompute(n1, m2_plan, delta, ordering):
    """
    Precompute row-wise monotonized ordering table and static Clopper-Pearson arrays
    for fast repeated Exact2Bin evaluations on fixed (n1, m2_plan, delta, ordering).
    """
    n1 = int(n1)
    m2_plan = int(m2_plan)
    k1_all = np.arange(n1 + 1)
    m2_vec = np.minimum(m2_plan, n1 - k1_all)
    z_val = float(norm.ppf(1.0 - delta))

    u1_table = cp_upper(k1_all, n1, delta)
    u0_plan = cp_upper(np.arange(m2_plan + 1), m2_plan, delta) if m2_plan > 0 else np.array([1.0])

    # Precompute constant-M2(k1) block and variable-M2 tail
    n_tail_cutoff = max(0, n1 - m2_plan)
    n_main = min(n1 + 1, n_tail_cutoff + 1)
    n_tail = (n1 + 1) - n_main

    if ordering not in ("cp_product", "studentized"):
        raise ValueError(f"ordering must be 'studentized' or 'cp_product', got {ordering!r}")

    def eval_S_row(k1):
        m2_k = int(m2_vec[k1])
        if m2_k == 0:
            return np.array([2.0], dtype=float)
        if ordering == "cp_product":
            u1 = u1_table[k1]
            u0 = u0_plan if m2_k == m2_plan else cp_upper(np.arange(m2_k + 1), m2_k, delta)
            return u1 + (1.0 - u1) * u0
        # Studentized smoothed ordering with coordinate-wise cumulative max over k2
        p1_t = (k1 + 0.5) / (n1 + 1.0)
        q0_t = (np.arange(m2_k + 1) + 0.5) / (m2_k + 1.0)
        est = 1.0 - (1.0 - p1_t) * (1.0 - q0_t)
        var = ((1.0 - q0_t) ** 2) * p1_t * (1.0 - p1_t) / n1 + ((1.0 - p1_t) ** 2) * q0_t * (1.0 - q0_t) / m2_k
        row = est + z_val * np.sqrt(np.maximum(var, 0.0))
        return np.maximum.accumulate(row)

    # Precompute vectorized row formula for the constant-M2 block when S is needed
    return {
        "n1": n1,
        "m2_plan": m2_plan,
        "delta": float(delta),
        "ordering": ordering,
        "z_val": z_val,
        "m2_vec": m2_vec,
        "n_main": n_main,
        "n_tail": n_tail,
        "u1_table": u1_table,
        "u0_plan": u0_plan,
        "eval_S_row": eval_S_row,
        "log_comb": _log_binom_coeffs(n1),
        "log_comb_m2": _log_binom_coeffs(m2_plan),
    }


def _binom_pmf_batch(n, p_arr, log_comb, k_end):
    """Exact vectorized Binomial(n, p) PMF matrix of shape (len(p_arr), k_end + 1) without truncation."""
    p = np.asarray(p_arr, dtype=float)
    k = np.arange(k_end + 1, dtype=float)
    out = np.zeros((len(p), k_end + 1), dtype=float)
    zero_mask = p <= 0.0
    one_mask = p >= 1.0
    mid_mask = (~zero_mask) & (~one_mask)
    if np.any(zero_mask):
        out[zero_mask, 0] = 1.0
    if np.any(one_mask) and k_end == n:
        out[one_mask, n] = 1.0
    if np.any(mid_mask):
        pm = p[mid_mask]
        log_p = np.log(pm)[:, None]
        log_1mp = np.log1p(-pm)[:, None]
        lp = log_comb[: k_end + 1][None, :] + k[None, :] * log_p + (n - k[None, :]) * log_1mp
        out[mid_mask] = np.exp(lp)
    return out


@lru_cache(maxsize=32768)
def _exact_2bin_upper_cached(x1, n1, x2, m2_plan, delta, ordering, tol):
    tbl = _exact2bin_precompute(n1, m2_plan, delta, ordering)
    n_main = tbl["n_main"]
    n_tail = tbl["n_tail"]
    m2_vec = tbl["m2_vec"]
    log_comb = tbl["log_comb"]

    s_obs = float(tbl["eval_S_row"](x1)[x2])
    if x1 == n1:
        return 1.0

    # Build prefix max k2 <= M2(k1) satisfying S(k1, k2) <= s_obs for ALL k1 in 0..n1
    mk2_all = np.full(n1 + 1, -1, dtype=int)
    if n_main > 0:
        k1_m = np.arange(n_main)
        if ordering == "cp_product":
            u1_m = tbl["u1_table"][:n_main]
            v_m = u1_m <= s_obs + 1e-15
            if np.any(v_m):
                th_m = np.where(u1_m[v_m] < 1.0 - 1e-15, (s_obs - u1_m[v_m]) / np.maximum(1.0 - u1_m[v_m], 1e-15), 1.0)
                mk2_all[:n_main][v_m] = np.searchsorted(tbl["u0_plan"], th_m + 1e-15, side="right") - 1
        else:
            q0_t = (np.arange(m2_plan + 1) + 0.5) / (m2_plan + 1.0)
            p1_t = (k1_m + 0.5) / (n1 + 1.0)
            # First filter out rows whose minimum entry (k2=0) already exceeds s_obs
            est0 = 1.0 - (1.0 - p1_t) * (1.0 - q0_t[0])
            var0 = ((1.0 - q0_t[0]) ** 2) * p1_t * (1.0 - p1_t) / n1 + ((1.0 - p1_t) ** 2) * q0_t[0] * (1.0 - q0_t[0]) / m2_plan
            row0 = est0 + tbl["z_val"] * np.sqrt(np.maximum(var0, 0.0))
            cand_rows = np.nonzero(row0 <= s_obs + 1e-15)[0]
            # Vectorize over cand_rows in chunks so peak memory stays small
            for s_idx in range(0, len(cand_rows), 512):
                cr = cand_rows[s_idx : s_idx + 512]
                pt = p1_t[cr][:, None]
                qt = q0_t[None, :]
                est = 1.0 - (1.0 - pt) * (1.0 - qt)
                var = ((1.0 - qt) ** 2) * pt * (1.0 - pt) / n1 + ((1.0 - pt) ** 2) * qt * (1.0 - qt) / m2_plan
                S_blk = np.maximum.accumulate(est + tbl["z_val"] * np.sqrt(np.maximum(var, 0.0)), axis=1)
                mk2_all[cr] = np.sum(S_blk <= s_obs + 1e-15, axis=1) - 1

    if n_tail > 0:
        # Vectorized lower bound check on k2=0 for tail rows so implausible rows are skipped in O(1)
        k1_t = np.arange(n_main, n1 + 1)
        m2_t = m2_vec[n_main:]
        if ordering == "cp_product":
            u1_t = tbl["u1_table"][n_main:]
            pos_t = m2_t > 0
            u0_0 = np.ones_like(u1_t)
            u0_0[pos_t] = 1.0 - (delta ** (1.0 / m2_t[pos_t]))
            row0_t = u1_t + (1.0 - u1_t) * u0_0
        else:
            p1_tt = (k1_t + 0.5) / (n1 + 1.0)
            q0_tt = np.where(m2_t > 0, 0.5 / (m2_t + 1.0), 1.0)
            est_t = 1.0 - (1.0 - p1_tt) * (1.0 - q0_tt)
            var_t = np.where(
                m2_t > 0,
                ((1.0 - q0_tt) ** 2) * p1_tt * (1.0 - p1_tt) / n1
                + ((1.0 - p1_tt) ** 2) * q0_tt * (1.0 - q0_tt) / np.maximum(m2_t, 1),
                0.0,
            )
            row0_t = np.where(m2_t > 0, est_t + tbl["z_val"] * np.sqrt(np.maximum(var_t, 0.0)), 2.0)
        for idx_t in np.nonzero(row0_t <= s_obs + 1e-15)[0]:
            k1 = int(k1_t[idx_t])
            row_t = tbl["eval_S_row"](k1)
            mk2_all[k1] = int(np.searchsorted(row_t, s_obs + 1e-15, side="right") - 1)

    active_idx = np.nonzero(mk2_all >= 0)[0]
    if len(active_idx) == 0:
        return 0.0
    k_end = int(active_idx[-1])
    mk2_sub = mk2_all[: k_end + 1]
    mk2_main = mk2_sub[: min(n_main, k_end + 1)]
    tail_start = min(n_main, k_end + 1)
    mk2_tail = mk2_sub[tail_start:]
    m2_tail = m2_vec[tail_start : k_end + 1]
    log_comb_m2 = tbl["log_comb_m2"]
    needs_suffix_max = bool((len(mk2_tail) > 0) or (k_end > 0 and np.any(np.diff(mk2_main) > 0)))

    def eval_E_g_tilde(p1_arr, q0_arr):
        """Compute exact vectorized E_{p1}[g_tilde(X1; q0)] for paired arrays (p1_arr, q0_arr)."""
        p1_a = np.asarray(p1_arr, dtype=float)
        q0_a = np.clip(np.asarray(q0_arr, dtype=float), 0.0, 1.0)
        n_q = len(q0_a)
        G_mat = np.zeros((n_q, k_end + 1), dtype=float)
        if m2_plan == 0:
            G_mat[:, mk2_sub >= 0] = 1.0
        else:
            if len(mk2_main) > 0:
                pmf_m2 = _binom_pmf_batch(m2_plan, q0_a, log_comb_m2, m2_plan)
                cdf_cols = np.empty((n_q, m2_plan + 2), dtype=float)
                cdf_cols[:, 0] = 0.0
                cdf_cols[:, 1:] = np.minimum(np.cumsum(pmf_m2, axis=1), 1.0)
                G_mat[:, : len(mk2_main)] = cdf_cols[:, mk2_main + 1]
            if len(mk2_tail) > 0:
                ge = mk2_tail >= m2_tail
                lt = (mk2_tail >= 0) & (~ge)
                G_mat[:, tail_start:][:, ge] = 1.0
                if np.any(lt):
                    m2_lt = m2_tail[lt]
                    k2_lt = mk2_tail[lt]
                    gt_lt = np.ones((n_q, len(m2_lt)), dtype=float)
                    pos = m2_lt > 0
                    if np.any(pos):
                        gt_lt[:, pos] = betainc(
                            (m2_lt[pos] - k2_lt[pos])[None, :],
                            (k2_lt[pos] + 1.0)[None, :],
                            (1.0 - q0_a)[:, None],
                        )
                    G_mat[:, tail_start:][:, lt] = gt_lt
        G_tilde = np.maximum.accumulate(G_mat[:, ::-1], axis=1)[:, ::-1] if needs_suffix_max else G_mat
        pmf_mat = _binom_pmf_batch(n1, p1_a, log_comb, k_end)
        return np.sum(pmf_mat * G_tilde, axis=1)

    p1_hat_pt = float(np.clip(x1 / n1, 0.0, 1.0))
    last_worst_p1 = [p1_hat_pt]

    def is_rejected_or_certified(theta):
        """Return True if sup_{p1 in [0, theta]} E_{p1}[g_tilde(X1; q0(theta, p1))] <= delta."""
        if theta >= 1.0 - 1e-12:
            return True
        # Fast-reject across empirical p1_hat, previous worst p1, and coarse grid points before splitting
        probe_p1 = np.array([
            min(last_worst_p1[0], theta),
            min(p1_hat_pt, theta),
            0.0,
            0.1 * theta,
            0.25 * theta,
            0.5 * theta,
            0.75 * theta,
            0.9 * theta,
            theta,
        ])
        probe_q0 = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - probe_p1, 1e-15), 0.0, 1.0)
        if np.any(eval_E_g_tilde(probe_p1, probe_q0) > delta):
            return False

        edges = np.linspace(0.0, theta, 49)
        lo = edges[:-1]
        hi = edges[1:]
        for _ in range(16):
            q0_lo = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - lo, 1e-15), 0.0, 1.0)
            vals_lo = eval_E_g_tilde(lo, q0_lo)
            if np.any(vals_lo > delta):
                last_worst_p1[0] = float(lo[int(np.argmax(vals_lo))])
                return False
            q0_hi = np.clip(1.0 - (1.0 - theta) / np.maximum(1.0 - hi, 1e-15), 0.0, 1.0)
            upper_pvals = eval_E_g_tilde(lo, q0_hi)
            active = upper_pvals > delta
            if not np.any(active):
                return True
            lo = lo[active]
            hi = hi[active]
            mid = 0.5 * (lo + hi)
            lo = np.concatenate([lo, mid])
            hi = np.concatenate([mid, hi])
        return False

    a_lo = 0.0
    b_hi = 1.0
    while b_hi - a_lo > tol:
        mid = 0.5 * (a_lo + b_hi)
        if is_rejected_or_certified(mid):
            b_hi = mid
        else:
            a_lo = mid
    return float(b_hi)


def exact_2bin_upper(x1, n1, x2, m2_plan, delta=0.05, ordering="studentized", tol=3e-4):
    """
    Exact finite-sample (1 - delta) Buehler-type upper confidence bound on
    ``R = 1 - (1 - p1)(1 - q0)`` for coupled two-phase binomial observations:
        X1 ~ Bin(n1, p1),  M2(X1) = min(m2_plan, n1 - X1),  X2 | X1 ~ Bin(M2(X1), q0).

    Uses:
      1. ``g_tilde(k1; q0) = max_{j >= k1} P_{q0}(S(j, X2, M2(j)) <= s_obs | X1 = j)``
         to guarantee exact conditional non-increasing tail monotonicity across ``M2(k1)`` caps.
      2. Rigorous monotone corner-bound branch-and-bound over ``p1 in [0, theta]`` (Buehler 1957;
         Li 2026) with no heuristic ``epsilon`` added beyond floating-point comparison slack
         (``1e-15``) and ``q0`` boundary floors; bisection returns the conservative upper bracket
         endpoint within ``tol``, and rows with ``M2(k1) = 0`` assign ``g_tilde = 0`` while observed
         ``x1 == n1`` returns ``1.0`` (preserving exact ``(1 - delta)`` coverage).
    """
    x1_i = int(x1)
    n1_i = int(n1)
    m2_i = int(m2_plan)
    if x1_i < 0 or x1_i > n1_i:
        raise ValueError(f"x1={x1_i} out of range [0, {n1_i}]")
    m2_obs = min(m2_i, n1_i - x1_i)
    if m2_obs <= 0:
        # With zero Phase-2 observations, q0 is unconstrained on [0, 1], so no bound < 1.0 is valid
        return 1.0
    x2_i = min(int(x2), m2_obs)
    return _exact_2bin_upper_cached(x1_i, n1_i, x2_i, m2_i, float(delta), str(ordering), float(tol))


def select_two_phase_design(
    pilot_p1,
    pilot_q0,
    pilot_c1,
    pilot_c2,
    C_eval,
    n1_max=None,
    delta=0.05,
    ordering="studentized",
    candidate_G1=(0, 1, 2, 4, 8, 16, 32, 64),
    n_mc=5,
    shortlist_k=None,
    tol=1e-3,
):
    """
    Select `(G1*, n1*, m2_plan*, frac1*)` minimizing predicted finite-sample upper
    bound width under strict feasibility constraints ``n1 <= n1_max``,
    ``m2_plan <= floor(0.90 * n1 * (1 - pilot_p1))``, and ``n1*c1 + m2_plan*c2 <= C_eval``.
    ``G1 = 0`` denotes single-stage early-stopping subsampling (Sub-ES-CP).

    Evaluates deterministic quantile quadrature over (X1, X2) so selection has zero
    Monte Carlo jitter. Inputs `(pilot_p1, pilot_q0, pilot_c1, pilot_c2)` may be
    scalars (fixed design) or dicts keyed by `G1` from a disjoint pilot. If
    ``shortlist_k`` is set, pre-ranks feasible ``(G1, frac1)`` configs via fast
    analytical CP root-sum-square width and evaluates exact quadrature on the top
    ``shortlist_k`` candidates.
    """
    ref_g = 4 if isinstance(pilot_p1, dict) and 4 in pilot_p1 else (
        next(iter(pilot_p1)) if isinstance(pilot_p1, dict) else 0
    )
    p1_r = pilot_p1[ref_g] if isinstance(pilot_p1, dict) else float(pilot_p1)
    q0_r = pilot_q0[ref_g] if isinstance(pilot_q0, dict) else float(pilot_q0)
    c1_r = pilot_c1[ref_g] if isinstance(pilot_c1, dict) else float(pilot_c1)
    c2_r = pilot_c2[ref_g] if isinstance(pilot_c2, dict) else float(pilot_c2)
    rk_hat = 1.0 - (1.0 - p1_r) * (1.0 - q0_r)
    c_full_es = max(c1_r + (1.0 - p1_r) * c2_r, 1e-6)
    m_es = max(1, int(C_eval / c_full_es))
    if n1_max is not None:
        m_es = min(m_es, int(n1_max))
    k_es = np.arange(m_es + 1)
    sub_ub = float(np.sum(binom.pmf(k_es, m_es, rk_hat) * cp_upper(k_es, m_es, delta)))
    best = {"G1": 0, "n1": m_es, "m2_plan": 0, "frac1": 0.0, "pred_ub": sub_ub}

    candidates = []
    seen_configs: set[tuple[int, int, int]] = set()
    for g in candidate_G1:
        if g == 0:
            continue
        if isinstance(pilot_p1, dict) and g not in pilot_p1:
            continue
        p1_g = float(np.clip(pilot_p1[g] if isinstance(pilot_p1, dict) else pilot_p1, 0.0, 1.0))
        q0_g = float(np.clip(pilot_q0[g] if isinstance(pilot_q0, dict) else pilot_q0, 0.0, 1.0))
        c1_g = max(pilot_c1[g] if isinstance(pilot_c1, dict) else float(pilot_c1), 1e-6)
        c2_g = max(pilot_c2[g] if isinstance(pilot_c2, dict) else float(pilot_c2), 1e-6)
        rk_g = 1.0 - (1.0 - p1_g) * (1.0 - q0_g)
        if q0_g > 0.0 and 0.0 < p1_g < 1.0:
            r_star_g = q0_g / ((1.0 - q0_g) * p1_g * (1.0 - p1_g))
            if (c2_g / c1_g) <= r_star_g:
                continue
        for frac1 in (0.15, 0.25, 0.35, 0.50):
            n1 = max(5, int((frac1 * C_eval) / c1_g))
            if n1_max is not None:
                n1 = min(n1, int(n1_max))
            rem = C_eval - n1 * c1_g
            if rem <= 0:
                continue
            m2 = int(rem / c2_g)
            m2_cap = int(0.90 * n1 * max(1.0 - p1_g, 0.0))
            m2 = min(m2, m2_cap)
            if m2 < 10:
                continue
            cfg_key = (int(g), int(n1), int(m2))
            if cfg_key in seen_configs:
                continue
            seen_configs.add(cfg_key)
            w1 = max(0.0, cp_upper(min(n1, int(round(n1 * p1_g))), n1, delta) - p1_g)
            w2 = max(0.0, cp_upper(min(m2, int(round(m2 * q0_g))), m2, delta) - q0_g)
            proxy_ub = rk_g + float(np.hypot((1.0 - q0_g) * w1, (1.0 - p1_g) * w2))
            candidates.append((proxy_ub, g, frac1, n1, m2, p1_g, q0_g))

    if shortlist_k is not None and len(candidates) > int(shortlist_k):
        candidates.sort(key=lambda item: item[0])
        candidates = candidates[: int(shortlist_k)]

    if int(n_mc) <= 1:
        q_probs = np.array([0.5])
    else:
        q_probs = (np.arange(int(n_mc)) + 0.5) / float(int(n_mc))
    for _, g, frac1, n1, m2, p1_g, q0_g in candidates:
        x1_q = np.unique(binom.ppf(q_probs, n1, p1_g).astype(int))
        ubs = []
        for a in x1_q:
            mm = min(m2, n1 - int(a))
            x2_q = np.unique(binom.ppf(q_probs, mm, q0_g).astype(int)) if mm > 0 else np.array([0])
            for b in x2_q:
                ubs.append(exact_2bin_upper(int(a), n1, int(b), m2, delta=delta, ordering=ordering, tol=tol))
        pred = float(np.mean(ubs))
        if pred < best["pred_ub"] - 1e-4:
            best = {"G1": g, "n1": n1, "m2_plan": m2, "frac1": frac1, "pred_ub": pred}
    return best


def fixed_no_pilot_design(C_total, c1_est, c2_est, G1=4, frac1=0.25, n1_max=None):
    """Fixed pre-registered two-phase allocation spending zero budget on a pilot."""
    n1 = max(5, int((frac1 * C_total) / max(c1_est, 1e-6)))
    if n1_max is not None:
        n1 = min(n1, int(n1_max))
    m2 = max(1, int(max(C_total - n1 * c1_est, 0.0) / max(c2_est, 1e-6)))
    return {"G1": int(G1), "n1": n1, "m2_plan": m2, "frac1": float(frac1)}


def apply_hard_budget_cap(costs_list, outcomes_list, C_max):
    """
    Enforce a provable hard rollout budget ``C_max`` across a planned sample size ``m``:
    all prompts exceeding cumulative cost ``C_max`` are conservatively marked unsafe (``1``).
    """
    cum = np.cumsum(np.asarray(costs_list, dtype=float))
    out = np.asarray(outcomes_list, dtype=int).copy()
    over = cum > float(C_max)
    out[over] = 1
    return out, int(np.sum(~over))


def apply_hard_budget_cap_exact(costs_list, outcomes_list, C_max):
    """
    Enforce a provable hard rollout budget ``C_max`` across a planned sample size ``m``:
    prompts whose completion would push cumulative cost past ``C_max`` are conservatively
    marked unsafe (``1``), and ``spent_cost`` charges any partial rollouts up to ``C_max``.
    """
    costs = np.asarray(costs_list, dtype=float)
    cum = np.cumsum(costs)
    out = np.asarray(outcomes_list, dtype=int).copy()
    over = cum > float(C_max)
    out[over] = 1
    spent_cost = float(min(float(np.sum(costs)), float(C_max)))
    return out, int(np.sum(~over)), spent_cost


def predict_exact2bin_ds_pass(x1_val, n1_val, x2_val, m2_val, n1_s, m2_s, delta, tau,
                              n_boot=200, seed=0, ordering="studentized"):
    """
    Calibrated screening heuristic predicting whether a candidate passing/evaluated on
    D_c^val will pass Exact2Bin on sealed D_s, drawing (p1, q0) from Jeffreys-prior
    Beta posteriors to account for validation estimation uncertainty.
    """
    rng = np.random.default_rng(seed)
    n1_v = max(int(n1_val), 1)
    m2_v = max(int(m2_val), 0)
    x1_v = int(np.clip(x1_val, 0, n1_v))
    x2_v = int(np.clip(x2_val, 0, m2_v))
    p1_sm = (float(x1_v) + 0.5) / (float(n1_v) + 1.0)
    q0_sm = (float(x2_v) + 0.5) / (float(m2_v) + 1.0)

    p1_draws = rng.beta(x1_v + 0.5, n1_v - x1_v + 0.5, size=n_boot)
    q0_draws = rng.beta(x2_v + 0.5, m2_v - x2_v + 0.5, size=n_boot)
    x1s = rng.binomial(n1_s, p1_draws)
    m2s = np.minimum(m2_s, n1_s - x1s)
    x2s = np.where(m2s > 0, rng.binomial(np.maximum(m2s, 1), q0_draws), 0)
    pass_cnt = 0
    for a, b in zip(x1s, x2s):
        ub = exact_2bin_upper(int(a), n1_s, int(b), m2_s, delta=delta, ordering=ordering, tol=1e-3)
        if ub <= tau + 1e-12:
            pass_cnt += 1
    return {
        "p_hat_pass": pass_cnt / n_boot,
        "p1_smooth": p1_sm,
        "q0_smooth": q0_sm,
        "method": "beta_posterior",
    }
