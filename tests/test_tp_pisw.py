"""Unit tests for upper-endpoint-only betting and TP-PISW (seldonian.llm.tp_pisw)."""
import numpy as np
import pytest

from seldonian.bounds import betting_mixture_bounds, betting_mixture_upper_only
from seldonian.llm.tp_pisw import (
    TPISWConfig,
    apply_hard_budget_cap,
    apply_hard_budget_cap_exact,
    bernstein_steering_weights,
    certify_polynomial_dominance,
    constructive_theorem1_witness,
    eval_bernstein,
    exact_2bin_upper,
    fit_tp_pisw_auto,
    predict_ds_pass,
    predict_exact2bin_ds_pass,
    select_two_phase_design,
    solve_bernstein_witness,
    tp_pisw_bound,
    tp_pisw_samples,
)


class TestUpperOnlyBetting:
    def test_immune_to_arbitrarily_negative_lower_excursions(self):
        rng = np.random.default_rng(0)
        # Samples bounded above by b=2.0 when theoretical lower endpoint a=-50000 is far below
        z = rng.uniform(0.0, 1.0, size=500)
        rv_upper = betting_mixture_upper_only(z, delta=0.05, b=2.0)
        rv_two = betting_mixture_bounds(z, delta=0.05, a=-50000.0, b=2.0)
        assert rv_upper.lower == -np.inf
        assert rv_upper.upper <= 2.0
        assert rv_upper.upper < 0.65
        assert rv_upper.upper < rv_two.upper
        # Even with actual negative outliers, upper-only remains valid and well below b
        z_neg = z.copy()
        z_neg[:3] = -50.0
        rv_neg = betting_mixture_upper_only(z_neg, delta=0.05, b=2.0)
        assert rv_neg.upper < 1.0

    def test_bounds_dispatch_when_a_is_none(self):
        z = np.array([-10.0, 0.1, 0.2, 0.0, 0.3] * 40)
        rv1 = betting_mixture_bounds(z, delta=0.05, a=None, b=1.0)
        rv2 = betting_mixture_upper_only(z, delta=0.05, b=1.0)
        assert rv1.upper == pytest.approx(rv2.upper, rel=1e-9)

    def test_raises_above_b(self):
        with pytest.raises(ValueError, match="exceed upper endpoint"):
            betting_mixture_upper_only(np.array([0.5, 1.2]), delta=0.05, b=1.0)

    def test_valid_coverage_on_negative_skewed_rv(self):
        # True mean = 0.0: 98% at +0.2, 2% at -9.8 -> b = 0.2, true mean = 0.0
        rng = np.random.default_rng(7)
        misses = 0
        trials = 300
        for _ in range(trials):
            is_neg = rng.random(400) < 0.02
            z = np.where(is_neg, -9.8, 0.2)
            rv = betting_mixture_upper_only(z, delta=0.05, b=0.2)
            if rv.upper < 0.0:
                misses += 1
        assert misses / trials <= 0.05


class TestBernsteinWitnessAndTheorems:
    @pytest.mark.parametrize("G,k", [(2, 16), (4, 64), (8, 64), (16, 64), (16, 128)])
    def test_exact_global_dominance_upper_and_lower(self, G, k):
        rng = np.random.default_rng(G * 100 + k)
        ps = rng.beta(0.2, 10.0, size=500)
        K = rng.binomial(G, ps)
        pi_hat = np.bincount(K, minlength=G + 1) / len(K)

        h_up = solve_bernstein_witness(G, k, pi_hat, n_target=500, delta=0.05, mode="upper", K_train=K)
        h_lo = solve_bernstein_witness(G, k, pi_hat, n_target=500, delta=0.05, mode="lower", K_train=K)

        p_dense = np.linspace(0.0, 1.0, 5001)
        phi = 1.0 - (1.0 - p_dense) ** k
        diff_up = eval_bernstein(h_up, p_dense) - phi
        diff_lo = phi - eval_bernstein(h_lo, p_dense)
        assert np.min(diff_up) >= -1e-12
        assert np.min(diff_lo) >= -1e-12

        # Theorem 1b Markov-Brothers barrier: M * G^2 >= k * (1 - exp(-1) - h(0))
        M = float(np.max(eval_bernstein(h_up, p_dense)))
        b = float(np.max(h_up))
        assert b >= M - 1e-12
        assert M * (G ** 2) >= k * (1.0 - np.exp(-1.0) - h_up[0]) - 1e-9

    @pytest.mark.parametrize("d,gamma", [(2, 0.2), (4, 0.3), (8, 0.5), (6, 1.0)])
    def test_constructive_theorem1_witness_and_bounds(self, d, gamma):
        G = 8
        k = 64
        out = constructive_theorem1_witness(G, k, d=d, gamma=gamma)
        h = out["h"]
        p_dense = np.linspace(0.0, 1.0, 4001)
        phi = 1.0 - (1.0 - p_dense) ** k
        assert np.min(eval_bernstein(h, p_dense) - phi) >= -1e-11
        assert out["b_actual"] <= out["b_bound"] + 1e-9

        # Check excess bound on a Beta(0.1, 20) distribution
        rng = np.random.default_rng(11)
        ps = rng.beta(0.1, 20.0, size=5000)
        true_rk = float(np.mean(1.0 - (1.0 - ps) ** k))
        expected_h = float(np.mean(eval_bernstein(h, ps)))
        e_pd = float(np.mean(ps ** d))
        if d <= 1.39 * k * gamma:
            assert expected_h - true_rk <= out["excess_bound"](e_pd) + 1e-9

    def test_certify_dominance_repairs_deficit(self):
        # Start with deliberately too-low constant 0
        h = np.zeros(5)
        h_cert, margin = certify_polynomial_dominance(h, k=16, mode="upper")
        assert margin >= 0.0
        assert np.allclose(h_cert, 1.0, atol=1e-7)


class TestTPISWProtocol:
    def test_auto_fit_and_steering_and_ds_prediction(self):
        rng = np.random.default_rng(99)
        k = 64
        # Sparse polar distribution: 90% at 0, 10% at 0.4
        p_tr = np.where(rng.random(500) < 0.1, 0.4, 0.0)
        p_val = np.where(rng.random(500) < 0.1, 0.4, 0.0)
        J_tr = (rng.random((500, k)) < p_tr[:, None]).astype(int)
        J_val = (rng.random((500, k)) < p_val[:, None]).astype(int)

        cfg = fit_tp_pisw_auto(J_tr, B=8, k=k, n_s=500, delta=0.05, seed=0)
        K_val = J_val[:, : cfg.G1].sum(axis=1)
        xi_val = (rng.random(len(J_val)) < cfg.pi_probs[K_val]).astype(float)
        Y_val = (J_val[:, :k].max(axis=1) > 0).astype(float)
        res = tp_pisw_bound(K_val, xi_val, Y_val, cfg, delta=0.05)
        assert 0.05 < res["bound"] < 0.35

        pred = predict_ds_pass(res["samples"], cfg.b_upper, n_s=500, delta=0.05, tau=0.35, beta=0.05, n_boot=200)
        assert 0.0 <= pred["p_hat_pass"] <= 1.0
        assert pred["u_pred_beta"] >= res["mean"]

    def test_active_redteam_rejects_zero_pi(self):
        with pytest.raises(ValueError, match="Proposition 2"):
            TPISWConfig.active_redteam(k=16, pi_probs=[0.0, 0.5, 0.5], f_vals=[0.1, 0.2, 0.3])

    def test_steering_weights_nonnegative_and_decreasing(self):
        G, k = 8, 64
        ks = np.arange(G)
        w = bernstein_steering_weights(ks, G, k)
        assert np.all(w >= 0.0)
        assert np.all(np.diff(w) <= 0.0)
        assert w[0] == pytest.approx(float(k))
        assert w[-1] == pytest.approx(0.0)

    def test_tp_pisw_samples_zero_over_zero(self):
        cfg = TPISWConfig.pure_polynomial(2, 16, np.array([0.1, 0.5, 1.0]))
        Z = tp_pisw_samples(np.array([0, 1, 2]), np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]), cfg)
        assert np.allclose(Z, [0.1, 0.5, 1.0])

    def test_solve_bernstein_witness_error_paths(self):
        pi = np.array([0.8, 0.2, 0.0])
        with pytest.raises(NotImplementedError):
            solve_bernstein_witness(2, 16, pi, n_target=100, delta=0.05, target_fn=lambda p: p ** 2)
        with pytest.raises(RuntimeError, match="failed"):
            # Impossible cap < 1.0 for upper dominance where h(1) >= phi(1) = 1.0
            solve_bernstein_witness(2, 16, pi, n_target=100, delta=0.05, range_caps=(0.1,))

    def test_predict_ds_pass_zero_sd_floor(self):
        z_const = np.full(80, 0.05)
        pred = predict_ds_pass(z_const, b_upper=1.0, n_s=200, delta=0.05, tau=0.25, beta=0.05, n_boot=50)
        assert pred["smoothing"] == "boundary_half"
        # Even when sample SD is zero, additive floor keeps u_pred_beta strictly above val_ub
        assert pred["u_pred_beta"] > pred["val_ub"]


class TestExact2BinAndDesignSelector:
    @staticmethod
    def _exact_miscoverage(n1, m2_plan, p1, q0, delta=0.05, ordering="studentized"):
        from scipy.stats import binom
        th = 1.0 - (1.0 - p1) * (1.0 - q0)
        k1_vals = np.arange(n1 + 1)
        p1_pmf = binom.pmf(k1_vals, n1, p1)
        miss = 0.0
        for k1 in k1_vals:
            if p1_pmf[k1] < 1e-12:
                continue
            m2 = min(m2_plan, n1 - int(k1))
            if m2 == 0:
                ub = exact_2bin_upper(int(k1), n1, 0, m2_plan, delta=delta, ordering=ordering, tol=5e-4)
                if ub < th - 1e-9:
                    miss += p1_pmf[k1]
                continue
            k2_vals = np.arange(m2 + 1)
            q0_pmf = binom.pmf(k2_vals, m2, q0)
            for k2 in k2_vals:
                if p1_pmf[k1] * q0_pmf[k2] < 1e-10:
                    continue
                ub = exact_2bin_upper(int(k1), n1, int(k2), m2_plan, delta=delta, ordering=ordering, tol=5e-4)
                if ub < th - 1e-9:
                    miss += p1_pmf[k1] * q0_pmf[k2]
                else:
                    # Monotonic in k2 roughly: still check all non-negligible entries
                    pass
        return float(miss)

    @pytest.mark.parametrize("n1,m2_plan,ordering", [
        (40, 20, "studentized"),
        (40, 40, "studentized"),
        (60, 30, "cp_product"),
        (30, 25, "studentized"),
    ])
    def test_exact_enumeration_coverage_including_active_cap(self, n1, m2_plan, ordering):
        # Evaluate boundary, interior, and high-p1 (active cap n1 - k1 < m2_plan) points exactly
        for p1, q0 in [(0.04, 0.5), (0.3, 0.2), (0.7, 0.3)]:
            miss = self._exact_miscoverage(n1, m2_plan, p1, q0, delta=0.05, ordering=ordering)
            assert miss <= 0.05 + 1e-6, f"Coverage violation for {ordering} ({n1},{m2_plan}) at ({p1},{q0}): {miss}"

    def test_design_selector_fallback_and_cap_enforcement(self):
        # Diffuse small cost ratio -> should pick G1=0 (SubES) cleanly
        sel = select_two_phase_design(0.45, 0.45, 1.0, 1.2, C_eval=400.0, n1_max=None, delta=0.05)
        assert sel["G1"] == 0
        # High cost asymmetry + clean Phase 1 -> picks two-phase strictly below SubES
        sel2 = select_two_phase_design(
            {1: 0.15, 2: 0.25, 4: 0.30, 8: 0.31},
            {1: 0.18, 2: 0.08, 4: 0.01, 8: 0.001},
            {1: 1.0, 2: 1.8, 4: 3.1, 8: 5.5},
            {1: 45.0, 2: 44.0, 4: 42.0, 8: 38.0},
            C_eval=20000.0,
            n1_max=3000,
            delta=0.05,
            n_mc=4,
        )
        assert sel2["G1"] > 0
        assert sel2["n1"] <= 3000

        out, n_done = apply_hard_budget_cap([3.0, 4.0, 5.0, 4.0], [0, 0, 0, 0], C_max=8.0)
        assert n_done == 2
        assert list(out) == [0, 0, 1, 1]

        out_ex, n_done_ex, spent_ex = apply_hard_budget_cap_exact([3.0, 4.0, 5.0, 4.0], [0, 0, 0, 0], C_max=8.0)
        assert n_done_ex == 2
        assert list(out_ex) == [0, 0, 1, 1]
        assert spent_ex == pytest.approx(8.0)

        # m2_obs == 0 has no bound below 1.0 on q0
        assert exact_2bin_upper(3, 100, 0, 0) == 1.0
        assert exact_2bin_upper(40, 40, 0, 20) == 1.0

        # Extended G1 up to 64 + dict subset compatibility
        sel3 = select_two_phase_design(0.05, 0.01, 16.0, 200.0, C_eval=40000.0, n1_max=1100, delta=0.05, n_mc=1)
        assert sel3["G1"] in (0, 1, 2, 4, 8, 16, 32, 64)

        pred_e2b = predict_exact2bin_ds_pass(20, 400, 2, 100, 400, 100, delta=0.05, tau=0.20, n_boot=40)
        assert 0.0 <= pred_e2b["p_hat_pass"] <= 1.0
        assert pred_e2b["method"] == "beta_posterior"

    def test_select_two_phase_design_deduplicates_clamped_n1(self):
        # polar_95_05 (w_hot=0.05, p_hot=1.0 -> p1=0.05, q0=0) at k=256:
        # When n1_max clamps G1=1 across all 4 frac1 values to identical (1, 1100, m2),
        # deduplication lets shortlist_k=4 evaluate G1 > 1 instead of stalling on G1=1.
        # Note on polar_95_05 with slight noise (e.g. w_hot=0.05, p_hot=0.2 -> p1 grows with G1):
        p1_d = {g: 0.05 * (1.0 - 0.8 ** g) for g in (1, 2, 4, 8, 16, 32, 64)}
        q0_d = {g: max(0.0, (0.05 - p1_d[g]) / (1.0 - p1_d[g])) for g in p1_d}
        c1_d = {g: float(g) for g in p1_d}
        c2_d = {g: float(256 - g) for g in p1_d}
        sel = select_two_phase_design(
            p1_d, q0_d, c1_d, c2_d, C_eval=48640.0, n1_max=1100, delta=0.05,
            candidate_G1=(0, 1, 2, 4, 8, 16, 32, 64), n_mc=3, shortlist_k=4, tol=3e-4,
        )
        assert sel["G1"] > 1

    @pytest.mark.parametrize("ordering", ["studentized", "cp_product"])
    def test_exact_2bin_small_n_high_p1_boundary(self, ordering):
        # Exact small-n boundary with large P(X1 = n1) = 0.99^10 ~ 0.904 must maintain <= 0.05 miscoverage
        miss = self._exact_miscoverage(10, 5, 0.99, 0.5, delta=0.05, ordering=ordering)
        assert miss <= 0.05 + 1e-6, f"High-p1 boundary violation for {ordering}: {miss}"

    def test_oracle_selects_subes_on_homog_001(self):
        # Under homog p=0.01 at k=256, c2/c1 < r* everywhere -> constrained Neyman & selector pick G1=0 (Sub-ES-CP)
        p = 0.01
        rk = 1.0 - (1.0 - p) ** 256
        g_grid = (0, 1, 2, 4, 8, 16, 32, 64)
        p1_d, q0_d, c1_d, c2_d = {}, {}, {}, {}
        for g in g_grid:
            if g == 0:
                continue
            qg = (1.0 - p) ** g
            p1_g = 1.0 - qg
            q0_d[g] = (rk - p1_g) / (1.0 - p1_g)
            p1_d[g] = p1_g
            c1_d[g] = p1_g / p
            c2_d[g] = (rk - p1_g) / (p * (1.0 - p1_g))
        sel = select_two_phase_design(
            p1_d, q0_d, c1_d, c2_d, C_eval=51200.0, n1_max=1100, delta=0.05, candidate_G1=g_grid
        )
        assert sel["G1"] == 0
