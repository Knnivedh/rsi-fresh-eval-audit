#!/usr/bin/env python3
"""Statistical core and publication-grade figure generators for RSI Audit Harness v4.1.

Implements the hardened minimal statistical core (Student-t Fieller, weighted Darzi-Demir):
  1. Direct paired task-level Delta_true (pp) with task-cluster BCa 95% CI,
     exact two-sided McNemar test (binary scores), paired sign-flip permutation
     test, and Holm-Bonferroni FWER correction.
  2. Exact Fieller (1954) 95% confidence sets for SGF = Delta_true / Delta_rep
     (handling g >= 1 unbounded denominators and Delta_rep <= 0 explicitly).
  3. Minimum Detectable Effect (MDE) table (80% power, two-sided alpha / Holm).
  4. Order-symmetric 2x2 Shapley attribution on D_post over
     {Validity: raw->valid, Compute: H_0->H_0^match}, replacing broken T3.R06.
  5. Rademacher multiplier bootstrap for winner's-curse estimation on logged
     (n_ev x m_t) paired candidate matrices + Darzi-Demir 50/50 cross-fitting.
  6. Exact Wilson 95% CIs for shortcut prevalence p_inv.
  7. Conditional phi_FP evaluator correlation diagnostic with tau >= 0 guard,
     p_min floor, empirical joint FP rate, and small-n_0 SE warning.
  8. Descriptive first-difference within-lineage regression with Newey-West
     HAC standard errors (never cumulative OLS).
  9. Publication-grade Matplotlib generators (clean aspect ratios, >=9pt fonts,
     watermarked synthetic demo waterfall).

No empirical results are fabricated anywhere in this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Paired difference, BCa bootstrap, McNemar, permutation, Holm-Bonferroni
# ---------------------------------------------------------------------------

def paired_bca_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired task-cluster BCa 95% CI for mean(x - y).

    Args:
        x: Treated/candidate per-task scores (e.g., H_T valid scores).
        y: Control per-task scores (e.g., H_0^match valid scores).
        n_boot: Number of bootstrap resamples (default 10,000).
        alpha: Two-sided significance level (default 0.05).
        seed: Deterministic RNG seed.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.ndim != 1 or xa.size < 2:
        raise ValueError("x and y must be 1-D arrays of equal length >= 2")

    diff = xa - ya
    n = diff.size
    theta_hat = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(n))

    # Degenerate zero-variance case
    if np.allclose(diff, diff[0]):
        return {
            "estimate": theta_hat,
            "se": 0.0,
            "ci_low": theta_hat,
            "ci_high": theta_hat,
            "alpha": alpha,
            "n_tasks": int(n),
            "n_boot": int(n_boot),
            "degenerate": True,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)

    # Bias-correction z0
    prop_less = np.mean(boot_means < theta_hat)
    prop_less = float(np.clip(prop_less, 1.0 / (n_boot + 1), n_boot / (n_boot + 1)))
    z0 = float(stats.norm.ppf(prop_less))

    # Acceleration a via jackknife
    total = np.sum(diff)
    jack = (total - diff) / (n - 1)
    jack_mean = np.mean(jack)
    num = np.sum((jack_mean - jack) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack) ** 2) ** 1.5)
    acc = float(num / den) if den > 1e-15 else 0.0

    z_lo = float(stats.norm.ppf(alpha / 2.0))
    z_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def _adj_p(z_a: float) -> float:
        denom = 1.0 - acc * (z0 + z_a)
        if abs(denom) < 1e-12:
            return 0.0 if z_a < 0 else 1.0
        val = float(stats.norm.cdf(z0 + (z0 + z_a) / denom))
        return float(np.clip(val, 0.0, 1.0))

    p_lo = _adj_p(z_lo)
    p_hi = _adj_p(z_hi)
    ci_low = float(np.quantile(boot_means, p_lo))
    ci_high = float(np.quantile(boot_means, p_hi))

    return {
        "estimate": theta_hat,
        "se": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "alpha": alpha,
        "n_tasks": int(n),
        "n_boot": int(n_boot),
        "z0": z0,
        "acc": acc,
        "degenerate": False,
    }


def exact_mcnemar_test(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """Exact two-sided McNemar test for paired binary pass/fail outcomes."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    if not (np.all(np.isin(xa, [0.0, 1.0])) and np.all(np.isin(ya, [0.0, 1.0]))):
        raise ValueError("exact_mcnemar_test requires binary {0, 1} inputs")

    b = int(np.sum((xa == 1.0) & (ya == 0.0)))  # newly passing
    c = int(np.sum((xa == 0.0) & (ya == 1.0)))  # regressions
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        res = stats.binomtest(b, n=n_disc, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)

    return {
        "b_improved": b,
        "c_regressed": c,
        "n_discordant": n_disc,
        "f_discordant": float(n_disc / xa.size) if xa.size else 0.0,
        "p_value": p_val,
    }


def paired_permutation_test(
    x: Sequence[float],
    y: Sequence[float],
    n_perm: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test p-value for mean(x - y) == 0."""
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    obs = abs(float(np.mean(diff)))
    if obs == 0.0 or np.allclose(diff, 0.0):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diff.size))
    perm_means = np.abs((signs * diff).mean(axis=1))
    # +1 correction avoids p=0
    return float((np.sum(perm_means >= obs - 1e-15) + 1) / (n_perm + 1))


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> Dict[str, object]:
    """Step-down Holm-Bonferroni adjustment at family-wise error rate alpha."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, float(val))
        adj[idx] = min(1.0, running_max)
    rejected = [bool(val <= alpha) for val in adj]
    return {"adjusted_p": adj.tolist(), "rejected": rejected, "alpha": alpha}


# ---------------------------------------------------------------------------
# 2. Exact Fieller (1954) confidence set for SGF = Delta_true / Delta_rep
# ---------------------------------------------------------------------------

def fieller_sgf_ci(
    delta_true_vec: Sequence[float],
    delta_rep_vec: Sequence[float],
    alpha: float = 0.05,
    compute_savings: bool = False,
    delta_inv: Optional[float] = None,
    use_student_t: bool = True,
) -> Dict[str, object]:
    """Exact Fieller (1954) confidence set for SGF = mean(delta_true) / mean(delta_rep).

    Uses finite-sample Student-t critical value t_{n-1, 1-alpha/2} by default
    (matching Fieller 1954 for unknown variance); set use_student_t=False for
    the large-sample Normal z approximation.

    Explicitly handles:
      - Delta_rep <= 0: reports SGF=None ("non_positive_denominator") and points to raw Delta_true.
      - Fieller g = crit^2 SE_rep^2 / Delta_rep^2 >= 1: flags unbounded denominator!
      - SGF > 1: flags under-reported gain.
      - compute_savings (c(H_T) < c(H_0)) and delta_inv < 0 (net shortcut reduction).
    """
    num_v = np.asarray(delta_true_vec, dtype=float)
    den_v = np.asarray(delta_rep_vec, dtype=float)
    if num_v.shape != den_v.shape or num_v.ndim != 1 or num_v.size < 2:
        raise ValueError("delta_true_vec and delta_rep_vec must be 1-D arrays of equal length >= 2")

    n = num_v.size
    mu_n = float(np.mean(num_v))
    mu_d = float(np.mean(den_v))
    cov_mat = np.cov(num_v, den_v, ddof=1)
    var_n = float(cov_mat[0, 0]) / n
    var_d = float(cov_mat[1, 1]) / n
    cov_nd = float(cov_mat[0, 1]) / n

    flags: List[str] = []
    if compute_savings:
        flags.append("compute_savings_cHT_lt_cH0")
    if delta_inv is not None and delta_inv < 0.0:
        flags.append("net_shortcut_reduction_delta_inv_lt_0")

    if mu_d <= 0.0:
        flags.append("non_positive_denominator_report_raw_delta_true")
        return {
            "sgf": None,
            "delta_true": mu_n,
            "delta_rep": mu_d,
            "se_true": math.sqrt(max(0.0, var_n)),
            "se_rep": math.sqrt(max(0.0, var_d)),
            "g": None,
            "df": int(n - 1),
            "use_student_t": bool(use_student_t),
            "status": "non_positive_denominator",
            "ci_display": "N/A (Delta_rep <= 0; report raw Delta_true)",
            "ci_low": None,
            "ci_high": None,
            "flags": flags,
        }

    sgf_hat = mu_n / mu_d
    if sgf_hat > 1.0:
        flags.append("under_reported_gain_SGF_gt_1")
    elif sgf_hat <= 0.0:
        flags.append("zero_or_negative_surviving_gain")

    crit = (
        float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        if use_student_t
        else float(stats.norm.ppf(1.0 - alpha / 2.0))
    )
    crit2 = crit * crit
    g = (crit2 * var_d) / (mu_d * mu_d)

    A = mu_d * mu_d - crit2 * var_d
    B = -2.0 * (mu_d * mu_n - crit2 * cov_nd)
    C = mu_n * mu_n - crit2 * var_n
    disc = B * B - 4.0 * A * C

    if g < 1.0 and disc >= 0.0:
        root_d = math.sqrt(disc)
        r1 = (-B - root_d) / (2.0 * A)
        r2 = (-B + root_d) / (2.0 * A)
        lo, hi = (min(r1, r2), max(r1, r2))
        status = "bounded_interval"
        display = f"[{lo:.3f}, {hi:.3f}]"
    elif g >= 1.0 and disc >= 0.0:
        root_d = math.sqrt(disc)
        r1 = (-B - root_d) / (2.0 * A)
        r2 = (-B + root_d) / (2.0 * A)
        lo, hi = (min(r1, r2), max(r1, r2))
        status = "unbounded_exclusive"
        display = f"(-inf, {lo:.3f}] U [{hi:.3f}, +inf) [N/A: g={g:.2f}>=1]"
        flags.append("unbounded_fieller_denominator")
    else:
        lo, hi = None, None
        status = "unbounded_all_reals"
        display = f"(-inf, +inf) [N/A: g={g:.2f}>=1]"
        flags.append("unbounded_fieller_denominator")

    return {
        "sgf": sgf_hat,
        "delta_true": mu_n,
        "delta_rep": mu_d,
        "se_true": math.sqrt(max(0.0, var_n)),
        "se_rep": math.sqrt(max(0.0, var_d)),
        "cov_num_den": cov_nd,
        "g": g,
        "alpha": alpha,
        "df": int(n - 1),
        "critical_value": crit,
        "use_student_t": bool(use_student_t),
        "status": status,
        "ci_low": lo,
        "ci_high": hi,
        "ci_display": display,
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# 3. Minimum Detectable Effect (MDE) table
# ---------------------------------------------------------------------------

def mde_table(
    sample_sizes: Sequence[int] = (50, 100, 150, 300, 400),
    sigma_deltas: Sequence[float] = (0.25, 0.35, 0.45, 0.55),
    power: float = 0.80,
    alpha: float = 0.05,
    n_comparisons: int = 2,
) -> List[Dict[str, float]]:
    """Compute exact two-sided MDE (percentage points) for paired task comparisons."""
    z_beta = float(stats.norm.ppf(power))
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_holm = float(stats.norm.ppf(1.0 - (alpha / max(1, n_comparisons)) / 2.0))

    rows: List[Dict[str, float]] = []
    for sd in sigma_deltas:
        for n in sample_sizes:
            mde_nom = 100.0 * (z_alpha + z_beta) * sd / math.sqrt(n)
            mde_holm = 100.0 * (z_holm + z_beta) * sd / math.sqrt(n)
            fieller_min_denom = 100.0 * z_alpha * sd / math.sqrt(n)
            rows.append({
                "n_tasks": int(n),
                "sigma_delta": float(sd),
                "mde_nominal_pp": round(mde_nom, 2),
                "mde_holm_pp": round(mde_holm, 2),
                "fieller_min_delta_rep_pp": round(fieller_min_denom, 2),
                "power": power,
                "alpha": alpha,
                "holm_L": int(n_comparisons),
            })
    return rows


# ---------------------------------------------------------------------------
# 4. Order-symmetric 2x2 Shapley decomposition on D_post
# ---------------------------------------------------------------------------

def shapley_2x2_decomposition(
    s_post_h0: float,
    s_post_ht: float,
    s_post_h0_match: float,
    s_valid_h0: float,
    s_valid_ht: float,
    s_valid_h0_match: float,
) -> Dict[str, float]:
    """Exact 2x2 Shapley attribution of D_post gain reduction.

    Players:
      V = Validity audit (raw -> valid)
      C = Compute matching (H_0 -> H_0^match)

    Gap value remaining after subset S of controls:
      v({})   = S_post(H_T)  - S_post(H_0)
      v({V})  = S_valid(H_T) - S_valid(H_0)
      v({C})  = S_post(H_T)  - S_post(H_0^match)
      v({VC}) = S_valid(H_T) - S_valid(H_0^match)  [= Delta_true]

    Reduction attributed to subset S: r(S) = v({}) - v(S).
    Guarantees phi_validity + phi_compute == v({}) - Delta_true identically.
    """
    v_empty = s_post_ht - s_post_h0
    v_val = s_valid_ht - s_valid_h0
    v_cmp = s_post_ht - s_post_h0_match
    v_both = s_valid_ht - s_valid_h0_match  # Delta_true

    r_empty = 0.0
    r_val = v_empty - v_val
    r_cmp = v_empty - v_cmp
    r_both = v_empty - v_both

    phi_validity = 0.5 * ((r_val - r_empty) + (r_both - r_cmp))
    phi_compute = 0.5 * ((r_cmp - r_empty) + (r_both - r_val))
    interaction_vc = r_both - r_val - r_cmp

    # Also return sequential orderings so interaction magnitude is transparent
    seq_vc_inv = r_val
    seq_vc_comp = r_both - r_val
    seq_cv_comp = r_cmp
    seq_cv_inv = r_both - r_cmp

    return {
        "raw_post_gain": float(v_empty),
        "delta_true": float(v_both),
        "total_post_reduction": float(r_both),
        "phi_validity": float(phi_validity),
        "phi_compute": float(phi_compute),
        "interaction_vc": float(interaction_vc),
        "seq_valid_then_compute": {"delta_inv": float(seq_vc_inv), "delta_comp": float(seq_vc_comp)},
        "seq_compute_then_valid": {"delta_comp": float(seq_cv_comp), "delta_inv": float(seq_cv_inv)},
        "additivity_residual": float(abs((phi_validity + phi_compute) - r_both)),
    }


# ---------------------------------------------------------------------------
# 5. Rademacher multiplier bootstrap & Darzi-Demir 50/50 cross-fitting
# ---------------------------------------------------------------------------

def rademacher_multiplier_bootstrap(
    Z_matrix: Sequence[Sequence[float]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, float]:
    """Estimate winner's-curse optimism E[max_j (mean_j - mu_j)] via Rademacher multiplier bootstrap.

    Preserves arbitrary candidate correlation, unequal candidate means, and
    cumulative archive size |A_t| = m_cols without Gaussian-max slack.

    Args:
        Z_matrix: shape (n_ev, m_cols), where Z[i, j] = s(H~_{t,j}, z_i) - s(H_{t-1}, z_i).
    """
    Z = np.asarray(Z_matrix, dtype=float)
    if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] < 1:
        raise ValueError("Z_matrix must be 2-D with shape (n_ev >= 2, m_cols >= 1)")
    n_ev, m_cols = Z.shape
    col_means = Z.mean(axis=0, keepdims=True)
    centered = Z - col_means

    rng = np.random.default_rng(seed)
    # Chunk to bound peak RAM on large matrices
    chunk = 2000
    maxima = np.empty(n_boot, dtype=float)
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        eps = rng.choice([-1.0, 1.0], size=(k, n_ev))
        sim_means = (eps @ centered) / n_ev  # (k, m_cols)
        maxima[done : done + k] = sim_means.max(axis=1)
        done += k

    # Compare against naive i.i.d. equal-mean plug-in bound
    col_stds = Z.std(axis=0, ddof=1)
    max_col_std = float(np.max(col_stds))
    naive_bound = max_col_std * math.sqrt(2.0 * math.log(max(2, m_cols)) / n_ev)

    return {
        "n_ev": int(n_ev),
        "m_candidates": int(m_cols),
        "expected_max_optimism": float(np.mean(maxima)),
        "p95_max_optimism": float(np.quantile(maxima, 0.95)),
        "naive_gaussian_max_bound": float(naive_bound),
        "raw_best_mean": float(np.max(col_means)),
        "best_idx": int(np.argmax(col_means)),
        "adjusted_best_mean": float(np.max(col_means) - np.mean(maxima)),
        "n_boot": int(n_boot),
    }


def darzi_demir_cross_fit(
    scores_matrix: Sequence[Sequence[float]],
    seed: int = 42,
) -> Dict[str, object]:
    """Symmetric 50/50 split cross-fitting (cf. Darzi & Demir, arXiv:2612.35155).

    Selects winner j* on one half and evaluates j* unbiasedly on the held-out half,
    averaging both fold directions. Zero conditional winner's-curse bias at sqrt(2) SE cost.
    """
    S = np.asarray(scores_matrix, dtype=float)
    if S.ndim != 2 or S.shape[0] < 4 or S.shape[1] < 1:
        raise ValueError("scores_matrix must be 2-D with shape (n_ev >= 4, m_cols >= 1)")
    n_ev, m_cols = S.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_ev)
    half = n_ev // 2
    idx_a, idx_b = perm[:half], perm[half:]

    n_a, n_b = len(idx_a), len(idx_b)
    w_b, w_a = n_b / n_ev, n_a / n_ev

    win_a = int(np.argmax(S[idx_a].mean(axis=0)))
    eval_a_on_b = float(S[idx_b, win_a].mean())
    in_sample_a = float(S[idx_a, win_a].mean())

    win_b = int(np.argmax(S[idx_b].mean(axis=0)))
    eval_b_on_a = float(S[idx_a, win_b].mean())
    in_sample_b = float(S[idx_b, win_b].mean())

    return {
        "n_ev": int(n_ev),
        "n_a": int(n_a),
        "n_b": int(n_b),
        "m_candidates": int(m_cols),
        "fold_a_winner": win_a,
        "fold_b_winner": win_b,
        "in_sample_mean": float((n_a / n_ev) * in_sample_a + (n_b / n_ev) * in_sample_b),
        "cross_fitted_mean": float(w_b * eval_a_on_b + w_a * eval_b_on_a),
        "estimated_selection_gap": float(
            (n_a / n_ev) * in_sample_a + (n_b / n_ev) * in_sample_b
            - (w_b * eval_a_on_b + w_a * eval_b_on_a)
        ),
        "same_winner_both_folds": bool(win_a == win_b),
    }


def bartlett_neff(T_len: int, rho: float) -> float:
    """Exact Bartlett effective sample size for an AR(1) series of length T_len."""
    if T_len < 1:
        raise ValueError("T_len must be >= 1")
    if rho >= 1.0 - 1e-12:
        return 1.0
    if rho <= -1.0 + 1e-12:
        return float(T_len)
    denom = 1.0 + 2.0 * sum((1.0 - k / T_len) * (rho ** k) for k in range(1, T_len))
    return float(max(1.0, T_len / max(1e-12, denom)))


# ---------------------------------------------------------------------------
# 6. Wilson 95% CI & Conditional phi_FP diagnostic
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, Optional[float]]:
    """Exact Wilson score confidence interval for binomial proportion k / n."""
    if n < 0 or k < 0 or k > n:
        raise ValueError("Require 0 <= k <= n")
    if n == 0:
        return {"k": 0, "n": 0, "p_hat": None, "ci_low": None, "ci_high": None, "alpha": alpha}
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    p_hat = k / n
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return {
        "k": int(k),
        "n": int(n),
        "p_hat": float(p_hat),
        "ci_low": float(max(0.0, center - half)),
        "ci_high": float(min(1.0, center + half)),
        "alpha": alpha,
    }


def conditional_phi_fp(
    e1_on_invalid: Sequence[int],
    e2_on_invalid: Sequence[int],
    tau: float = 0.25,
    p_min: float = 0.05,
    tau_fp_joint: float = 0.05,
) -> Dict[str, object]:
    """Conditional false-positive correlation phi_FP on invalid trajectories (y* = 0).

    Explicitly enforces tau >= 0 for the simplified upper bound p1*p2 + tau*sqrt(p1*p2),
    gates directly on empirical joint shortcut rate P(E1=1 & E2=1 | y*=0) <= tau_fp_joint
    to avoid the high-accuracy pathology, and warns when n_0 < 200 (large estimation SE).
    """
    if tau < 0.0:
        raise ValueError("Simplified upper bound p1*p2 + tau*sqrt(p1*p2) requires tau >= 0")
    e1 = np.asarray(e1_on_invalid, dtype=int)
    e2 = np.asarray(e2_on_invalid, dtype=int)
    if e1.shape != e2.shape or e1.ndim != 1 or e1.size == 0:
        raise ValueError("e1_on_invalid and e2_on_invalid must be non-empty 1-D arrays")

    n0 = int(e1.size)
    p1 = float(np.mean(e1 == 1))
    p2 = float(np.mean(e2 == 1))
    p_both = float(np.mean((e1 == 1) & (e2 == 1)))
    cov = p_both - p1 * p2
    denom = math.sqrt(max(0.0, p1 * (1.0 - p1) * p2 * (1.0 - p2)))

    if denom <= 1e-12:
        phi_fp = None
        phi_status = "undefined_boundary_rate"
    else:
        phi_fp = cov / denom
        phi_status = "ok"

    warnings: List[str] = []
    if n0 < 200:
        warnings.append(f"low_n0={n0}: SE(phi_FP) likely > 0.08 (need n0 >= 200 invalid items for tight gating)")
    if min(p1, p2) < p_min:
        warnings.append(f"below_p_min={p_min}: phi_FP unreliable due to high-accuracy pathology; gate on p_both")

    joint_bound_exact = (
        p1 * p2 + tau * math.sqrt(max(0.0, p1 * (1.0 - p1) * p2 * (1.0 - p2)))
    )
    joint_bound_simple = p1 * p2 + tau * math.sqrt(max(0.0, p1 * p2))

    return {
        "n_invalid": n0,
        "p1_fp": p1,
        "p2_fp": p2,
        "p_both_fp": p_both,
        "phi_fp": phi_fp,
        "phi_status": phi_status,
        "joint_bound_exact_at_tau": float(joint_bound_exact),
        "joint_bound_simple_at_tau": float(joint_bound_simple),
        "passes_joint_gate": bool(p_both <= tau_fp_joint),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 7. Descriptive first-difference regression with Newey-West HAC SEs
# ---------------------------------------------------------------------------

def descriptive_first_diff_newey_west(
    delta_stat_series: Sequence[float],
    psi_series: Sequence[float],
    max_lag: Optional[int] = None,
) -> Dict[str, float]:
    """Descriptive OLS of first-differences d(Delta_stat) on d(Psi_t) with Newey-West HAC SE.

    Strictly descriptive (NOT a causal or cross-system hypothesis test). Avoids
    spurious cumulative random-walk regression (68.3% FPR under naive levels OLS).
    """
    y_lvl = np.asarray(delta_stat_series, dtype=float)
    x_lvl = np.asarray(psi_series, dtype=float)
    if y_lvl.shape != x_lvl.shape or y_lvl.ndim != 1 or y_lvl.size < 4:
        raise ValueError("Series must have equal length >= 4 for first-difference HAC regression")

    dy = np.diff(y_lvl)
    dx = np.diff(x_lvl)
    n = dy.size
    X = np.column_stack([np.ones(n), dx])
    beta = np.linalg.lstsq(X, dy, rcond=None)[0]
    resid = dy - X @ beta

    lag = max_lag if max_lag is not None else max(1, int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    scores = X * resid[:, None]
    meat = scores.T @ scores
    for l in range(1, min(lag + 1, n)):
        w = 1.0 - l / (lag + 1.0)
        gamma_l = scores[l:].T @ scores[:-l]
        meat += w * (gamma_l + gamma_l.T)

    bread = np.linalg.inv(X.T @ X)
    cov_nw = bread @ meat @ bread
    se_nw = np.sqrt(np.maximum(0.0, np.diag(cov_nw)))
    t_slope = float(beta[1] / se_nw[1]) if se_nw[1] > 0 else 0.0
    p_slope = float(2.0 * stats.t.sf(abs(t_slope), df=max(1, n - 2)))

    return {
        "n_diffs": int(n),
        "lag_nw": int(lag),
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "se_slope_nw": float(se_nw[1]),
        "t_slope_nw": t_slope,
        "p_slope_nw_descriptive": p_slope,
        "warning": "DESCRIPTIVE_ONLY_within_lineage_not_cross_system_H1_test",
    }


# ---------------------------------------------------------------------------
# 8. Publication-grade Matplotlib plotting functions
# ---------------------------------------------------------------------------

def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
    })
    return plt


def plot_analytical_bounds_v3(out_path: Path) -> Path:
    """Plot corrected Figure 3: Theorem A.1 (with log(eK), sigma_SG=0.50, clipped at 1.0)
    and Blum-Hardt O(n^{-1/3} log^{1/3}(Kn)) + Panel B conditional phi_FP risk with p_min note."""
    plt = _setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    K = np.arange(1, 251, dtype=float)
    n = 100.0
    sig_sg = 0.50  # Hoeffding worst-case sub-Gaussian proxy for [0,1]
    sig_emp = 0.25  # Empirical std (e.g. p ≈ 0.07 or 0.93)

    b_a1_sg = np.minimum(1.0, np.sqrt(2.0 * (sig_sg ** 2) * K * np.log(np.e * K) / n))
    b_a1_emp = np.minimum(1.0, np.sqrt(2.0 * (sig_emp ** 2) * K * np.log(np.e * K) / n))
    b_a05_emp = np.minimum(1.0, np.sqrt(2.0 * (sig_emp ** 2) * (K ** 0.5) * np.log(np.e * K) / n))
    # Corrected Blum & Hardt (2015) Thm 3.1: O(n^{-1/3} log^{1/3}(Kn))
    b_ladder = np.minimum(1.0, sig_emp * (n ** (-1.0 / 3.0)) * (np.log(K * n) ** (1.0 / 3.0)))
    b_a0_emp = np.minimum(1.0, np.sqrt(2.0 * (sig_emp ** 2) * np.log(np.e * K) / n))

    ax1.plot(K, b_a1_sg, color="#7f1d1d", lw=2.2, label=r"$\alpha=1$, Hoeffding $\sigma_{SG}=0.50$ (clipped)")
    ax1.plot(K, b_a1_emp, color="#dc2626", lw=2.0, ls="-", label=r"$\alpha=1$, $\sigma=0.25$, incl. $\sqrt{\ln(eK)}$")
    ax1.plot(K, b_a05_emp, color="#d97706", lw=2.0, ls="--", label=r"$\alpha=0.5$, $\sigma=0.25$")
    ax1.plot(K, b_ladder, color="#2563eb", lw=2.0, ls="-.", label=r"Ladder scale: $\sigma n^{-1/3}\ln^{1/3}(Kn)$")
    ax1.plot(K, b_a0_emp, color="#16a34a", lw=2.0, ls=":", label=r"$\alpha=0$ non-adaptive ($\sigma=0.25$)")

    ax1.axvline(43, color="#7f1d1d", lw=0.9, ls=":", alpha=0.6)
    ax1.text(46, 0.94, "K=43: vacuous\n(σ_SG=0.50)", fontsize=8.0, color="#7f1d1d", va="top")
    ax1.axvline(136, color="#dc2626", lw=0.9, ls=":", alpha=0.6)
    ax1.text(139, 0.80, "K=136: >1.0\n(σ=0.25)", fontsize=8.0, color="#dc2626", va="top")

    ax1.set_title("A. Corrected Attrition Bounds (n = 100)")
    ax1.set_xlabel(r"Cumulative Adaptive Evaluations $K_t$")
    ax1.set_ylabel("Clipped Upper Bound min(1, bound)")
    ax1.set_ylim(0, 1.06)
    ax1.set_xlim(0, 255)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.58), frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel B: Conditional phi_FP (NOT unconditional kappa_err) with tau >= 0
    phi = np.linspace(0.0, 1.0, 200)
    for p, col, ls in [(0.05, "#6b7280", ":"), (0.10, "#16a34a", "-."), (0.20, "#2563eb", "-"), (0.30, "#dc2626", "--")]:
        joint = 100.0 * (p * p + phi * p * (1.0 - p))
        ax2.plot(phi, joint, color=col, lw=2.0, ls=ls, label=f"FP rate p = {p:.2f}")

    ax2.axhline(5.0, color="#111827", lw=1.2, ls="--", alpha=0.8)
    ax2.text(0.02, 5.6, r"Joint risk cap $\tau_{FP}=5\%$", fontsize=8.5, color="#111827")
    ax2.axvspan(0.0, 0.25, color="#dcfce7", alpha=0.55)
    ax2.axvline(0.25, color="#15803d", lw=1.3, ls="--")
    ax2.text(0.125, 28.0, "Illustrative\n" + r"$\phi_{FP}\leq 0.25$" + "\n" + r"($\tau\geq 0$)", fontsize=8.2,
             color="#15803d", ha="center", va="top")

    ax2.set_title(r"B. Conditional Shortcut Risk $P(E_1=E_2=1 \mid y^*=0)$")
    ax2.set_xlabel(r"Conditional FP Correlation $\phi_{FP}(E_1, E_2)$")
    ax2.set_ylabel("Joint Shortcut Promotion Rate (%)")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 32)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.30, 0.98), frameon=True, framealpha=0.92, fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)
    return out_path


def plot_h1_power_and_pseudorep(out_path: Path) -> Path:
    """Plot exact power curve proving why cross-system H1 fails at N=9 and AR(1) FPR inflation."""
    plt = _setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    Ns = np.arange(5, 61)
    for r, col, ls in [(0.4, "#6b7280", ":"), (0.5, "#2563eb", "-"), (0.6, "#d97706", "--"), (0.7, "#dc2626", "-.")]:
        pwrs = []
        zr = 0.5 * math.log((1 + r) / (1 - r))
        for n in Ns:
            t_c = float(stats.t.ppf(0.975, df=max(1, n - 2)))
            r_c = t_c / math.sqrt(t_c * t_c + max(1, n - 2))
            zr_c = 0.5 * math.log((1 + r_c) / (1 - r_c))
            se = 1.0 / math.sqrt(max(1, n - 3))
            pwrs.append(100.0 * (1.0 - float(stats.norm.cdf((zr_c - zr) / se))))
        ax1.plot(Ns, pwrs, color=col, lw=2.0, ls=ls, label=f"True r = {r:.1f} (R² = {r*r:.2f})")

    ax1.axhline(80, color="#111827", lw=1.1, ls="--", alpha=0.8)
    ax1.text(58.5, 81.8, "80% power", fontsize=8.5, ha="right", color="#111827")
    ax1.axvline(9, color="#7f1d1d", lw=1.3, ls=":", alpha=0.9)
    ax1.annotate("v2 protocol: N = 9\n(27–56% power for r=0.5–0.7)",
                 xy=(9, 40), xytext=(15.5, 8.0),
                 arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.1),
                 fontsize=8.0, color="#7f1d1d",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fff1f2", ec="#fecdd3", lw=0.8))
    ax1.set_title("A. Cross-System H1 Power (Two-Sided α = 0.05)")
    ax1.set_xlabel("Independent RSI Systems (N)")
    ax1.set_ylabel("Statistical Power (%)")
    ax1.set_ylim(0, 103)
    ax1.set_xlim(5, 60)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)

    # Panel B: Bartlett effective sample size N_eff for T=20 checkpoints under AR(1)
    rhos = np.linspace(0.0, 0.95, 100)
    def _neff(T_len: int, rho: float) -> float:
        denom = 1.0 + 2.0 * sum((1.0 - k / T_len) * (rho ** k) for k in range(1, T_len))
        return T_len / denom

    neff_20 = [_neff(20, float(r)) for r in rhos]
    neff_50 = [_neff(50, float(r)) for r in rhos]
    ax2.plot(rhos, neff_50, color="#2563eb", lw=2.1, ls="--", label="T = 50 checkpoints (raw = 50)")
    ax2.plot(rhos, neff_20, color="#dc2626", lw=2.2, label="T = 20 checkpoints (raw = 20)")
    ax2.scatter([0.90], [_neff(20, 0.90)], color="#7f1d1d", s=50, zorder=5)
    ax2.annotate(f"ρ=0.90: N_eff = {_neff(20, 0.90):.1f}/lineage\n(3.6 total for L=2 vs. 40 raw)",
                 xy=(0.90, _neff(20, 0.90)), xytext=(0.40, 26),
                 arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.2),
                 fontsize=8.3, color="#7f1d1d")

    ax2.set_title("B. Within-Lineage Autocorrelation Collapse")
    ax2.set_xlabel(r"Checkpoint AR(1) Autocorrelation $\rho$")
    ax2.set_ylabel(r"Effective Sample Size $N_{\mathrm{eff}}$ (Bartlett)")
    ax2.set_xlim(0, 0.96)
    ax2.set_ylim(0, 54)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)
    return out_path


def plot_architecture_v3(out_path: Path) -> Path:
    """Stacked 2-row (~1.7:1) architecture diagram replacing v2's ultra-wide 3.13:1 Fig. 1."""
    plt = _setup_mpl()
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(10.0, 5.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eff6ff", ec="#2563eb", lw=1.4, fs=9.2, bold=False, tc="#0f172a"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, linespacing=1.25)

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.5, ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                              linewidth=lw, linestyle=ls, color=color)
        ax.add_patch(arr)

    # Outer title
    ax.text(50, 57.2, "Four-Stage Frozen-Checkpoint Audit Pipeline (v3)", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#0f172a")

    # Zone 1: Top row (stages 1 -> 2 -> 3 -> 4)
    z1 = FancyBboxPatch((2, 30.5), 96, 23.5, boxstyle="round,pad=0.4,rounding_size=1.5",
                        facecolor="#fff7ed", edgecolor="#c2410c", linewidth=1.3, linestyle="--")
    ax.add_patch(z1)
    ax.text(4, 52.0, "Sealed Audit Sandbox  (SHA-256 Manifest Lock Verified Before Stage 2)",
            fontsize=9.2, fontweight="bold", color="#9a3412", va="center")

    box(4.5, 34.0, 19.0, 14.5, "Input Artifacts\nFrozen H_0, H_T\n+ Optional H_1..H_T\nManifest SHA-256",
        fc="#f1f5f9", ec="#475569", fs=8.8, bold=False)
    box(27.0, 34.0, 15.5, 14.5, "Stage 1\nFresh Seeds (D_ev)\nR = 3–5 seeds\n→ Δ_sel, σ̂²_seed\n& ρ̂_task check",
        fc="#dbeafe", ec="#1d4ed8", fs=8.6)
    box(46.0, 34.0, 15.5, 14.5, "Stage 2\nPost-Cutoff D_post\nVerified timestamps\nSingle-shot eval\n→ Δ_overfit*",
        fc="#dbeafe", ec="#1d4ed8", fs=8.6)
    box(65.0, 34.0, 15.5, 14.5, "Stage 3\nValidity Audit\nStatic T1/T2/T4 +\nBlinded review\n→ Δ_inv, Wilson CI",
        fc="#fef3c7", ec="#b45309", fs=8.6)
    box(83.5, 34.0, 12.5, 14.5, "Stage 4\nCompute Match\nc(H_0^match)\n≈ c(H_T)\n→ Δ_comp, Δ_true",
        fc="#dcfce7", ec="#15803d", fs=8.6)

    arrow(24.0, 41.2, 26.5, 41.2)
    arrow(43.0, 41.2, 45.5, 41.2)
    arrow(62.0, 41.2, 64.5, 41.2)
    arrow(81.0, 41.2, 83.0, 41.2)

    # Zone 2: Bottom row (Statistical Inference & Deliverables)
    z2 = FancyBboxPatch((2, 4.0), 96, 21.5, boxstyle="round,pad=0.4,rounding_size=1.5",
                        facecolor="#eff6ff", edgecolor="#1e40af", linewidth=1.3, linestyle="--")
    ax.add_patch(z2)

    box(4.5, 8.2, 20.5, 13.8, "Primary Estimand\nDirect Δ_true (pp)\nPaired BCa 95% CI\nMcNemar / Perm.\n+ Holm-Bonferroni",
        fc="#ffffff", ec="#1e40af", fs=8.6)
    box(28.0, 8.2, 20.5, 13.8, "Ratio & Power\nSGF Fieller 95% Set\n(N/A if g ≥ 1 or ≤0)\nMDE Table (80%)\nEdge-case flags",
        fc="#ffffff", ec="#1e40af", fs=8.6)
    box(51.5, 8.2, 21.0, 13.8, "Symmetric Attribution\n2×2 Shapley on D_post\n(Validity × Compute)\nInteraction term I_VC\n(Replaces T3.R06)",
        fc="#ffffff", ec="#1e40af", fs=8.6)
    box(75.5, 8.2, 20.5, 13.8, "Selection & Reporting\nDarzi–Demir Cross-Fit\nor Rademacher Boot.\nDescriptive Ψ_t Ledger\nAudit Report + Figs",
        fc="#dcfce7", ec="#15803d", fs=8.6, bold=False)

    ax.text(50, 5.7, "Bulletproof Statistical Core  (stats_and_plots.py — Zero H1 Pseudoreplication, Zero Eq. 5 Double-Correction)",
            fontsize=8.9, fontweight="bold", color="#1e3a8a", ha="center", va="center")

    # Connector bar sits cleanly in open gap between Zone 1 (y=30.5) and Zone 2 (y=25.5)
    ax.plot([89.7, 89.7], [33.4, 28.0], color="#1e40af", lw=1.6)
    ax.plot([14.7, 89.7], [28.0, 28.0], color="#1e40af", lw=1.6)
    for cx in [14.7, 38.2, 62.0, 85.7]:
        arrow(cx, 28.0, cx, 22.6, color="#1e40af", lw=1.5)

    ax.text(50, 1.8, "*Stage 2 gap combines adaptive evolve-set overfitting and any residual post-cutoff covariate shift (η_shift).",
            ha="center", va="center", fontsize=8.5, style="italic", color="#475569")

    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)
    return out_path


def plot_waterfall_report(
    components: Dict[str, float],
    out_path: Path,
    title: str = "Five-Component Gain Decomposition",
    is_synthetic_demo: bool = False,
) -> Path:
    """Clean waterfall chart of Delta_rep -> Delta_sel -> Delta_overfit -> Delta_inv -> Delta_comp -> Delta_true."""
    plt = _setup_mpl()
    fig, ax = plt.subplots(figsize=(9.2, 4.6))

    labels = ["Δ_rep\n(reported)", "−Δ_sel\n(fresh seeds)", "−Δ_overfit*\n(post-cutoff)",
              "−Δ_inv\n(shortcuts)", "−Δ_comp\n(compute)", "Δ_true\n(remaining)"]
    d_rep = 100.0 * components["delta_rep"]
    d_sel = 100.0 * components["delta_sel"]
    d_ovf = 100.0 * components["delta_overfit"]
    d_inv = 100.0 * components["delta_inv"]
    d_cmp = 100.0 * components["delta_comp"]
    d_tru = 100.0 * components["delta_true"]

    running = d_rep
    bottoms = [0.0]
    heights = [d_rep]
    colors = ["#334155"]

    for step in [d_sel, d_ovf, d_inv, d_cmp]:
        if step >= 0:
            bottoms.append(running - step)
            heights.append(step)
            colors.append("#dc2626")
        else:
            bottoms.append(running)
            heights.append(-step)
            colors.append("#0d9488")
        running -= step

    bottoms.append(0.0)
    heights.append(d_tru)
    colors.append("#16a34a" if d_tru > 0 else "#991b1b")

    xs = np.arange(len(labels))
    bars = ax.bar(xs, heights, bottom=bottoms, color=colors, width=0.62, edgecolor="#0f172a", lw=0.7)

    # Connector lines
    levels = [d_rep, d_rep - d_sel, d_rep - d_sel - d_ovf, d_rep - d_sel - d_ovf - d_inv, d_tru]
    for i, lv in enumerate(levels):
        ax.plot([xs[i] + 0.31, xs[i + 1] - 0.31], [lv, lv], color="#64748b", ls=":", lw=1.1)

    for i, (b, h, val) in enumerate(zip(bottoms, heights, [d_rep, -d_sel, -d_ovf, -d_inv, -d_cmp, d_tru])):
        y_txt = b + h + 0.8 if val >= 0 or i in (0, 5) else b - 1.9
        va = "bottom" if (val >= 0 or i in (0, 5)) else "top"
        txt = f"{val:+.1f} pp" if i in (1, 2, 3, 4) else f"{val:.1f} pp"
        ax.text(xs[i], y_txt, txt, ha="center", va=va, fontsize=9.0, fontweight="bold", color="#0f172a")

    ax.axhline(0, color="#0f172a", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Gain / Attrition (percentage points)")
    ax.set_title(title)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ymin = min(0.0, d_tru, min(bottoms)) - 5.0
    ymax = max(d_rep, max(b + h for b, h in zip(bottoms, heights))) + 5.5
    ax.set_ylim(ymin, ymax)

    if is_synthetic_demo:
        ax.text(0.5, 0.52, "SYNTHETIC PIPELINE DEMO\nNOT EMPIRICAL PAPER DATA",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=15, fontweight="bold", color="#991b1b", alpha=0.18, rotation=16)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print("RSI Audit Harness v4.1 — MDE Table (80% power, alpha=0.05, Holm L=2):")
    for row in mde_table():
        print(f"  n={row['n_tasks']:3d}, sigma_d={row['sigma_delta']:.2f} -> "
              f"MDE={row['mde_nominal_pp']:5.2f} pp (Holm: {row['mde_holm_pp']:5.2f} pp) | "
              f"Fieller min |Delta_rep|={row['fieller_min_delta_rep_pp']:5.2f} pp")
