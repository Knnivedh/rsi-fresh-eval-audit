#!/usr/bin/env python3
"""
run_simulations.py — Reproducible Monte Carlo Simulations & v4 Publication Figures
for "How Much of Recursive Self-Improvement Survives Fresh Evaluation?" (v4).

Produces:
  1. /home/antigravity/rsi_audit_v3/paper/sim_results.json
  2. /home/antigravity/rsi_audit_v3/paper/figures_v4/fig1_architecture_v4.png
  3. /home/antigravity/rsi_audit_v3/paper/figures_v4/fig2_evidence_synthesis_v4.png
  4. /home/antigravity/rsi_audit_v3/paper/figures_v4/fig3_bounds_and_phifp_v4.png
  5. /home/antigravity/rsi_audit_v3/paper/figures_v4/fig4_sim_selection_and_fieller_v4.png
  6. /home/antigravity/rsi_audit_v3/paper/figures_v4/fig5_sim_h1_and_phifp_se_v4.png
  7. /home/antigravity/rsi_audit_v3/paper/figures_v4/fig6_sim_shapley_and_demo_v4.png

Strict scientific integrity:
  - ZERO fabricated LLM benchmark outcomes.
  - All Monte Carlo studies are seeded, reproducible, and use exact functions from
    stats_and_plots.py where applicable.
  - Figure 2 plots ONLY verified primary/peer-reviewed Dec 2026 findings from the
    public record (zero unverified secondary blog statistics).
  - Figure 6 Panel B plots the explicitly watermarked synthetic pipeline demo from
    harness/outputs/demo/demo_audit_report.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import stats

# Ensure harness directory is importable
HARNESS_DIR = Path(__file__).resolve().parent
PAPER_DIR = HARNESS_DIR.parent / "paper"
FIG_DIR = PAPER_DIR / "figures_v4"
SIM_JSON = PAPER_DIR / "sim_results.json"
DEMO_JSON = HARNESS_DIR / "outputs" / "demo" / "demo_audit_report.json"

if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from stats_and_plots import (  # noqa: E402
    conditional_phi_fp,
    mde_table,
    shapley_2x2_decomposition,
    wilson_ci,
)

MASTER_SEED = 20261228

# Colorblind-safe Okabe-Ito-inspired palette + neutral slates
PAL = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "crimson": "#991B1B",
    "slate": "#1E293B",
    "mid": "#475569",
    "gray": "#64748B",
    "light": "#CBD5E1",
    "bg_soft": "#F8FAFC",
}


def setup_mpl() -> None:
    """Configure Matplotlib for crisp 300-DPI print-ready figures (>=9pt at 6.5in width)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.8,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.8,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.grid": False,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.75,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ===========================================================================
# Simulation 1: Winner's-Curse Estimation (10,000 trials, n_ev=100, sigma=0.25)
# ===========================================================================

def _eval_sim1_cell(
    rng: np.random.Generator,
    n_trials: int,
    n_ev: int,
    m: int,
    sigma_seed: float,
    rho_cand: float = 0.0,
    rho_task: float = 0.0,
    dominant_delta: float = 0.0,
    n_rad_boot: int = 128,
    chunk_size: int = 200,
) -> Dict[str, float]:
    """Run one Sim 1 cell vectorized over chunks of trials."""
    mu = np.zeros(m, dtype=float)
    if dominant_delta != 0.0:
        mu[0] = dominant_delta
    max_mu = float(np.max(mu))

    naive_plugin = sigma_seed * math.sqrt(2.0 * math.log(max(2, m)) / n_ev)

    true_opt_sum = 0.0          # E[X_bar_{j*} - mu_{j*}]
    true_max_bias_sum = 0.0     # E[max_j X_bar_j - max_j mu_j]
    rad_est_sum = 0.0           # E_trial[E_R[max_j R @ (X - X_bar) / n_ev]]
    rad_sq_err_sum = 0.0
    dd_cf_mean_sum = 0.0        # Darzi-Demir 50/50 cross-fitted mean
    dd_in_mean_sum = 0.0        # Darzi-Demir half-sample in-sample mean
    dd_true_mu_sum = 0.0        # 0.5*(mu[j_A] + mu[j_B])
    dd_gap_sum = 0.0            # in_sample - cross_fitted
    dd_cf_sq_err_sum = 0.0      # (dd_cf - 0.5*(mu[j_A]+mu[j_B]))^2
    full_sel_sq_err_sum = 0.0   # (X_bar_{j*} - mu_{j*})^2
    dd_same_win = 0
    dom_selected_full = 0
    dom_selected_half = 0

    half = n_ev // 2
    s_rc = math.sqrt(rho_cand)
    s_1mrc = math.sqrt(1.0 - rho_cand)
    s_rt = math.sqrt(rho_task)
    s_1mrt = math.sqrt(1.0 - rho_task)

    done = 0
    while done < n_trials:
        b = min(chunk_size, n_trials - done)
        if rho_task > 0.0:
            # Shared global RNG shock across all tasks for candidate j
            g_cand = rng.standard_normal((b, 1, m))
            eps = rng.standard_normal((b, n_ev, m))
            noise = sigma_seed * (s_rt * g_cand + s_1mrt * eps)
        elif rho_cand > 0.0:
            # Equicorrelated candidates sharing task-level difficulty shock
            z_task = rng.standard_normal((b, n_ev, 1))
            eps = rng.standard_normal((b, n_ev, m))
            noise = sigma_seed * (s_rc * z_task + s_1mrc * eps)
        else:
            noise = sigma_seed * rng.standard_normal((b, n_ev, m))

        X = noise + mu[None, None, :]  # (b, n_ev, m)
        means = X.mean(axis=1)         # (b, m)
        win_full = np.argmax(means, axis=1)
        row_idx = np.arange(b)
        best_mean = means[row_idx, win_full]
        best_true_mu = mu[win_full]
        opt_trial = best_mean - best_true_mu
        true_opt_sum += float(np.sum(opt_trial))
        true_max_bias_sum += float(np.sum(best_mean - max_mu))
        full_sel_sq_err_sum += float(np.sum(opt_trial ** 2))
        if dominant_delta != 0.0:
            dom_selected_full += int(np.sum(win_full == 0))

        # Rademacher multiplier bootstrap (vectorized BLAS matmul per chunk)
        Xc = X - means[:, None, :]  # (b, n_ev, m)
        R = rng.choice([-1.0, 1.0], size=(b, n_rad_boot, n_ev))
        rad_means = (R @ Xc) / n_ev  # (b, n_rad_boot, m)
        rad_est = rad_means.max(axis=2).mean(axis=1)  # (b,)
        rad_est_sum += float(np.sum(rad_est))
        rad_sq_err_sum += float(np.sum((rad_est - opt_trial) ** 2))

        # Darzi-Demir 50/50 split cross-fitting (fixed split equivalent to random
        # permutation since simulated tasks are exchangeable)
        mA = X[:, :half, :].mean(axis=1)
        mB = X[:, half:, :].mean(axis=1)
        win_A = np.argmax(mA, axis=1)
        win_B = np.argmax(mB, axis=1)
        in_A = mA[row_idx, win_A]
        ev_A_on_B = mB[row_idx, win_A]
        in_B = mB[row_idx, win_B]
        ev_B_on_A = mA[row_idx, win_B]

        dd_in = 0.5 * (in_A + in_B)
        dd_cf = 0.5 * (ev_A_on_B + ev_B_on_A)
        dd_mu = 0.5 * (mu[win_A] + mu[win_B])
        dd_in_mean_sum += float(np.sum(dd_in))
        dd_cf_mean_sum += float(np.sum(dd_cf))
        dd_true_mu_sum += float(np.sum(dd_mu))
        dd_gap_sum += float(np.sum(dd_in - dd_cf))
        dd_cf_sq_err_sum += float(np.sum((dd_cf - dd_mu) ** 2))
        dd_same_win += int(np.sum(win_A == win_B))
        if dominant_delta != 0.0:
            dom_selected_half += int(np.sum(win_A == 0) + np.sum(win_B == 0))

        done += b

    true_opt = true_opt_sum / n_trials
    true_max_bias = true_max_bias_sum / n_trials
    rad_est_mean = rad_est_sum / n_trials
    rad_rmse = math.sqrt(rad_sq_err_sum / n_trials)
    dd_in_mean = dd_in_mean_sum / n_trials
    dd_cf_mean = dd_cf_mean_sum / n_trials
    dd_true_mu = dd_true_mu_sum / n_trials
    dd_gap_mean = dd_gap_sum / n_trials
    dd_cond_bias = dd_cf_mean - dd_true_mu
    dd_cf_rmse = math.sqrt(dd_cf_sq_err_sum / n_trials)
    full_sel_rmse = math.sqrt(full_sel_sq_err_sum / n_trials)

    naive_ratio = naive_plugin / true_opt if true_opt > 1e-12 else float("nan")
    rad_ratio = rad_est_mean / true_opt if true_opt > 1e-12 else float("nan")

    # Theoretical full-sample SE (for reference SE ratio)
    theo_se_single = sigma_seed / math.sqrt(n_ev)
    dd_cf_sd = math.sqrt(max(0.0, dd_cf_sq_err_sum / n_trials - dd_cond_bias ** 2))

    out = {
        "m": int(m),
        "rho_cand": float(rho_cand),
        "rho_task": float(rho_task),
        "dominant_delta": float(dominant_delta),
        "naive_eq5_plugin": float(naive_plugin),
        "true_optimism": float(true_opt),
        "true_max_bias": float(true_max_bias),
        "rademacher_mean": float(rad_est_mean),
        "rademacher_rmse": float(rad_rmse),
        "naive_over_true_ratio": float(naive_ratio),
        "rademacher_over_true_ratio": float(rad_ratio),
        "dd_in_sample_mean": float(dd_in_mean),
        "dd_cross_fit_mean": float(dd_cf_mean),
        "dd_selected_true_mu": float(dd_true_mu),
        "dd_cond_bias": float(dd_cond_bias),
        "dd_estimated_gap": float(dd_gap_mean),
        "dd_cf_rmse": float(dd_cf_rmse),
        "dd_cf_se": float(dd_cf_sd),
        "dd_se_over_single_arm_se": float(dd_cf_sd / theo_se_single),
        "full_sel_rmse": float(full_sel_rmse),
        "dd_same_winner_rate": float(dd_same_win / n_trials),
    }
    if dominant_delta != 0.0:
        out["prob_select_dominant_full"] = float(dom_selected_full / n_trials)
        out["prob_select_dominant_half"] = float(dom_selected_half / (2.0 * n_trials))
    return out


def run_sim1(seed: int, n_trials: int = 10_000) -> Dict[str, object]:
    print(f"[Sim 1] Running winner's-curse estimation ({n_trials:,} trials/cell)...")
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_ev = 100
    sigma_seed = 0.25
    ms = [2, 5, 10, 20, 50]
    rhos = [0.0, 0.5, 0.9]
    rho_tasks = [0.0, 0.05, 0.10, 0.30, 0.50]

    grid_cand_corr = []
    for rho in rhos:
        for m in ms:
            grid_cand_corr.append(
                _eval_sim1_cell(rng, n_trials, n_ev, m, sigma_seed, rho_cand=rho, rho_task=0.0)
            )

    grid_shared_rng = []
    for rt in rho_tasks:
        for m in ms:
            grid_shared_rng.append(
                _eval_sim1_cell(rng, n_trials, n_ev, m, sigma_seed, rho_cand=0.0, rho_task=rt)
            )

    grid_unequal_mean = []
    for m in ms:
        grid_unequal_mean.append(
            _eval_sim1_cell(rng, n_trials, n_ev, m, sigma_seed, rho_cand=0.0, rho_task=0.0, dominant_delta=0.10)
        )

    # Double-correction illustration: subtracting Eq. (5) from an unbiased D_post score
    double_corr = {
        "m10_n100_sigma025_bias_pp": float(-100.0 * 0.25 * math.sqrt(2.0 * math.log(10.0) / 100.0)),
        "m10_n100_sigma050_bias_pp": float(-100.0 * 0.50 * math.sqrt(2.0 * math.log(10.0) / 100.0)),
    }

    print(f"[Sim 1] Done in {time.time() - t0:.1f}s")
    return {
        "n_trials": n_trials,
        "n_ev": n_ev,
        "sigma_seed": sigma_seed,
        "n_rad_boot_per_trial": 128,
        "grid_candidate_corr": grid_cand_corr,
        "grid_shared_rng": grid_shared_rng,
        "grid_unequal_mean_dom_010": grid_unequal_mean,
        "double_correction_dpost": double_corr,
    }


# ===========================================================================
# Simulation 2: Ratio SGF vs. Direct Delta_true (10,000 trials/cell)
# ===========================================================================

def _bca_from_boot_and_jack(
    theta_hat: np.ndarray,
    theta_boot: np.ndarray,
    theta_jack: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized BCa confidence intervals for a batch of trials (size b).

    theta_hat:  (b,)
    theta_boot: (b, B)
    theta_jack: (b, n)
    """
    b, B = theta_boot.shape
    # Bias-correction z0
    prop_less = np.mean(theta_boot < theta_hat[:, None], axis=1)
    eps = 0.5 / B
    prop_less = np.clip(prop_less, eps, 1.0 - eps)
    z0 = stats.norm.ppf(prop_less)

    # Jackknife acceleration a
    j_mean = np.mean(theta_jack, axis=1, keepdims=True)
    diff = j_mean - theta_jack
    num_a = np.sum(diff ** 3, axis=1)
    den_a = 6.0 * (np.sum(diff ** 2, axis=1) ** 1.5)
    acc = np.where(den_a > 1e-18, num_a / den_a, 0.0)
    # Clip extreme acceleration only when denominator nearly vanishes
    acc = np.clip(acc, -0.5, 0.5)

    z_lo = float(stats.norm.ppf(alpha / 2.0))
    z_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))

    d_lo = 1.0 - acc * (z0 + z_lo)
    d_hi = 1.0 - acc * (z0 + z_hi)
    a1 = np.where(np.abs(d_lo) > 1e-9, stats.norm.cdf(z0 + (z0 + z_lo) / d_lo), alpha / 2.0)
    a2 = np.where(np.abs(d_hi) > 1e-9, stats.norm.cdf(z0 + (z0 + z_hi) / d_hi), 1.0 - alpha / 2.0)
    a1 = np.clip(a1, 0.5 / B, 1.0 - 0.5 / B)
    a2 = np.clip(a2, 0.5 / B, 1.0 - 0.5 / B)

    # Order statistics along bootstrap axis
    s_boot = np.sort(theta_boot, axis=1)
    idx_lo = np.clip(np.rint(a1 * (B - 1)).astype(int), 0, B - 1)
    idx_hi = np.clip(np.rint(a2 * (B - 1)).astype(int), 0, B - 1)
    rows = np.arange(b)
    ci_lo = s_boot[rows, idx_lo]
    ci_hi = s_boot[rows, idx_hi]
    # Ensure ordering
    lo_out = np.minimum(ci_lo, ci_hi)
    hi_out = np.maximum(ci_lo, ci_hi)
    return lo_out, hi_out


def run_sim2(seed: int, n_trials: int = 10_000) -> Dict[str, object]:
    print(f"[Sim 2] Running SGF Fieller vs. naive BCa vs. direct Delta_true ({n_trials:,} trials/cell)...")
    t0 = time.time()
    rng = np.random.default_rng(seed)

    sample_sizes = [100, 300, 400]
    delta_reps = [0.02, 0.05, 0.10, 0.20, 0.30]
    sigmas = [0.25, 0.40]
    sgf_true = 0.50
    r_num_den = 0.30  # paired correlation between task-level Delta_true and Delta_rep
    n_boot = 399
    alpha = 0.05
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z_crit * z_crit

    # Cholesky of unit-variance correlation matrix
    L_corr = np.array([[1.0, 0.0], [r_num_den, math.sqrt(1.0 - r_num_den ** 2)]], dtype=float)

    rows: List[Dict[str, object]] = []
    for n in sample_sizes:
        chunk_size = 50
        p_unif = np.full(n, 1.0 / n, dtype=float)

        for sigma_d in sigmas:
            for d_rep in delta_reps:
                d_true = sgf_true * d_rep

                f_cov = 0
                f_bounded = 0
                f_unbounded_g = 0
                f_nonpos_d = 0
                f_widths: List[float] = []

                nbca_cov = 0
                nbca_sign_flip = 0
                nbca_widths: List[float] = []
                nbca_finite_cov = 0
                nbca_finite_n = 0

                dt_cov = 0
                dt_widths: List[float] = []
                dt_power_gt0 = 0

                done = 0
                while done < n_trials:
                    b = min(chunk_size, n_trials - done)
                    # Draw bivariate normal task-level paired differences: (b, n, 2)
                    Z = rng.standard_normal((b, n, 2))
                    pair = (Z @ L_corr.T) * sigma_d
                    num = pair[:, :, 0] + d_true  # (b, n)
                    den = pair[:, :, 1] + d_rep   # (b, n)

                    mu_n = num.mean(axis=1)
                    mu_d = den.mean(axis=1)
                    cn = num - mu_n[:, None]
                    cd = den - mu_d[:, None]
                    var_n = np.sum(cn * cn, axis=1) / (n * (n - 1))
                    var_d = np.sum(cd * cd, axis=1) / (n * (n - 1))
                    cov_nd = np.sum(cn * cd, axis=1) / (n * (n - 1))

                    # --- Exact Fieller (1954) 95% confidence set ---
                    g = (z2 * var_d) / np.where(np.abs(mu_d) > 1e-15, mu_d * mu_d, 1e-30)
                    A = mu_d * mu_d - z2 * var_d
                    B = -2.0 * (mu_d * mu_n - z2 * cov_nd)
                    C = mu_n * mu_n - z2 * var_n
                    disc = B * B - 4.0 * A * C

                    # Exact Fieller coverage: true ratio theta0 = sgf_true is in set iff
                    # (mu_n - theta0 * mu_d)^2 <= z^2 * Var(mu_n - theta0 * mu_d)
                    num_f = mu_n - sgf_true * mu_d
                    var_f = var_n - 2.0 * sgf_true * cov_nd + (sgf_true ** 2) * var_d
                    in_fieller = (num_f ** 2) <= z2 * var_f
                    f_cov += int(np.sum(in_fieller))

                    is_nonpos = mu_d <= 0.0
                    is_bounded = (~is_nonpos) & (g < 1.0) & (disc >= 0.0)
                    is_unb_pos = (~is_nonpos) & (~is_bounded)
                    f_nonpos_d += int(np.sum(is_nonpos))
                    f_bounded += int(np.sum(is_bounded))
                    f_unbounded_g += int(np.sum(is_unb_pos))

                    if np.any(is_bounded):
                        r_d = np.sqrt(disc[is_bounded])
                        A_b = A[is_bounded]
                        B_b = B[is_bounded]
                        r1 = (-B_b - r_d) / (2.0 * A_b)
                        r2 = (-B_b + r_d) / (2.0 * A_b)
                        w_b = np.abs(r2 - r1)
                        f_widths.extend(w_b.tolist())

                    # --- Paired nonparametric bootstrap via BLAS multinomial weights ---
                    W = rng.multinomial(n, p_unif, size=n_boot) / float(n)  # (n_boot, n)
                    num_b = num @ W.T  # (b, n_boot)
                    den_b = den @ W.T  # (b, n_boot)

                    # Direct Delta_true BCa
                    dt_jack = (np.sum(num, axis=1, keepdims=True) - num) / (n - 1)
                    dt_lo, dt_hi = _bca_from_boot_and_jack(mu_n, num_b, dt_jack, alpha=alpha)
                    dt_cov += int(np.sum((dt_lo <= d_true) & (d_true <= dt_hi)))
                    dt_widths.extend((dt_hi - dt_lo).tolist())
                    dt_power_gt0 += int(np.sum(dt_lo > 0.0))

                    # Naive ratio BCa on SGF = mu_n / mu_d (as typically misused in practice)
                    sign_flip = np.any(den_b <= 0.0, axis=1)
                    nbca_sign_flip += int(np.sum(sign_flip))
                    safe_den = np.where(np.abs(mu_d) > 1e-9, mu_d, np.where(mu_d >= 0, 1e-9, -1e-9))
                    sgf_hat = mu_n / safe_den
                    safe_den_b = np.where(np.abs(den_b) > 1e-9, den_b, np.where(den_b >= 0, 1e-9, -1e-9))
                    sgf_b = num_b / safe_den_b
                    dd_jack = (np.sum(den, axis=1, keepdims=True) - den) / (n - 1)
                    safe_dd_j = np.where(np.abs(dd_jack) > 1e-9, dd_jack, np.where(dd_jack >= 0, 1e-9, -1e-9))
                    sgf_jack = dt_jack / safe_dd_j

                    nb_lo, nb_hi = _bca_from_boot_and_jack(sgf_hat, sgf_b, sgf_jack, alpha=alpha)
                    hit_nb = (nb_lo <= sgf_true) & (sgf_true <= nb_hi)
                    nbca_cov += int(np.sum(hit_nb))
                    nbca_widths.extend((nb_hi - nb_lo).tolist())
                    no_flip = ~sign_flip
                    if np.any(no_flip):
                        nbca_finite_cov += int(np.sum(hit_nb[no_flip]))
                        nbca_finite_n += int(np.sum(no_flip))

                    done += b

                # Theoretical Fieller g at true population parameters
                se_rep_true = sigma_d / math.sqrt(n)
                g_pop = z2 * (se_rep_true ** 2) / (d_rep ** 2)
                fieller_med_w = float(np.median(f_widths)) if f_widths else None
                nbca_med_w = float(np.median(nbca_widths))
                nbca_p95_w = float(np.quantile(nbca_widths, 0.95))
                dt_med_w_pp = float(100.0 * np.median(dt_widths))

                rows.append({
                    "n": int(n),
                    "sigma_delta": float(sigma_d),
                    "delta_rep": float(d_rep),
                    "delta_true": float(d_true),
                    "sgf_true": float(sgf_true),
                    "g_population": float(g_pop),
                    "fieller_coverage": float(f_cov / n_trials),
                    "fieller_bounded_rate": float(f_bounded / n_trials),
                    "fieller_unbounded_rate": float((f_unbounded_g + f_nonpos_d) / n_trials),
                    "fieller_unbounded_g_ge1_rate": float(f_unbounded_g / n_trials),
                    "fieller_nonpos_denom_rate": float(f_nonpos_d / n_trials),
                    "fieller_median_bounded_width": fieller_med_w,
                    "naive_bca_coverage_all": float(nbca_cov / n_trials),
                    "naive_bca_coverage_no_flip": float(nbca_finite_cov / nbca_finite_n) if nbca_finite_n > 0 else None,
                    "naive_bca_boot_sign_flip_rate": float(nbca_sign_flip / n_trials),
                    "naive_bca_median_width": nbca_med_w,
                    "naive_bca_p95_width": nbca_p95_w,
                    "direct_delta_true_bca_coverage": float(dt_cov / n_trials),
                    "direct_delta_true_median_width_pp": dt_med_w_pp,
                    "direct_delta_true_power_gt0": float(dt_power_gt0 / n_trials),
                })

    # Exact analytical MDE table (80% power, alpha=0.05 & Holm L=2)
    mde_rows = mde_table(
        sample_sizes=(50, 100, 150, 300, 400),
        sigma_deltas=(0.25, 0.35, 0.45, 0.55),
        power=0.80,
        alpha=0.05,
        n_comparisons=2,
    )

    print(f"[Sim 2] Done in {time.time() - t0:.1f}s")
    return {
        "n_trials": n_trials,
        "n_boot_per_trial": n_boot,
        "sgf_true": sgf_true,
        "r_num_den": r_num_den,
        "alpha": alpha,
        "grid": rows,
        "mde_table": mde_rows,
    }


# ===========================================================================
# Simulation 3: H1 Power & AR(1) Pseudoreplication (5,000 trials)
# ===========================================================================

def _bartlett_neff(T_len: int, rho: float) -> float:
    if rho >= 1.0 - 1e-12:
        return 1.0
    denom = 1.0 + 2.0 * sum((1.0 - k / T_len) * (rho ** k) for k in range(1, T_len))
    return float(T_len / denom)


def _ols_and_nw_fd_fpr_batch(
    X: np.ndarray,
    Y: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute empirical FPR at nominal alpha for:
      1. Naive levels OLS (df = T - 2)
      2. First-difference OLS with Newey-West HAC SE (matching stats_and_plots.py)
    X, Y: shape (n_trials, T)
    """
    n_trials, T = X.shape
    t_crit_lvl = float(stats.t.ppf(1.0 - alpha / 2.0, df=T - 2))

    # 1. Naive levels OLS (vectorized)
    xm = X - X.mean(axis=1, keepdims=True)
    ym = Y - Y.mean(axis=1, keepdims=True)
    sxx = np.sum(xm * xm, axis=1)
    sxy = np.sum(xm * ym, axis=1)
    b1 = sxy / np.where(sxx > 1e-18, sxx, 1.0)
    resid = ym - b1[:, None] * xm
    rss = np.sum(resid * resid, axis=1)
    se2 = (rss / (T - 2)) / np.where(sxx > 1e-18, sxx, 1.0)
    t_lvl = np.abs(b1) / np.sqrt(np.maximum(1e-30, se2))
    fpr_lvl = float(np.mean(t_lvl > t_crit_lvl))
    r2_lvl = float(np.median(1.0 - rss / np.maximum(1e-30, np.sum(ym * ym, axis=1))))

    # 2. First-differences with Newey-West HAC SE (vectorized)
    dX = np.diff(X, axis=1)
    dY = np.diff(Y, axis=1)
    n = dX.shape[1]
    lag = max(1, int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    t_crit_fd = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(1, n - 2)))

    dxm = dX - dX.mean(axis=1, keepdims=True)
    dym = dY - dY.mean(axis=1, keepdims=True)
    dsxx = np.sum(dxm * dxm, axis=1)
    dsxy = np.sum(dxm * dym, axis=1)
    db1 = dsxy / np.where(dsxx > 1e-18, dsxx, 1.0)
    dres = dym - db1[:, None] * dxm
    # Demeaned slope score u_t = dxm_t * dres_t (equivalent to (X'X)^-1 X' e for slope)
    u = dxm * dres
    meat = np.sum(u * u, axis=1)
    for l in range(1, min(lag + 1, n)):
        w = 1.0 - l / (lag + 1.0)
        gamma_l = np.sum(u[:, l:] * u[:, :-l], axis=1)
        meat += 2.0 * w * gamma_l
    se_nw = np.sqrt(np.maximum(1e-30, meat)) / np.where(dsxx > 1e-18, dsxx, 1.0)
    t_fd = np.abs(db1) / np.where(se_nw > 1e-18, se_nw, 1e-18)
    fpr_fd = float(np.mean(t_fd > t_crit_fd))

    return {
        "naive_levels_ols_fpr": fpr_lvl,
        "naive_levels_median_r2": r2_lvl,
        "nw_first_diff_fpr": fpr_fd,
        "nw_lag": int(lag),
    }


def _gen_ar1(rng: np.random.Generator, n_trials: int, T: int, rho: float) -> np.ndarray:
    eps = rng.standard_normal((n_trials, T))
    out = np.empty((n_trials, T), dtype=float)
    if rho >= 1.0 - 1e-12:
        return np.cumsum(eps, axis=1)
    out[:, 0] = eps[:, 0] / math.sqrt(max(1e-12, 1.0 - rho * rho))
    for t in range(1, T):
        out[:, t] = rho * out[:, t - 1] + eps[:, t]
    return out


def run_sim3(seed: int, n_trials: int = 5_000) -> Dict[str, object]:
    print(f"[Sim 3] Running H1 power & AR(1) pseudoreplication ({n_trials:,} trials)...")
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Part 3A: Exact analytical power (Fisher-z approximation vs exact noncentral t/r)
    Ns = list(range(5, 61))
    rs = [0.4, 0.5, 0.6, 0.7]
    power_curves: Dict[str, List[float]] = {}
    power_at_n9: Dict[str, float] = {}
    n_for_80: Dict[str, int] = {}
    for r in rs:
        zr = 0.5 * math.log((1.0 + r) / (1.0 - r))
        pwrs = []
        found_80 = None
        for n in Ns:
            t_c = float(stats.t.ppf(0.975, df=max(1, n - 2)))
            r_c = t_c / math.sqrt(t_c * t_c + max(1, n - 2))
            zr_c = 0.5 * math.log((1.0 + r_c) / (1.0 - r_c))
            se = 1.0 / math.sqrt(max(1, n - 3))
            p = float(1.0 - stats.norm.cdf((zr_c - zr) / se) + stats.norm.cdf((-zr_c - zr) / se))
            pwrs.append(p)
            if n == 9:
                power_at_n9[f"r={r:.1f}"] = p
            if found_80 is None and p >= 0.80:
                found_80 = n
        power_curves[f"r={r:.1f}"] = pwrs
        n_for_80[f"r={r:.1f}"] = int(found_80) if found_80 is not None else -1

    # Part 3B: Bartlett N_eff
    rho_grid_neff = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    bartlett_rows = [
        {"rho": float(r), "neff_T20": _bartlett_neff(20, r), "neff_T50": _bartlett_neff(50, r)}
        for r in rho_grid_neff
    ]

    # Part 3C: Empirical FPR at nominal alpha=0.05
    rhos_fpr = [0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]
    ar1_fpr_rows = []
    for T in (20, 50):
        for rho in rhos_fpr:
            X = _gen_ar1(rng, n_trials, T, rho)
            Y = _gen_ar1(rng, n_trials, T, rho)
            res = _ols_and_nw_fd_fpr_batch(X, Y, alpha=0.05)
            ar1_fpr_rows.append({"T": int(T), "rho": float(rho), "dgp": "independent_ar1", **res})

    # Monotone Psi_t = sqrt(t) vs driftless random walk
    mono_rw_rows = []
    for T in (20, 50):
        psi = np.sqrt(np.arange(1, T + 1, dtype=float))
        X = np.broadcast_to(psi[None, :], (n_trials, T)).copy()
        Y = _gen_ar1(rng, n_trials, T, 1.0)
        res = _ols_and_nw_fd_fpr_batch(X, Y, alpha=0.05)
        mono_rw_rows.append({"T": int(T), "dgp": "psi_sqrt_t_vs_random_walk", **res})

    print(f"[Sim 3] Done in {time.time() - t0:.1f}s")
    return {
        "n_trials": n_trials,
        "alpha": 0.05,
        "N_values": Ns,
        "power_curves": power_curves,
        "power_at_N9": power_at_n9,
        "N_for_80pct_power": n_for_80,
        "bartlett_neff": bartlett_rows,
        "ar1_empirical_fpr": ar1_fpr_rows,
        "monotone_psi_vs_rw_fpr": mono_rw_rows,
    }


# ===========================================================================
# Simulation 4: kappa_err vs. phi_FP & Small-n_0 Estimation (5,000 trials)
# ===========================================================================

def _exact_kappa_counterexample(
    pi0: float,
    p1: float,
    p2: float,
    phi_fp: float,
    q1: float,
    q2: float,
    joint_fn: float,
) -> Dict[str, float]:
    """Exact 2x2x2 joint table for unconditional kappa_err vs. conditional phi_FP."""
    # On y*=0: e_j = 1[E_j=1] (FP)
    p11 = p1 * p2 + phi_fp * math.sqrt(p1 * (1.0 - p1) * p2 * (1.0 - p2))
    p10 = p1 - p11
    p01 = p2 - p11
    p00 = 1.0 - p11 - p10 - p01

    # On y*=1: e_j = 1[E_j=0] (FN)
    q11 = joint_fn
    q10 = q1 - q11
    q01 = q2 - q11
    q00 = 1.0 - q11 - q10 - q01

    # Unconditional error indicator table (e1, e2)
    pi1 = 1.0 - pi0
    c11 = pi0 * p11 + pi1 * q11
    c10 = pi0 * p10 + pi1 * q10
    c01 = pi0 * p01 + pi1 * q01
    c00 = pi0 * p00 + pi1 * q00

    pe1 = c11 + c10
    pe2 = c11 + c01
    po = c11 + c00
    pe = pe1 * pe2 + (1.0 - pe1) * (1.0 - pe2)
    kappa_err = (po - pe) / (1.0 - pe)

    return {
        "pi_invalid": float(pi0),
        "p1_fp": float(p1),
        "p2_fp": float(p2),
        "q1_fn": float(q1),
        "q2_fn": float(q2),
        "joint_fn": float(q11),
        "phi_fp": float(phi_fp),
        "joint_shortcut_rate_cond_invalid": float(p11),
        "acc_e1": float(1.0 - pe1),
        "acc_e2": float(1.0 - pe2),
        "unconditional_kappa_err": float(kappa_err),
        "passes_naive_kappa_025_gate": bool(kappa_err <= 0.25),
    }


def _phi_fp_fisher_ci(phi_hat: np.ndarray, n0: int, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Fisher z-transform approximate 95% CI width for binary phi correlation."""
    z_c = float(stats.norm.ppf(1.0 - alpha / 2.0))
    clipped = np.clip(phi_hat, -0.999, 0.999)
    fz = np.arctanh(clipped)
    se_z = 1.0 / math.sqrt(max(1, n0 - 3))
    lo = np.tanh(fz - z_c * se_z)
    hi = np.tanh(fz + z_c * se_z)
    return lo, hi


def run_sim4(seed: int, n_trials: int = 5_000) -> Dict[str, object]:
    print(f"[Sim 4] Running kappa_err vs. phi_FP & small-n0 estimation ({n_trials:,} trials/cell)...")
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Counterexample 1: exact v3/v4 counterexample (kappa_err = -0.0989 while phi_FP = +1.0)
    ce_kappa = _exact_kappa_counterexample(
        pi0=0.50, p1=0.20, p2=0.20, phi_fp=1.0, q1=0.50, q2=0.50, joint_fn=0.0
    )
    # Counterexample 2: high-accuracy pathology (small p -> huge phi_FP, tiny joint risk)
    ce_high_acc = _exact_kappa_counterexample(
        pi0=0.50, p1=0.05, p2=0.05, phi_fp=0.80, q1=0.05, q2=0.05, joint_fn=0.0
    )
    # Verify via harness conditional_phi_fp on exact toy sample (n0=100, p1=p2=0.20, phi=1.0)
    e1_toy = [1] * 20 + [0] * 80
    e2_toy = [1] * 20 + [0] * 80
    harness_check = conditional_phi_fp(e1_toy, e2_toy, tau=0.25, tau_fp_joint=0.05)

    n0_list = [20, 30, 40, 100, 200, 500]
    true_phi = 0.70
    tau = 0.25

    def sim_n0_grid(p1: float, p2: float) -> List[Dict[str, object]]:
        p11 = p1 * p2 + true_phi * math.sqrt(p1 * (1.0 - p1) * p2 * (1.0 - p2))
        p10 = p1 - p11
        p01 = p2 - p11
        p00 = 1.0 - p11 - p10 - p01
        probs = np.array([p11, p10, p01, p00], dtype=float)
        rows = []
        for n0 in n0_list:
            counts = rng.multinomial(n0, probs, size=n_trials).astype(float)
            c11, c10, c01, c00 = counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]
            ph1 = (c11 + c10) / n0
            ph2 = (c11 + c01) / n0
            pboth = c11 / n0
            num = pboth - ph1 * ph2
            den = np.sqrt(np.maximum(0.0, ph1 * (1.0 - ph1) * ph2 * (1.0 - ph2)))
            defined = den > 1e-12
            phi_hat = num[defined] / den[defined]
            lo_f, hi_f = _phi_fp_fisher_ci(phi_hat, n0, alpha=0.05)
            w_fisher = hi_f - lo_f

            # Also Wilson CI width on joint shortcut rate p_both
            k_both = c11.astype(int)
            w_wilson = np.array([
                float(wilson_ci(int(k), n0)["ci_high"] - wilson_ci(int(k), n0)["ci_low"])
                for k in k_both
            ])

            rows.append({
                "n0": int(n0),
                "p1": float(p1),
                "p2": float(p2),
                "true_phi_fp": float(true_phi),
                "true_joint_rate": float(p11),
                "undefined_rate": float(np.mean(~defined)),
                "phi_hat_mean": float(np.mean(phi_hat)),
                "phi_hat_empirical_se": float(np.std(phi_hat, ddof=1)),
                "phi_hat_emp_95_width": float(np.quantile(phi_hat, 0.975) - np.quantile(phi_hat, 0.025)),
                "phi_hat_emp_p25": float(np.quantile(phi_hat, 0.025)),
                "phi_hat_emp_p975": float(np.quantile(phi_hat, 0.975)),
                "fisher_ci_mean_width": float(np.mean(w_fisher)),
                "fisher_ci_coverage": float(np.mean((lo_f <= true_phi) & (true_phi <= hi_f))),
                "false_pass_rate_tau_025": float(np.mean(phi_hat <= tau)),
                "false_pass_rate_all_incl_undef": float(np.sum(phi_hat <= tau) / n_trials),
                "joint_rate_mean": float(np.mean(pboth)),
                "joint_wilson_95_mean_width": float(np.mean(w_wilson)),
            })
        return rows

    primary_grid = sim_n0_grid(0.20, 0.20)
    sens_grid_p010 = sim_n0_grid(0.10, 0.10)

    print(f"[Sim 4] Done in {time.time() - t0:.1f}s")
    return {
        "n_trials": n_trials,
        "true_phi_fp": true_phi,
        "tau_threshold": tau,
        "counterexample_kappa_vs_phifp": ce_kappa,
        "counterexample_high_accuracy_pathology": ce_high_acc,
        "harness_verification_note": {
            "phi_fp": harness_check["phi_fp"],
            "p_both_fp": harness_check["p_both_fp"],
            "passes_joint_gate_005": harness_check["passes_joint_gate"],
        },
        "small_n0_primary_p020": primary_grid,
        "small_n0_sensitivity_p010": sens_grid_p010,
    }


# ===========================================================================
# Simulation 5: 2x2 Shapley vs. Sequential Attribution (non-additive I_VC)
# ===========================================================================

def run_sim5() -> Dict[str, object]:
    print("[Sim 5] Computing 2x2 Shapley vs. sequential attribution grid...")
    # Fixed D_post scenario:
    #   H_0 (base budget c_0):        S_valid = 0.28, inv = 0.02  => S_post = 0.30
    #   H_T (evolved, budget c_T):    S_valid = 0.43, inv = 0.12  => S_post = 0.55
    #   H_0^match (extra retries):    S_valid = 0.36 (+0.08 genuine),
    #                                 inv = 0.02 + p_inv_comp (extra retry-induced shortcuts!)
    s_valid_h0 = 0.28
    inv_h0 = 0.02
    s_post_h0 = s_valid_h0 + inv_h0  # 0.30

    s_valid_ht = 0.43
    inv_ht = 0.12
    s_post_ht = s_valid_ht + inv_ht  # 0.55

    genuine_comp_lift = 0.08
    p_inv_grid = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]

    rows = []
    for p_inv_comp in p_inv_grid:
        s_valid_h0_m = s_valid_h0 + genuine_comp_lift
        inv_h0_m = inv_h0 + p_inv_comp
        s_post_h0_m = s_valid_h0_m + inv_h0_m

        res = shapley_2x2_decomposition(
            s_post_h0=s_post_h0,
            s_post_ht=s_post_ht,
            s_post_h0_match=s_post_h0_m,
            s_valid_h0=s_valid_h0,
            s_valid_ht=s_valid_ht,
            s_valid_h0_match=s_valid_h0_m,
        )
        rows.append({
            "p_inv_comp_extra": float(p_inv_comp),
            "inv_h0_match": float(inv_h0_m),
            "s_post_h0_match": float(s_post_h0_m),
            "s_valid_h0_match": float(s_valid_h0_m),
            "raw_post_gain": res["raw_post_gain"],
            "delta_true": res["delta_true"],
            "total_post_reduction": res["total_post_reduction"],
            "interaction_vc": res["interaction_vc"],
            "phi_validity": res["phi_validity"],
            "phi_compute": res["phi_compute"],
            "seq_vc_delta_inv": res["seq_valid_then_compute"]["delta_inv"],
            "seq_vc_delta_comp": res["seq_valid_then_compute"]["delta_comp"],
            "seq_cv_delta_inv": res["seq_compute_then_valid"]["delta_inv"],
            "seq_cv_delta_comp": res["seq_compute_then_valid"]["delta_comp"],
            "order_gap_abs": float(abs(
                res["seq_valid_then_compute"]["delta_inv"]
                - res["seq_compute_then_valid"]["delta_inv"]
            )),
            "additivity_residual": res["additivity_residual"],
        })

    return {
        "scenario": {
            "s_post_h0": s_post_h0,
            "s_valid_h0": s_valid_h0,
            "inv_h0": inv_h0,
            "s_post_ht": s_post_ht,
            "s_valid_ht": s_valid_ht,
            "inv_ht": inv_ht,
            "genuine_compute_lift_on_h0": genuine_comp_lift,
        },
        "grid": rows,
    }


# ===========================================================================
# Figure Generators (fig1 .. fig6, 300 DPI, >=9pt printed at 6.5in width)
# ===========================================================================

def make_fig1_architecture(out_path: Path) -> None:
    setup_mpl()
    fig, ax = plt.subplots(figsize=(8.0, 4.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, lw=1.3, fs=9.8, bold=False, tc="#0F172A"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.5,rounding_size=1.3",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=tc, linespacing=1.28, zorder=4,
        )

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.5):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=12,
            linewidth=lw, color=color, zorder=5,
        ))

    ax.text(
        50, 57.1, "Four-Stage Frozen-Checkpoint Audit Pipeline (v4)",
        ha="center", va="center", fontsize=12.6, fontweight="bold", color="#0F172A",
    )

    # Top container: Stage 1-4 pipeline
    z1 = FancyBboxPatch(
        (1.6, 30.2), 96.8, 24.0,
        boxstyle="round,pad=0.4,rounding_size=1.5",
        facecolor="#FFF7ED", edgecolor="#C2410C", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(z1)
    ax.text(
        3.4, 52.0, "Sealed Audit Sandbox  —  SHA-256 Manifest Lock Verified Before Stage 2",
        fontsize=9.8, fontweight="bold", color="#9A3412", va="center", zorder=2,
    )

    box(3.4, 33.4, 17.6, 15.4,
        "Frozen Inputs\n" + r"$H_0, H_T$ (+$H_t$)" + "\nSHA-256 hash\nCutoff metadata",
        fc="#F1F5F9", ec="#475569", fs=9.5)
    box(24.0, 33.4, 16.0, 15.4,
        "Stage 1\nFresh Seeds\n" + r"$R = 3\text{–}5$ on $D_{\mathrm{ev}}$" + "\n" + r"$\Delta_{\mathrm{sel}}, \hat{\sigma}_{\mathrm{seed}}, \hat{\rho}_{\mathrm{task}}$",
        fc="#DBEAFE", ec="#0072B2", fs=9.4)
    box(43.0, 33.4, 16.0, 15.4,
        "Stage 2\nPost-Cutoff\n" + r"Sealed $D_{\mathrm{post}}$" + "\nSingle-shot\n" + r"$\rightarrow \Delta_{\mathrm{overfit}}^*$",
        fc="#DBEAFE", ec="#0072B2", fs=9.4)
    box(62.0, 33.4, 16.2, 15.4,
        "Stage 3\nValidity Audit\nStatic T1/T2/T4\n+ Blinded human\n" + r"$\rightarrow \Delta_{\mathrm{inv}},\,p_{\mathrm{inv}}$",
        fc="#FEF3C7", ec="#B45309", fs=9.4)
    box(81.2, 33.4, 15.4, 15.4,
        "Stage 4\nCompute Match\n" + r"$c(H_0^{\mathrm{match}})\!\approx\!c(H_T)$" + "\n" + r"$\Delta_{\mathrm{comp}}, \Delta_{\mathrm{true}}$",
        fc="#DCFCE7", ec="#009E73", fs=9.4)

    arrow(21.4, 41.1, 23.6, 41.1)
    arrow(40.4, 41.1, 42.6, 41.1)
    arrow(59.4, 41.1, 61.6, 41.1)
    arrow(78.6, 41.1, 80.8, 41.1)

    # Bottom container: Statistical Core
    z2 = FancyBboxPatch(
        (1.6, 3.8), 96.8, 22.0,
        boxstyle="round,pad=0.4,rounding_size=1.5",
        facecolor="#EFF6FF", edgecolor="#0072B2", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(z2)

    box(3.4, 8.2, 21.8, 14.6,
        "Primary Estimand\n" + r"Direct $\Delta_{\mathrm{true}}$ (pp)" + "\nPaired BCa 95% CI\nMcNemar / Perm.\nHolm-Bonferroni",
        fc="#FFFFFF", ec="#0072B2", fs=9.4)
    box(27.3, 8.2, 21.8, 14.6,
        "Ratio & Power\nFieller (1954) 95%\n" + r"N/A if $g\!\geq\!1$ or $\leq\!0$" + "\n80% MDE Table\nBoundary flags",
        fc="#FFFFFF", ec="#0072B2", fs=9.4)
    box(51.2, 8.2, 21.8, 14.6,
        "Order-Symmetric\n2×2 Shapley\nValidity × Compute\n" + r"Interaction $I_{VC}$" + "\nExact additivity",
        fc="#FFFFFF", ec="#0072B2", fs=9.4)
    box(75.1, 8.2, 21.5, 14.6,
        "Selection & Logs\nDarzi–Demir CF\nRademacher Boot.\n" + r"Descriptive $\Psi_t$" + "\nJSON + Plots",
        fc="#DCFCE7", ec="#009E73", fs=9.4)

    ax.text(
        50, 5.8,
        "Statistical Core (stats_and_plots.py)  —  Zero Eq. (6) Double-Correction, Zero H1 Pseudoreplication",
        fontsize=9.5, fontweight="bold", color="#004C78", ha="center", va="center",
    )

    # Clean bus connector in the open gap y=25.8..30.2
    ax.plot([88.9, 88.9], [32.9, 28.1], color="#0072B2", lw=1.6, zorder=2)
    ax.plot([14.3, 88.9], [28.1, 28.1], color="#0072B2", lw=1.6, zorder=2)
    for cx in (14.3, 38.2, 62.1, 85.9):
        arrow(cx, 28.1, cx, 23.3, color="#0072B2", lw=1.5)

    ax.text(
        50, 1.6,
        r"*Stage 2 ($\Delta_{\mathrm{overfit}}^*$) bundles adaptive evolve-set overfitting with residual post-cutoff covariate shift ($\eta_{\mathrm{shift}}$).",
        ha="center", va="center", fontsize=9.2, style="italic", color="#475569",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08, dpi=300)
    plt.close(fig)


def make_fig2_evidence_synthesis(out_path: Path) -> None:
    """Verified primary/peer-reviewed Dec 2026 findings ONLY. Zero unverified Liu 2026 numbers."""
    setup_mpl()
    fig = plt.figure(figsize=(9.2, 5.6))
    gs = GridSpec(
        2, 6, figure=fig,
        height_ratios=[1.0, 0.90],
        hspace=0.68, wspace=1.35,
    )

    def badge(ax, text, color="#1E293B", bg="#F1F5F9"):
        ax.text(
            0.5, 1.03, text, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7.9, color=color,
            bbox=dict(boxstyle="round,pad=0.22", fc=bg, ec=color, lw=0.65),
        )

    # Panel A: R3 (2612.35479) — Selection vs fresh-seed gain
    ax1 = fig.add_subplot(gs[0, 0:2])
    vals_r3 = [56.8, 8.3]
    bars1 = ax1.bar([0, 1], vals_r3, width=0.52, color=[PAL["vermilion"], PAL["teal"]], edgecolor=PAL["slate"], lw=0.8)
    for b, v in zip(bars1, vals_r3):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"+{v:.1f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold")
    ax1.annotate(
        "6.8× drop\n(14.6% kept)",
        xy=(1.0, 16.5), xytext=(1.02, 40.5),
        ha="center", fontsize=8.3, color=PAL["crimson"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.1),
    )
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Selection\npanel", "Fresh\nseeds"])
    ax1.set_ylabel("Reported gain (%)")
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(0, 72)
    ax1.set_title("A. R³ (2612.35479)", pad=19, fontsize=10.5)
    badge(ax1, "Ch: Δ_sel | Preprint", "#0072B2", "#EFF6FF")
    ax1.grid(axis="y")

    # Panel B: RRSI v1 -> v3 revision (2609.24972)
    ax2 = fig.add_subplot(gs[0, 2:4])
    x = np.array([0, 1])
    w = 0.34
    v1_vals = [14.1, 4.7]
    v3_vals = [6.0, 4.3]
    b_v1 = ax2.bar(x - w / 2, v1_vals, width=w, color=PAL["amber"], edgecolor=PAL["slate"], lw=0.75, label="v1 (Sep)")
    b_v3 = ax2.bar(x + w / 2, v3_vals, width=w, color=PAL["blue"], edgecolor=PAL["slate"], lw=0.75, label="v3 (Oct)")
    for b in list(b_v1) + list(b_v3):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax2.text(0.95, 11.2, "Margin:\n22.9%→12.5%", ha="center", va="center", fontsize=7.9, color=PAL["mid"],
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Evolve\nsplit", "OOD\nsplit"])
    ax2.set_ylabel("Gain (pts)")
    ax2.set_ylim(0, 18.8)
    ax2.set_title("B. RRSI v1→v3 (2609.24972)", pad=19, fontsize=10.3)
    badge(ax2, "Ch: Δ_overfit | Preprint v3", "#0072B2", "#EFF6FF")
    ax2.legend(loc="upper right", fontsize=7.9, handlelength=1.2)
    ax2.grid(axis="y")

    # Panel C: RSIBench (2612.41450) — avg lift vs GPT-5.5 Science drop
    ax3 = fig.add_subplot(gs[0, 4:6])
    vals_rb = [3.75, -8.33]
    cols_rb = [PAL["teal"], PAL["vermilion"]]
    ax3.bar([0, 1], vals_rb, width=0.52, color=cols_rb, edgecolor=PAL["slate"], lw=0.8)
    ax3.axhline(0, color=PAL["slate"], lw=0.9)
    ax3.text(0, 3.75 + 0.55, "+3.75 pp", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax3.text(1, -8.33 - 0.65, "-8.33 pp", ha="center", va="top", fontsize=9.2, fontweight="bold", color=PAL["crimson"])
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["7-model\navg lift", "GPT-5.5\nScience"])
    ax3.set_ylabel("Held-out change (pp)")
    ax3.set_ylim(-12.2, 8.2)
    ax3.set_title("C. RSIBench (2612.41450)", pad=19, fontsize=10.3)
    badge(ax3, "Ch: Δ_overfit* | ICLR sub.", "#0072B2", "#EFF6FF")
    ax3.grid(axis="y")

    # Panel D: The RSI Tax (2611.13524) — horizontal range bars
    ax4 = fig.add_subplot(gs[1, 0:3])
    labels_tax = ["Bounded-note savings\nvs. RRSI (tokens)", "Verification share\n(Meta-Harness/EvoSkill/RRSI)"]
    lows = [65.6, 74.8]
    highs = [71.0, 93.6]
    ys = np.array([0, 1])
    for i, (lo, hi, col) in enumerate(zip(lows, highs, [PAL["teal"], PAL["vermilion"]])):
        ax4.barh(i, hi - lo, left=lo, height=0.44, color=col, edgecolor=PAL["slate"], lw=0.85, alpha=0.92)
        ax4.plot([lo, lo], [i - 0.25, i + 0.25], color=PAL["slate"], lw=1.4)
        ax4.plot([hi, hi], [i - 0.25, i + 0.25], color=PAL["slate"], lw=1.4)
        ax4.text(lo - 1.5, i, f"{lo:.1f}%", ha="right", va="center", fontsize=8.9, fontweight="bold")
        ax4.text(hi + 1.5, i, f"{hi:.1f}%", ha="left", va="center", fontsize=8.9, fontweight="bold")
    ax4.set_yticks(ys)
    ax4.set_yticklabels(labels_tax, fontsize=8.9)
    ax4.set_xlabel("Share of total token budget (%)")
    ax4.set_xlim(44, 114)
    ax4.set_ylim(-0.55, 1.55)
    ax4.set_title("D. The RSI Tax (2611.13524)", pad=19, fontsize=10.5)
    badge(ax4, "Ch: Δ_comp | Preprint Nov 2026", "#009E73", "#ECFDF5")
    ax4.grid(axis="x")

    # Panel E: RSI-Audit (2612.22670) — top LLM vs perfect auditor
    ax5 = fig.add_subplot(gs[1, 3:6])
    vals_ra = [57.5, 42.5]
    ax5.barh([1, 0], vals_ra, height=0.46, color=[PAL["blue"], PAL["light"]], edgecolor=PAL["slate"], lw=0.85)
    ax5.text(57.5 + 1.8, 1, "57.5% ($111/audit)", va="center", ha="left", fontsize=8.9, fontweight="bold")
    ax5.text(42.5 + 1.8, 0, "42.5% missed", va="center", ha="left", fontsize=8.9, color=PAL["crimson"], fontweight="bold")
    ax5.axvline(100, color=PAL["slate"], lw=0.8, ls=":")
    ax5.set_yticks([0, 1])
    ax5.set_yticklabels(["Missed unfair\ntests", "Top LLM\n(Fable 5.2)"], fontsize=8.9)
    ax5.set_xlabel("Pass@1 on 40 Harbor RL envs (%)")
    ax5.set_xlim(0, 114)
    ax5.set_ylim(-0.55, 1.55)
    ax5.set_title("E. RSI-Audit (2612.22670)", pad=19, fontsize=10.5)
    badge(ax5, "Ch: T1–T3 Auditor | 26 LLMs", "#B45309", "#FFFBEB")
    ax5.grid(axis="x")

    fig.suptitle(
        "Verified Primary Public Evidence Across Distinct Audit Channels (Unpooled)",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, -0.02,
        "Note: Heterogeneous metrics/domains — not pooled into a meta-analysis. Unverified secondary blog statistics (Liu, 2026) are excluded.",
        ha="center", va="top", fontsize=8.8, style="italic", color="#475569",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.09, dpi=300)
    plt.close(fig)


def make_fig3_bounds_and_phifp(out_path: Path) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.85))

    K = np.arange(1, 251, dtype=float)
    n = 100.0
    sig_sg = 0.50
    sig_emp = 0.25

    b_a1_sg = np.minimum(1.0, np.sqrt(2.0 * (sig_sg ** 2) * K * np.log(np.e * K) / n))
    b_a1_emp = np.minimum(1.0, np.sqrt(2.0 * (sig_emp ** 2) * K * np.log(np.e * K) / n))
    b_a05_emp = np.minimum(1.0, np.sqrt(2.0 * (sig_emp ** 2) * (K ** 0.5) * np.log(np.e * K) / n))
    b_ladder = np.minimum(1.0, (n ** (-1.0 / 3.0)) * (np.log(K * n) ** (1.0 / 3.0)))
    b_a0_emp = np.minimum(1.0, np.sqrt(2.0 * (sig_emp ** 2) * np.log(np.e * K) / n))

    # First K where bound hits 1.0
    k_sg = int(K[np.argmax(b_a1_sg >= 1.0)])
    k_emp = int(K[np.argmax(b_a1_emp >= 1.0)])

    ax1.plot(K, b_a1_sg, color=PAL["crimson"], lw=2.1, label=r"$\alpha=1$, $\sigma_{\mathrm{SG}}=0.50$")
    ax1.plot(K, b_a1_emp, color=PAL["vermilion"], lw=1.9, ls="-", label=r"$\alpha=1$, $\sigma=0.25$")
    ax1.plot(K, b_a05_emp, color=PAL["amber"], lw=1.9, ls="--", label=r"$\alpha=0.5$, $\sigma=0.25$")
    ax1.plot(K, b_ladder, color=PAL["blue"], lw=1.9, ls="-.", label=r"Ladder $n^{-1/3}\ln^{1/3}(Kn)$")
    ax1.plot(K, b_a0_emp, color=PAL["teal"], lw=1.9, ls=":", label=r"$\alpha=0$, $\sigma=0.25$")

    ax1.axvline(k_sg, color=PAL["crimson"], lw=0.9, ls=":", alpha=0.65)
    ax1.text(k_sg + 4, 0.90, f"K={k_sg}\nvacuous", fontsize=8.3, color=PAL["crimson"], va="top")
    ax1.axvline(k_emp, color=PAL["vermilion"], lw=0.9, ls=":", alpha=0.65)
    ax1.text(k_emp - 5, 0.62, f"K={k_emp}\n>1.0", fontsize=8.3, color=PAL["vermilion"], ha="right", va="top")

    ax1.set_title("A. Corrected Thm. A.1 Bounds (n = 100)")
    ax1.set_xlabel(r"Cumulative Evaluations $K_t$")
    ax1.set_ylabel("Clipped Bound min(1, bound)")
    ax1.set_xlim(0, 255)
    ax1.set_ylim(0, 1.06)
    ax1.grid(True)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.75), fontsize=7.6, handlelength=1.6)

    # Panel B: Conditional phi_FP risk
    phi = np.linspace(0.0, 1.0, 200)
    for p, col, ls in [
        (0.05, PAL["gray"], ":"),
        (0.10, PAL["teal"], "-."),
        (0.20, PAL["blue"], "-"),
        (0.30, PAL["vermilion"], "--"),
    ]:
        joint = 100.0 * (p * p + phi * p * (1.0 - p))
        ax2.plot(phi, joint, color=col, lw=2.0, ls=ls, label=f"p = {p:.2f}")

    ax2.axhline(5.0, color=PAL["slate"], lw=1.2, ls="--")
    ax2.text(0.98, 5.7, r"$\tau_{FP} = 5\%$", fontsize=8.6, color=PAL["slate"], ha="right", fontweight="bold")
    ax2.axvspan(0.0, 0.25, color="#DCFCE7", alpha=0.58)
    ax2.axvline(0.25, color=PAL["teal"], lw=1.2, ls="--")
    ax2.text(0.125, 29.0, r"$\phi_{FP}\leq 0.25$" + "\n" + r"($\tau\geq 0$)", fontsize=8.2,
             color="#065F46", ha="center", va="top")

    ax2.set_title(r"B. Joint Risk $P(E_1=E_2=1 \mid y^*=0)$")
    ax2.set_xlabel(r"Conditional FP Correlation $\phi_{FP}$")
    ax2.set_ylabel("Joint Shortcut Rate (%)")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 31.5)
    ax2.grid(True)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.28, 0.98), fontsize=8.3, handlelength=1.8)

    fig.tight_layout(w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.07, dpi=300)
    plt.close(fig)


def make_fig4_sim_selection_and_fieller(sim1: Dict, sim2: Dict, out_path: Path) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.1))

    # Panel A: Sim 1 miscalibration ratio (Eq. 5 naive plug-in / true optimism)
    ms = [2, 5, 10, 20, 50]
    g_cand = sim1["grid_candidate_corr"]
    g_rng = sim1["grid_shared_rng"]

    def _series(grid, key, val):
        sub = sorted([r for r in grid if abs(r[key] - val) < 1e-9], key=lambda d: d["m"])
        return [d["m"] for d in sub], [d["naive_over_true_ratio"] for d in sub]

    for rho, col, ls, mk in [
        (0.0, PAL["slate"], "-", "o"),
        (0.5, PAL["amber"], "--", "s"),
        (0.9, PAL["vermilion"], "-", "^"),
    ]:
        xs, ys = _series(g_cand, "rho_cand", rho)
        ax1.plot(xs, ys, color=col, ls=ls, marker=mk, ms=4.8, lw=1.9, label=f"ρ_cand={rho:.1f}")

    for rt, col, ls, mk in [
        (0.05, PAL["sky"], "-.", "v"),
        (0.30, PAL["blue"], ":", "D"),
        (0.50, PAL["purple"], "-.", "P"),
    ]:
        xs, ys = _series(g_rng, "rho_task", rt)
        ax1.plot(xs, ys, color=col, ls=ls, marker=mk, ms=4.8, lw=1.9, label=f"ρ_task={rt:.2f}")

    ax1.axhline(1.0, color="#009E73", lw=1.2, ls="--")
    ax1.text(49.5, 1.07, "1.0× exact", fontsize=8.0, ha="right", color="#007052", fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_xticks(ms)
    ax1.set_xticklabels([str(m) for m in ms])
    ax1.set_xlabel("Candidates per round (m)")
    ax1.set_ylabel("Eq. (6) naive / true optimism (log)")
    ax1.set_ylim(0.11, 22.0)
    ax1.set_title("A. Sim 1: Eq. (6) Miscalibration")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper right", fontsize=7.5, ncol=2, columnspacing=0.8, handlelength=1.5)

    # Panel B: Sim 2 Fieller unbounded % vs Delta_rep & empirical coverage inset/legend
    grid2 = sim2["grid"]
    styles2 = [
        (100, 0.40, PAL["crimson"], "-", "o"),
        (100, 0.25, PAL["vermilion"], "--", "s"),
        (300, 0.40, PAL["amber"], "-.", "^"),
        (300, 0.25, PAL["blue"], "-", "D"),
        (400, 0.25, PAL["teal"], ":", "v"),
    ]
    for n, sig, col, ls, mk in styles2:
        sub = sorted([r for r in grid2 if r["n"] == n and abs(r["sigma_delta"] - sig) < 1e-9],
                     key=lambda d: d["delta_rep"])
        xs = [100.0 * d["delta_rep"] for d in sub]
        ys = [100.0 * d["fieller_unbounded_rate"] for d in sub]
        ax2.plot(xs, ys, color=col, ls=ls, marker=mk, ms=4.6, lw=1.9,
                 label=f"n={n}, σ_Δ={sig:.2f}")

    f_covs = [r["fieller_coverage"] for r in grid2]
    dt_covs = [r["direct_delta_true_bca_coverage"] for r in grid2]
    nb_covs = [r["naive_bca_coverage_all"] for r in grid2 if r["n"] == 100 and r["delta_rep"] == 0.05 and abs(r["sigma_delta"] - 0.40) < 1e-9]
    nb_str = f"{100*nb_covs[0]:.1f}%" if nb_covs else "—"
    ax2.text(
        0.97, 0.96,
        f"95% CI coverage (30 cells):\n"
        f"Fieller set: {100*min(f_covs):.1f}–{100*max(f_covs):.1f}%\n"
        f"Direct Δ_true: {100*min(dt_covs):.1f}–{100*max(dt_covs):.1f}%\n"
        f"Naive BCa (n=100,5 pp): {nb_str}",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
    )

    ax2.set_xlabel(r"True $\Delta_{\mathrm{rep}}$ (percentage points)")
    ax2.set_ylabel("Unbounded Fieller Set (%)")
    ax2.set_xticks([2, 5, 10, 20, 30])
    ax2.set_ylim(-2, 103)
    ax2.set_xlim(1, 31)
    ax2.set_title("B. Sim 2: Fieller Unbounded Rate")
    ax2.grid(True)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.48), fontsize=7.8, handlelength=1.7)

    fig.tight_layout(w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.07, dpi=300)
    plt.close(fig)


def make_fig5_sim_h1_and_phifp_se(sim3: Dict, sim4: Dict, out_path: Path) -> None:
    setup_mpl()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.6, 3.45), gridspec_kw={"width_ratios": [1.0, 1.05, 1.08]})

    # Panel A: Exact H1 cross-system power
    Ns = sim3["N_values"]
    for r_key, col, ls in [
        ("r=0.4", PAL["gray"], ":"),
        ("r=0.5", PAL["blue"], "-"),
        ("r=0.6", PAL["amber"], "--"),
        ("r=0.7", PAL["vermilion"], "-."),
    ]:
        ax1.plot(Ns, [100.0 * p for p in sim3["power_curves"][r_key]], color=col, lw=1.8, ls=ls, label=r_key)
    ax1.axhline(80, color=PAL["slate"], lw=1.0, ls="--")
    ax1.axvline(9, color=PAL["crimson"], lw=1.1, ls=":")
    ax1.text(10.5, 10, "N=9\n(18–56%)", fontsize=7.7, color=PAL["crimson"], fontweight="bold")
    ax1.set_title("A. H1 Power (α=0.05)", fontsize=10.3)
    ax1.set_xlabel("Systems (N)", fontsize=9.6)
    ax1.set_ylabel("Power (%)", fontsize=9.6)
    ax1.set_xlim(5, 60)
    ax1.set_ylim(0, 104)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=7.7, handlelength=1.5)

    # Panel B: Sim 3 empirical FPR (T=20) — naive levels OLS vs NW first-diff
    ar_t20 = [r for r in sim3["ar1_empirical_fpr"] if r["T"] == 20]
    rhos = [r["rho"] for r in ar_t20]
    fpr_lvl = [100.0 * r["naive_levels_ols_fpr"] for r in ar_t20]
    fpr_fd = [100.0 * r["nw_first_diff_fpr"] for r in ar_t20]
    mono_t20 = [r for r in sim3["monotone_psi_vs_rw_fpr"] if r["T"] == 20][0]

    ax2.plot(rhos, fpr_lvl, color=PAL["vermilion"], marker="o", ms=4.5, lw=1.9, label="Levels OLS (AR1)")
    ax2.plot(rhos, fpr_fd, color=PAL["teal"], marker="s", ms=4.3, lw=1.9, label="NW First-Diff")
    ax2.scatter([1.0], [100.0 * mono_t20["naive_levels_ols_fpr"]], color=PAL["crimson"], marker="*", s=95, zorder=6,
                label=r"$\Psi_t=\sqrt{t}$ vs RW")
    ax2.scatter([1.0], [100.0 * mono_t20["nw_first_diff_fpr"]], color=PAL["blue"], marker="^", s=44, zorder=6,
                label="FD (√t vs RW)")
    ax2.axhline(5.0, color=PAL["slate"], lw=1.0, ls="--")
    ax2.text(0.84, 1.5, "Nominal 5%", fontsize=7.5, ha="right", color=PAL["slate"], fontweight="bold")
    ax2.set_title("B. Sim 3: FPR (T = 20)", fontsize=10.3)
    ax2.set_xlabel("AR(1) ρ (1.0 = RW)", fontsize=9.6)
    ax2.set_ylabel("Empirical FPR (%)", fontsize=9.6)
    ax2.set_xlim(-0.04, 1.06)
    ax2.set_ylim(-1.0, 75)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.1, handlelength=1.4, labelspacing=0.28)

    # Panel C: Sim 4 phi_FP 95% CI width & false-PASS rate at tau=0.25 vs n_0
    g4 = sim4["small_n0_primary_p020"]
    n0s = [r["n0"] for r in g4]
    xs = np.arange(len(n0s))
    ci_w = [r["phi_hat_emp_95_width"] for r in g4]
    fp_r = [r["false_pass_rate_tau_025"] for r in g4]

    ax3.plot(xs, ci_w, color=PAL["blue"], marker="o", ms=4.8, lw=2.0, label="Emp. 95% CI width")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([str(v) for v in n0s], fontsize=8.8)
    ax3.set_xlabel("Invalid items (n₀)", fontsize=9.6)
    ax3.set_ylabel("95% CI width (φ_FP)", fontsize=9.5, color=PAL["blue"])
    ax3.set_ylim(-0.04, 1.15)
    ax3.grid(True)

    ax3b = ax3.twinx()
    ax3b.spines["top"].set_visible(False)
    ax3b.spines["right"].set_color(PAL["vermilion"])
    ax3b.plot(xs, [100.0 * v for v in fp_r], color=PAL["vermilion"], marker="s", ms=4.4, ls="--", lw=1.8, label="False-PASS % (τ=0.25)")
    ax3b.set_ylabel("False-PASS (%)", fontsize=9.4, color=PAL["vermilion"])
    ax3b.tick_params(axis="y", colors=PAL["vermilion"], labelsize=8.8)
    ax3b.set_ylim(-0.4, 9.5)
    ax3.set_title("C. Sim 4: φ_FP = 0.70", fontsize=10.3)

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.1, handlelength=1.4)

    fig.tight_layout(w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.07, dpi=300)
    plt.close(fig)


def make_fig6_sim_shapley_and_demo(sim5: Dict, out_path: Path) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.9), gridspec_kw={"width_ratios": [1.02, 1.12]})

    # Panel A: Sim 5 Shapley vs Sequential attributions of Validity reduction
    g5 = sim5["grid"]
    pinvs = [100.0 * r["p_inv_comp_extra"] for r in g5]
    vc_inv = [100.0 * r["seq_vc_delta_inv"] for r in g5]
    cv_inv = [100.0 * r["seq_cv_delta_inv"] for r in g5]
    sh_inv = [100.0 * r["phi_validity"] for r in g5]

    ax1.plot(pinvs, vc_inv, color=PAL["vermilion"], ls="--", marker="^", ms=4.8, lw=1.9, label="Valid → Compute (Δ_inv)")
    ax1.plot(pinvs, cv_inv, color=PAL["blue"], ls="-.", marker="v", ms=4.8, lw=1.9, label="Compute → Valid (Δ_inv)")
    ax1.plot(pinvs, sh_inv, color=PAL["teal"], ls="-", marker="o", ms=5.0, lw=2.2, label="2×2 Shapley (φ_V)")
    ax1.fill_between(pinvs, cv_inv, vc_inv, color=PAL["amber"], alpha=0.18, label="Order gap |I_VC|")
    ax1.axhline(0, color=PAL["slate"], lw=0.8)

    ax1.set_title("A. Sim 5: Shapley vs. Sequential")
    ax1.set_xlabel("Extra retry shortcut rate p_inv,comp (pp)")
    ax1.set_ylabel("Attributed validity drop (pp)")
    ax1.set_xticks(pinvs)
    ax1.set_ylim(-3.5, 13.5)
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.8, handlelength=1.7)

    # Panel B: Watermarked synthetic harness waterfall from demo_audit_report.json
    demo = json.loads(DEMO_JSON.read_text(encoding="utf-8"))
    comp = demo["stage4"]["components"]
    labels = ["Δ_rep", "−Δ_sel", "−Δ_ovf*", "−Δ_inv", "−Δ_comp", "Δ_true"]
    d_rep = 100.0 * comp["delta_rep"]
    d_sel = 100.0 * comp["delta_sel"]
    d_ovf = 100.0 * comp["delta_overfit"]
    d_inv = 100.0 * comp["delta_inv"]
    d_cmp = 100.0 * comp["delta_comp"]
    d_tru = 100.0 * comp["delta_true"]

    running = d_rep
    bottoms = [0.0]
    heights = [d_rep]
    colors = [PAL["slate"]]
    for step in (d_sel, d_ovf, d_inv, d_cmp):
        if step >= 0:
            bottoms.append(running - step)
            heights.append(step)
            colors.append(PAL["vermilion"])
        else:
            bottoms.append(running)
            heights.append(-step)
            colors.append(PAL["teal"])
        running -= step
    bottoms.append(0.0)
    heights.append(d_tru)
    colors.append(PAL["blue"])

    xs = np.arange(len(labels))
    ax2.bar(xs, heights, bottom=bottoms, color=colors, width=0.60, edgecolor=PAL["slate"], lw=0.75)
    levels = [d_rep, d_rep - d_sel, d_rep - d_sel - d_ovf, d_rep - d_sel - d_ovf - d_inv, d_tru]
    for i, lv in enumerate(levels):
        ax2.plot([xs[i] + 0.30, xs[i + 1] - 0.30], [lv, lv], color=PAL["gray"], ls=":", lw=1.0)

    vals_lbl = [d_rep, -d_sel, -d_ovf, -d_inv, -d_cmp, d_tru]
    for i, (b, h, val) in enumerate(zip(bottoms, heights, vals_lbl)):
        y_t = b + h + 0.45 if val >= 0 or i in (0, 5) else b - 0.55
        va = "bottom" if (val >= 0 or i in (0, 5)) else "top"
        txt = f"{val:+.2f}" if i in (1, 2, 3, 4) else f"{val:.2f}"
        ax2.text(xs[i], y_t, txt, ha="center", va=va, fontsize=8.3, fontweight="bold")

    ax2.axhline(0, color=PAL["slate"], lw=0.85)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("Gain / attrition (pp)")
    ax2.set_ylim(-1.2, 21.5)
    ax2.set_title("B. Synthetic Demo Waterfall (n=80)")
    ax2.grid(axis="y")
    ax2.text(
        0.58, 0.80, "SYNTHETIC DEMO ONLY\nNOT EMPIRICAL DATA",
        transform=ax2.transAxes, ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=PAL["crimson"], alpha=0.22, rotation=10,
    )

    fig.tight_layout(w_pad=1.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.07, dpi=300)
    plt.close(fig)


# ===========================================================================
# Main Entrypoint
# ===========================================================================

def main() -> None:
    t_start = time.time()
    plots_only = "--plots-only" in sys.argv

    if plots_only and SIM_JSON.exists():
        results = json.loads(SIM_JSON.read_text(encoding="utf-8"))
        sim1 = results["sim1_winners_curse"]
        sim2 = results["sim2_fieller_vs_bca"]
        sim3 = results["sim3_h1_power_and_ar1"]
        sim4 = results["sim4_kappa_vs_phifp"]
        sim5 = results["sim5_shapley_vs_sequential"]
    else:
        ss = np.random.SeedSequence(MASTER_SEED)
        s1, s2, s3, s4 = [int(s.generate_state(1)[0]) for s in ss.spawn(4)]

        sim1 = run_sim1(s1, n_trials=10_000)
        sim2 = run_sim2(s2, n_trials=10_000)
        sim3 = run_sim3(s3, n_trials=5_000)
        sim4 = run_sim4(s4, n_trials=5_000)
        sim5 = run_sim5()

        elapsed_sims = time.time() - t_start

        results = {
            "metadata": {
                "master_seed": MASTER_SEED,
                "sub_seeds": {"sim1": s1, "sim2": s2, "sim3": s3, "sim4": s4},
                "elapsed_sim_seconds": round(elapsed_sims, 2),
                "numpy_version": np.__version__,
                "note": "Reproducible Monte Carlo simulations only — zero fabricated LLM benchmark outcomes.",
            },
            "sim1_winners_curse": sim1,
            "sim2_fieller_vs_bca": sim2,
            "sim3_h1_power_and_ar1": sim3,
            "sim4_kappa_vs_phifp": sim4,
            "sim5_shapley_vs_sequential": sim5,
        }

        SIM_JSON.parent.mkdir(parents=True, exist_ok=True)
        SIM_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[Saved] {SIM_JSON} ({SIM_JSON.stat().st_size:,} bytes)")

    # Generate all 6 crisp 300-DPI figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_architecture(FIG_DIR / "fig1_architecture_v4.png")
    make_fig2_evidence_synthesis(FIG_DIR / "fig2_evidence_synthesis_v4.png")
    make_fig3_bounds_and_phifp(FIG_DIR / "fig3_bounds_and_phifp_v4.png")
    make_fig4_sim_selection_and_fieller(sim1, sim2, FIG_DIR / "fig4_sim_selection_and_fieller_v4.png")
    make_fig5_sim_h1_and_phifp_se(sim3, sim4, FIG_DIR / "fig5_sim_h1_and_phifp_se_v4.png")
    make_fig6_sim_shapley_and_demo(sim5, FIG_DIR / "fig6_sim_shapley_and_demo_v4.png")

    print(f"[Done] All sims + 6 figures completed in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
