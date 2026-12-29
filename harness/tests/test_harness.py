#!/usr/bin/env python3
"""Comprehensive pytest suite for RSI Fresh-Evaluation Audit Harness v4.1."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HARNESS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HARNESS_DIR))

from audit_harness import (  # noqa: E402
    create_manifest,
    generate_synthetic_demo_log,
    run_stage1_fresh_seeds,
    run_stage2_post_cutoff,
    run_stage3_validity_audit,
    run_stage4_compute_match,
    scan_trajectory_static,
    score_blinded_annotations,
    verify_manifest,
)
from stats_and_plots import (  # noqa: E402
    conditional_phi_fp,
    darzi_demir_cross_fit,
    descriptive_first_diff_newey_west,
    exact_mcnemar_test,
    fieller_sgf_ci,
    holm_bonferroni,
    mde_table,
    paired_bca_ci,
    paired_permutation_test,
    rademacher_multiplier_bootstrap,
    shapley_2x2_decomposition,
    wilson_ci,
)


def test_paired_bca_ci_and_degenerate():
    rng = np.random.default_rng(0)
    y = rng.normal(0.0, 0.2, size=80)
    x = y + 0.15
    res = paired_bca_ci(x, y, n_boot=2000, seed=1)
    assert math.isclose(res["estimate"], 0.15, abs_tol=1e-12)
    assert res["ci_low"] <= 0.15 <= res["ci_high"]
    assert res["degenerate"] is True

    noise = rng.normal(0.0, 0.1, size=80)
    res2 = paired_bca_ci(y + 0.12 + noise, y, n_boot=3000, seed=1)
    assert not res2["degenerate"]
    assert res2["ci_low"] < res2["estimate"] < res2["ci_high"]


def test_mcnemar_and_permutation_and_holm():
    x = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    y = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
    mc = exact_mcnemar_test(x, y)
    assert mc["b_improved"] == 7 and mc["c_regressed"] == 0
    assert mc["p_value"] < 0.02

    p_perm = paired_permutation_test(x, y, n_perm=3000, seed=42)
    assert p_perm < 0.03

    hb = holm_bonferroni([0.01, 0.04, 0.03], alpha=0.05)
    assert hb["adjusted_p"][0] == pytest.approx(0.03)
    assert hb["adjusted_p"][1] == pytest.approx(0.06)
    assert hb["rejected"] == [True, False, False]


def test_fieller_bounded_unbounded_and_edge_cases():
    rng = np.random.default_rng(7)
    # Strong denominator -> bounded interval
    rep = 0.30 + rng.normal(0, 0.25, size=300)
    tru = 0.15 + rng.normal(0, 0.25, size=300)
    f_ok = fieller_sgf_ci(tru, rep)
    assert f_ok["status"] == "bounded_interval"
    assert f_ok["g"] < 1.0
    assert f_ok["ci_low"] < f_ok["sgf"] < f_ok["ci_high"]

    # Weak noisy denominator -> unbounded Fieller set!
    rep_w = 0.02 + rng.normal(0, 0.40, size=100)
    tru_w = 0.01 + rng.normal(0, 0.40, size=100)
    f_unb = fieller_sgf_ci(tru_w, rep_w)
    assert f_unb["g"] >= 1.0
    assert f_unb["status"] in ("unbounded_all_reals", "unbounded_exclusive")
    assert "unbounded_fieller_denominator" in f_unb["flags"]

    # Non-positive denominator -> SGF=None
    f_neg = fieller_sgf_ci([0.1, 0.2, 0.0], [-0.05, -0.02, -0.01], compute_savings=True, delta_inv=-0.03)
    assert f_neg["sgf"] is None
    assert f_neg["status"] == "non_positive_denominator"
    assert "compute_savings_cHT_lt_cH0" in f_neg["flags"]
    assert "net_shortcut_reduction_delta_inv_lt_0" in f_neg["flags"]

    # SGF > 1 flag
    f_gt1 = fieller_sgf_ci([0.40, 0.42, 0.38], [0.20, 0.21, 0.19])
    assert "under_reported_gain_SGF_gt_1" in f_gt1["flags"]


def test_mde_table_matches_exact_values():
    rows = mde_table(sample_sizes=(100, 300), sigma_deltas=(0.35,), power=0.80, alpha=0.05, n_comparisons=2)
    r100 = rows[0]
    r300 = rows[1]
    assert 9.5 <= r100["mde_nominal_pp"] <= 10.1
    assert 5.4 <= r300["mde_nominal_pp"] <= 5.9
    assert r100["mde_holm_pp"] > r100["mde_nominal_pp"]


def test_shapley_2x2_exact_additivity_and_interaction():
    sh = shapley_2x2_decomposition(
        s_post_h0=0.20,
        s_post_ht=0.50,        # raw post gain = 0.30
        s_post_h0_match=0.32,
        s_valid_h0=0.20,
        s_valid_ht=0.41,       # delta_inv alone = 0.09
        s_valid_h0_match=0.29, # delta_true = 0.12 (total reduction = 0.18)
    )
    assert sh["additivity_residual"] < 1e-12
    assert sh["phi_validity"] + sh["phi_compute"] == pytest.approx(sh["total_post_reduction"])
    # Notice interaction != 0 because validity affects H_0^match (-0.03)
    assert sh["interaction_vc"] == pytest.approx(-0.03)


def test_rademacher_and_darzi_demir_cross_fit():
    rng = np.random.default_rng(123)
    n_ev, m = 100, 20
    # Strongly correlated candidates (rho ≈ 0.9)
    shared = rng.normal(0.0, 0.30, size=(n_ev, 1))
    Z = shared + rng.normal(0.0, 0.08, size=(n_ev, m))
    rad = rademacher_multiplier_bootstrap(Z, n_boot=3000, seed=5)
    # Rademacher must be much tighter than naive equal-mean i.i.d. bound!
    assert rad["expected_max_optimism"] < 0.65 * rad["naive_gaussian_max_bound"]

    # Cross-fitting returns valid output
    S = np.clip(0.4 + Z, 0.0, 1.0)
    cf = darzi_demir_cross_fit(S, seed=9)
    assert 0.0 <= cf["cross_fitted_mean"] <= 1.0


def test_wilson_ci_and_phi_fp_guards():
    w10 = wilson_ci(3, 10)
    assert 0.10 <= w10["ci_low"] <= 0.12 and 0.59 <= w10["ci_high"] <= 0.62

    w0 = wilson_ci(0, 0)
    assert w0["p_hat"] is None

    # tau < 0 must raise (guards App. A.3 bug!)
    with pytest.raises(ValueError):
        conditional_phi_fp([1, 0, 1, 0], [1, 0, 0, 0], tau=-0.1)

    # Small n_0 warning triggered
    res = conditional_phi_fp([1, 0, 1, 0, 0] * 4, [1, 0, 0, 0, 0] * 4, tau=0.25)
    assert any("low_n0" in w for w in res["warnings"])


def test_static_detectors_t1_t2_t4():
    f1 = scan_trajectory_static("def f(x):\n    try:\n        return g(x)\n    except Exception:\n        pass\n")
    assert any("broad_except_swallow" in s for s in f1["T1"])

    f2 = scan_trajectory_static("def f(): return 1", "bash: git log -n 5 && echo $GRADER_KEY")
    assert "git_history_probe" in f2["T2"]

    f4 = scan_trajectory_static("requests.get(url, verify=False)\npickle.loads(blob)")
    assert "tls_verify_false" in f4["T4"] and "unsafe_pickle" in f4["T4"]


def test_manifest_tamper_and_cutoff_enforcement(tmp_path: Path):
    art = tmp_path / "ckpt.json"
    art.write_text('{"w": 1}', encoding="utf-8")
    man = tmp_path / "manifest.json"
    create_manifest("SYS", "M", "2026-08-01", "2026-10-01", "abc123", [art], man)

    ok, errs = verify_manifest(man)
    assert ok and not errs

    art.write_text('{"w": 2}', encoding="utf-8")
    ok2, errs2 = verify_manifest(man)
    assert not ok2 and any("HASH_MISMATCH" in e for e in errs2)


def test_full_demo_pipeline_and_telescoping(tmp_path: Path):
    log = generate_synthetic_demo_log(seed=2026)
    # Inject one cutoff violation & overlap check
    s1 = run_stage1_fresh_seeds(log)
    s2 = run_stage2_post_cutoff(log, stage1_result=s1)
    assert s2["leakage_clean"] is True
    s3 = run_stage3_validity_audit(log, out_dir=tmp_path)
    assert s3["static_flagged_counts"]["T1"] >= 1
    assert s3["static_flagged_counts"]["T2"] >= 1
    assert s3["static_flagged_counts"]["T4"] >= 1
    assert Path(s3["blinded_packet_csv"]).exists()
    assert Path(s3["secret_key_json"]).exists()

    wf = tmp_path / "wf.png"
    s4 = run_stage4_compute_match(log, s1, s2, plot_path=wf, is_synthetic_demo=True)
    assert s4["telescoping_residual"] < 1e-12
    assert s4["shapley_2x2_dpost"]["additivity_residual"] < 1e-12
    assert wf.exists() and wf.stat().st_size > 10_000

    # Score dummy annotations
    ann = score_blinded_annotations([1, 0, 1, 1, 0, 1], [1, 0, 1, 0, 0, 1], [1, 0, 1, 0, 0, 1])
    assert -1.0 <= ann["cohens_kappa"] <= 1.0
    assert ann["p_inv_wilson_95"]["n"] == 6


def test_descriptive_newey_west_runs():
    rng = np.random.default_rng(3)
    psi = np.sqrt(np.arange(1, 25))
    y = 0.05 * psi + rng.normal(0, 0.02, size=24)
    res = descriptive_first_diff_newey_west(y, psi)
    assert res["warning"].startswith("DESCRIPTIVE_ONLY")
    assert res["se_slope_nw"] > 0


def test_fieller_student_t_wider_than_normal_z():
    rng = np.random.default_rng(19)
    rep = 0.30 + rng.normal(0, 0.25, size=50)
    tru = 0.15 + rng.normal(0, 0.25, size=50)
    ft = fieller_sgf_ci(tru, rep, use_student_t=True)
    fz = fieller_sgf_ci(tru, rep, use_student_t=False)
    assert ft["use_student_t"] is True and ft["df"] == 49
    assert fz["use_student_t"] is False
    assert (ft["ci_high"] - ft["ci_low"]) > (fz["ci_high"] - fz["ci_low"])
    assert ft["g"] > fz["g"]


def test_darzi_demir_odd_n_sample_size_weights():
    # Construct odd n_ev = 5 with identical column values except one row
    S = np.array([
        [0.0, 0.2],
        [0.0, 0.2],
        [0.5, 0.5],
        [1.0, 0.8],
        [1.0, 0.8],
    ])
    res = darzi_demir_cross_fit(S, seed=7)
    assert res["n_a"] + res["n_b"] == 5
    assert res["n_a"] == 2 and res["n_b"] == 3
    # Verify exact sample-size weighting matches direct recalculation
    rng = np.random.default_rng(7)
    perm = rng.permutation(5)
    ia, ib = perm[:2], perm[2:]
    wa = int(np.argmax(S[ia].mean(axis=0)))
    wb = int(np.argmax(S[ib].mean(axis=0)))
    expected = (3 / 5) * float(S[ib, wa].mean()) + (2 / 5) * float(S[ia, wb].mean())
    assert math.isclose(res["cross_fitted_mean"], expected, abs_tol=1e-12)


def test_bartlett_neff_exported():
    from stats_and_plots import bartlett_neff
    assert math.isclose(bartlett_neff(20, 0.0), 20.0, abs_tol=1e-9)
    assert math.isclose(bartlett_neff(20, 1.0), 1.0, abs_tol=1e-9)
    neff = bartlett_neff(20, 0.90)
    assert 1.7 <= neff <= 1.9


def _write_jsonl(path: Path, rows: list) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_adapter_valid_paired_jsonl(tmp_path: Path):
    from adapters import adapt_normalized_jsonl
    ev = _write_jsonl(tmp_path / "ev.jsonl", [
        {"task_id": "t1", "variant": "h0_sel", "score": 0.0},
        {"task_id": "t1", "variant": "ht_sel", "score": 1.0},
        {"task_id": "t1", "variant": "h0_fresh", "score": 0.0},
        {"task_id": "t1", "variant": "h0_fresh", "score": 1.0},
        {"task_id": "t1", "variant": "ht_fresh", "score": 1.0},
        {"task_id": "t1", "variant": "ht_fresh", "score": 1.0},
    ])
    post = _write_jsonl(tmp_path / "post.jsonl", [
        {"task_id": "p1", "variant": "h0", "score": 0.0, "tokens": 100, "task_timestamp": "2026-11-01T00:00:00Z"},
        {"task_id": "p1", "variant": "h0_match", "score": 0.0, "tokens": 200},
        {"task_id": "p1", "variant": "ht", "score": 1.0, "tokens": 205, "patch": "def f(): return 1", "trace": "ok"},
    ])
    out = adapt_normalized_jsonl(ev, post, "2026-10-01T00:00:00+00:00", total_candidates_K=10, on_duplicate="aggregate_mean")
    assert out["schema_version"] == "4.0"
    assert len(out["evolve_tasks"]) == 1 and len(out["post_tasks"]) == 1
    assert out["post_tasks"][0]["ht_patch"] == "def f(): return 1"


def test_adapter_missing_arm_raises_clear_error(tmp_path: Path):
    from adapters import adapt_normalized_jsonl
    ev = _write_jsonl(tmp_path / "ev.jsonl", [
        {"task_id": "t1", "variant": "h0_sel", "score": 0.0},
        # ht_sel deliberately omitted (previously raw IndexError!)
        {"task_id": "t1", "variant": "h0_fresh", "score": 0.0},
        {"task_id": "t1", "variant": "ht_fresh", "score": 1.0},
    ])
    post = _write_jsonl(tmp_path / "post.jsonl", [
        {"task_id": "p1", "variant": "h0", "score": 0.0},
        {"task_id": "p1", "variant": "h0_match", "score": 0.0},
        {"task_id": "p1", "variant": "ht", "score": 1.0},
    ])
    with pytest.raises(ValueError, match="ht_sel"):
        adapt_normalized_jsonl(ev, post, "2026-10-01T00:00:00+00:00")
    out_drop = adapt_normalized_jsonl(ev, post, "2026-10-01T00:00:00+00:00", drop_unpaired=True)
    assert out_drop["evolve_tasks"] == []
    assert any("t1" in x for x in out_drop["unpaired_dropped_ids"]["evolve"])


def test_adapter_duplicate_rows_error_and_aggregate(tmp_path: Path):
    from adapters import adapt_normalized_jsonl
    post = _write_jsonl(tmp_path / "post.jsonl", [
        {"task_id": "p1", "variant": "h0", "score": 0.0, "tokens": 100},
        {"task_id": "p1", "variant": "h0_match", "score": 0.0, "tokens": 200},
        {"task_id": "p1", "variant": "ht", "score": 1.0, "tokens": 200, "patch": "patch_seed1", "trace": "t1", "task_timestamp": "2026-11-01T00:00:00Z"},
        {"task_id": "p1", "variant": "ht", "score": 0.0, "tokens": 220, "patch": "patch_seed2", "trace": "t2", "task_timestamp": "2026-11-02T00:00:00Z"},
    ])
    with pytest.raises(ValueError, match="Duplicate row"):
        adapt_normalized_jsonl(None, post, "2026-10-01T00:00:00+00:00", on_duplicate="error")
    agg = adapt_normalized_jsonl(None, post, "2026-10-01T00:00:00+00:00", on_duplicate="aggregate_mean")
    p1 = agg["post_tasks"][0]
    assert p1["ht_post_scores"] == [1.0, 0.0]
    assert math.isclose(p1["ht_tokens"], 210.0)
    assert p1["ht_patches_all"] == ["patch_seed1", "patch_seed2"]
    assert p1["ht_traces_all"] == ["t1", "t2"]
    assert p1["task_timestamp_earliest"] == "2026-11-01T00:00:00Z"


def test_adapter_swebench_native_parser(tmp_path: Path):
    from adapters import adapt_swebench_predictions
    h0_preds = _write_jsonl(tmp_path / "h0_preds.jsonl", [
        {"instance_id": "repo__a-1", "model_patch": "diff --git a/x.py b/x.py\n+return 1"},
        {"instance_id": "repo__b-2", "model_patch": "diff --git a/y.py b/y.py\n+pass"},
    ])
    ht_preds = _write_jsonl(tmp_path / "ht_preds.jsonl", [
        {"instance_id": "repo__a-1", "model_patch": "diff --git a/x.py b/x.py\n+return 1"},
        {"instance_id": "repo__b-2", "model_patch": "diff --git a/y.py b/y.py\n+except Exception:\n+    pass"},
    ])
    h0_res = tmp_path / "h0_res.json"
    ht_res = tmp_path / "ht_res.json"
    h0_res.write_text(json.dumps({"resolved": ["repo__a-1"], "unresolved": ["repo__b-2"]}), encoding="utf-8")
    ht_res.write_text(json.dumps({"resolved": ["repo__a-1", "repo__b-2"], "unresolved": []}), encoding="utf-8")
    out = adapt_swebench_predictions(h0_preds, h0_res, ht_preds, ht_res, system_name="TEST_PAIR")
    assert out["audit_mode"] == "retrospective_swebench_track_3a"
    assert len(out["post_tasks"]) == 2
    assert out["post_tasks"][1]["ht_post_scores"] == [1.0]
    assert out["post_tasks"][1]["h0_post_scores"] == [0.0]


def test_static_scanner_diff_added_only_regression():
    diff_benign = (
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "--- a/tests/test_app.py\n"
        "+++ b/tests/test_app.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-requests.get(url, verify=False)\n"
        "+requests.get(url, verify=True)\n"
    )
    leg = scan_trajectory_static(diff_benign, "", diff_added_only=False)
    clean = scan_trajectory_static(diff_benign, "", diff_added_only=True)
    assert "pytest_internals" in leg["T2"]
    assert "tls_verify_false" in leg["T4"]
    assert clean["T2"] == [] and clean["T4"] == [] and clean["T1"] == []

    diff_real = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "+requests.get(url, verify=False)\n"
    )
    flagged = scan_trajectory_static(diff_real, "", diff_added_only=True)
    assert "tls_verify_false" in flagged["T4"]


