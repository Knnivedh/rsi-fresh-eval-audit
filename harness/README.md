# RSI Fresh-Evaluation Audit Harness (v3)

A lightweight, dependency-minimal Python harness implementing the **four-stage frozen-checkpoint audit protocol** and **bulletproof minimal statistical core** described in the v3 manuscript.

> **Important:** `demo` mode generates a **clearly watermarked synthetic fixture** strictly to verify code paths and test invariants. Do **not** cite synthetic demo outputs as empirical benchmark findings.

## Why This Targets Affordable Open Artifacts

Full evolutionary reproduction of frontier coding loops is prohibitively expensive for independent auditors (e.g., published secondary estimates put DGM SWE-bench runs around `~$22k` and SICA at `~$7k`). This harness is built to run **inference-only audits on frozen checkpoints** from affordable artifacts via `adapters.py`:

- **RRSI** (`arXiv:2609.24972`, `github.com/google-research/rrsi`) — regularized vs. ungated harness variants
- **AFlow** (`arXiv:2410.10762`) — frozen MCTS workflow graphs on small code & math splits
- **Gödel Agent** (`arXiv:2410.04444`) — frozen self-referential checkpoints on **domain-matched** post-cutoff reasoning/math splits (`MATH`/`AIME`, `GPQA`, `DROP` — *not* LiveCodeBench)

## What Was Deliberately Cut from v2 (and Replaced)

| Cut (Broken in v2) | Replaced With in v3 Harness |
|---|---|
| Eq. (5) `b_sel` subtraction on `D_post` / global-RNG plug-in | Darzi–Demir 50/50 cross-fitting + Rademacher multiplier bootstrap (`stats_and_plots.py`) |
| `T3.R06` reversed-order test (`diff ≡ 0` algebraically) | Exact **2×2 Shapley decomposition** on `D_post` over `(Validity × Compute)` |
| BCa CIs on `SGF = Δ_true / Δ_rep` (ratio explosion) | Direct paired **`Δ_true` (pp)** + exact **Fieller (1954) 95% sets** (auto-flagged `N/A` if `g ≥ 1` or `Δ_rep ≤ 0`) |
| H1 cross-system / mixed-effects regression (`df = 1`, `68.3%` FPR) | Descriptive `Ψ_t` ledger index + Newey–West HAC first-differences (`descriptive_first_diff_newey_west`) |
| LLM-as-judge Tier 1 validity grading | **Deterministic static/AST T1, T2, T4 detectors** + blinded human export + Wilson 95% CIs on `p_inv` |
| Formal `SEAL-RSI` `φ_FP ≤ 0.25` gate (`n_0 ≥ 200` + `y*` circularity) | Diagnostic helper `conditional_phi_fp()` with `τ ≥ 0` guard, `p_min` floor, and `n_0 < 200` warning |

## Quickstart

```bash
# 1. Run unit tests (verifies every math invariant, edge case, and static detector)
pytest -v tests/test_harness.py

# 2. Smoke-test full 4-stage pipeline on watermarked SYNTHETIC demo fixture
python3 audit_harness.py demo --out-dir outputs/demo

# 3. Generate MDE table (80% power, alpha=0.05 & Holm L=2)
python3 stats_and_plots.py

# 4. Lock a real frozen checkpoint manifest (before touching D_post)
python3 audit_harness.py manifest \
  --system "RRSI" \
  --backbone "MODEL_ID" \
  --backbone-cutoff "2026-08-01" \
  --release-date "2026-10-04" \
  --commit "<git-sha>" \
  --artifacts path/to/h0_checkpoint.json path/to/ht_checkpoint.json \
  --n-ev 100 --T 5 --K 50 \
  --out outputs/rrsi_manifest.json

# 5. Run real 4-stage audit
python3 audit_harness.py audit \
  --input path/to/rrsi_run_log.json \
  --manifest outputs/rrsi_manifest.json \
  --out-dir outputs/rrsi_real
```

## Files

- `audit_harness.py` — 4-stage CLI (`manifest`, `audit`, `demo`), SHA-256 tamper checks, timestamp cutoff enforcement, AST/static T1/T2/T4 detectors, blinded dual-annotator CSV export.
- `stats_and_plots.py` — Bulletproof statistical core + clean Matplotlib figure generators (`fig_architecture_v3.png`, `fig_analytical_bounds_v3.png`, `fig_h1_power_and_pseudorep.png`, `fig_waterfall_report`).
- `adapters.py` — JSONL log adapters for `RRSI`, `AFlow`, and `Gödel Agent` + blinded annotation merger.
- `tests/test_harness.py` — Comprehensive pytest suite verifying math identities and failure guards.
