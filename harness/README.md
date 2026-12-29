# RSI Fresh-Evaluation Audit Harness (v4.1)

A dependency-minimal Python harness implementing the **four-stage frozen-checkpoint audit protocol**, **hardened statistical core** (finite-sample Student-$t$ Fieller sets, sample-size-weighted Darzi–Demir cross-fitting, Rademacher multiplier bootstraps, $2\times 2$ Shapley attribution, Wilson 95% CIs), **Track 3A public-log CPU auditor**, and **Track 3B free-GPU `vLLM` runner**.

> **Integrity Note:** `demo` mode generates a **clearly watermarked synthetic fixture** strictly for verifying code paths and CI invariants. Do **not** cite synthetic demo outputs as empirical benchmark findings. Real Track 3A retrospective audit results live in `paper/track3a_real_audit.json`.

## Modules

- **`audit_harness.py`** — 4-stage CLI (`manifest`, `audit`, `demo`), SHA-256 lock (`schema_version: "4.0"`), timestamp cutoff checks, deterministic AST/regex `T1`/`T2`/`T4` detectors, and blinded dual-annotator CSV export.
- **`stats_and_plots.py`** — Paired BCa 95% CI, exact two-sided McNemar, permutation test, Holm–Bonferroni, **finite-sample Student-$t$ Fieller (1954) sets** (`use_student_t=True`, `df=n-1`), MDE table, $2\times 2$ Shapley attribution, Rademacher multiplier bootstrap, **sample-size-weighted Darzi–Demir cross-fitting**, Wilson 95% CIs, guarded `conditional_phi_fp()` ($\tau \ge 0$), `bartlett_neff()`, and descriptive Newey–West HAC first-differences.
- **`adapters.py`** — Strict schema-validated `adapt_normalized_jsonl()` (`on_duplicate="error"|"aggregate_mean"`, `drop_unpaired` tracking, zero silent overwrites), named pre-normalized aliases (`adapt_rrsi_jsonl`, `adapt_aflow_jsonl`, `adapt_godel_agent_jsonl`), **native Track 3A `adapt_swebench_predictions()`**, and `merge_blinded_annotations_into_log()`.
- **`run_simulations.py`** — Reproducible Monte Carlo suite (Sims 1–5, master seed `20261228`) + 300-DPI figure generators (`--plots-only` supported).
- **`run_track3a_swebench.py`** — `$0.00` CPU retrospective audit over official `swe-bench/experiments` `results.json` + public `s3://swe-bench-submissions` `patch.diff` files (plus aggregate `Scalable-Worlds/rsi-audit` summary without redistributing benchmark content).
- **`run_free_gpu_audit.py`** — Track 3B Kaggle `2×T4` / Colab `1×T4` `vLLM` runner blueprint for live open-weight Tier-A frozen-checkpoint audits (`Qwen/Qwen2.5-Coder-7B-Instruct`).
- **`tests/test_harness.py`** — Automated `pytest` suite (run via GitHub Actions CI across Python 3.10–3.12).

## Quickstart

```bash
# 1. Run unit & integration tests
python3 -m pytest -v harness/tests/test_harness.py

# 2. Smoke-test full 4-stage pipeline on watermarked synthetic demo fixture
python3 harness/audit_harness.py demo --out-dir harness/outputs/demo

# 3. Reproduce simulations & figures (auto-runs demo if DEMO_JSON missing)
python3 harness/run_simulations.py

# 4. Run real Track 3A CPU audit (requires sparse clone of swe-bench/experiments)
python3 harness/run_track3a_swebench.py \
  --swebench-dir /tmp/track3a/swebench \
  --out paper/track3a_real_audit.json

# 5. Lock & run a real frozen-checkpoint audit
python3 harness/audit_harness.py manifest \
  --system "RRSI" --backbone "MODEL_ID" \
  --backbone-cutoff "2026-08-01" --release-date "2026-10-04" --commit "<git-sha>" \
  --artifacts h0_checkpoint.json ht_checkpoint.json --n-ev 100 --T 5 --K 50 \
  --out outputs/rrsi_manifest.json

python3 harness/audit_harness.py audit \
  --input outputs/rrsi_run_log.json --manifest outputs/rrsi_manifest.json \
  --out-dir outputs/rrsi_real
```
