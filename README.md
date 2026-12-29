# How Much of Recursive Self-Improvement Survives Fresh Evaluation?

Executable frozen-checkpoint audit harness, reproducible Monte Carlo simulation suite, verified December 2026 bibliography, and publication-grade manuscript (`v4`) for auditing recursive self-improvement (RSI) evaluation claims.

**Author:** K N Nivedh Bhat — Indian Institute of Information Technology Dharwad (IIIT Dharwad)  
**ORCID:** [0009-0008-5766-8526](https://orcid.org/0009-0008-5766-8526) · **Contact:** `nivedh.26mtrda06@iiitdwd.ac.in`  
**Registration status:** Not preregistered — an earlier OSF registration attempt (`7mxz4`) failed to archive and no timestamped registration exists; a fresh registration is required before any live confirmatory run.  
**License:** MIT (code) · CC BY 4.0 (manuscript, figures, and structured bibliography)

> **Scope Note:** This repository contains (1) the executable four-stage checkpoint audit harness and unit tests, (2) reproducible seeded Monte Carlo statistical simulation experiments (`sim_results.json`, master seed `20261228`), (3) a verified 48-entry bibliography (`verified_refs_full.json`), and (4) the v4 manuscript (`RSI_Fresh_Eval_Audit_Paper_v4.{md,docx}`). **No live LLM benchmark runs are included or fabricated**; `audit_harness.py demo` uses an explicitly watermarked synthetic fixture solely for pipeline verification.

---

## Repository Structure

```text
rsi-fresh-eval-audit/
├── harness/
│   ├── audit_harness.py       # 4-stage CLI: manifest, audit, demo (SHA-256 lock, static T1/T2/T4, blinding)
│   ├── stats_and_plots.py     # Paired BCa, McNemar, Holm, Fieller sets, MDE, 2x2 Shapley, Rademacher, Darzi-Demir, Wilson CIs
│   ├── adapters.py            # JSONL adapters for RRSI, AFlow, and Gödel Agent + blinded annotation merger
│   ├── run_simulations.py     # Reproducible Monte Carlo suite (Sims 1–5) + 6 publication figures (300 DPI)
│   ├── tests/
│   │   └── test_harness.py    # 19 pytest unit & integration tests
│   └── README.md              # Detailed CLI & adapter schema documentation
├── paper/
│   ├── Auditing_Frozen_RSI_Agents_Full_v6.1.pdf  # v6.1 full manuscript (28 pp.; Zenodo 10.5281/zenodo.25750201)
│   ├── RSI_Fresh_Eval_Audit_Paper_v4.docx   # Native Word OMML manuscript (807 <m:oMath>, 6× 300-DPI figures)
│   ├── RSI_Fresh_Eval_Audit_Paper_v4.md     # Source Markdown manuscript
│   ├── build_docx_v4.py                     # Native-OMML DOCX builder script
│   ├── sim_results.json                     # Exact simulation outputs (master seed 20261228)
│   ├── verified_refs_full.json              # 48 verified reference records (JSON)
│   ├── verified_refs_full.md                # Formatted full bibliography (Markdown)
│   └── figures_v4/                          # Six 300-DPI publication figures (fig1..fig6)
├── CHANGELOG_v2_to_v4.md      # Complete log of issues found and fixes applied (v2 → v3 → v4)
├── CHANGELOG_v6.1.md          # v6.1 sync prep: author/OSF/test-count fixes + missing-artifact list
├── CITATION.cff               # GitHub citation metadata
├── LICENSE                    # MIT License
└── requirements.txt           # Python dependencies
```

---

## Quickstart & Reproducibility

```bash
# 1. Install dependencies (Python 3.10+)
python3 -m pip install -r requirements.txt

# 2. Run the automated test suite (19 tests)
python3 -m pytest -v harness/tests/test_harness.py

# 3. Smoke-test the full 4-stage audit pipeline on the watermarked synthetic fixture
python3 harness/audit_harness.py demo --out-dir harness/outputs/demo

# 4. Print the exact Minimum Detectable Effect (MDE) table
python3 harness/stats_and_plots.py

# 5. Reproduce all 5 Monte Carlo simulation studies + 6 figures (fig1..fig6)
python3 harness/run_simulations.py

# 6. Regenerate figures only from existing paper/sim_results.json
python3 harness/run_simulations.py --plots-only

# 7. Rebuild the native-OMML Word DOCX from Markdown
python3 paper/build_docx_v4.py
```

---

## Running on Real Open-Artifact RSI Checkpoints

Use `harness/adapters.py` to normalize per-episode JSONL logs from affordable inference-only open artifacts (`RRSI`, `AFlow`, `Gödel Agent`), lock the checkpoints before touching `D_post`, and run the audit:

```bash
python3 harness/audit_harness.py manifest \
  --system "RRSI" \
  --backbone "MODEL_ID" \
  --backbone-cutoff "2026-08-01" \
  --release-date "2026-10-04" \
  --commit "<git-sha>" \
  --artifacts h0_checkpoint.json ht_checkpoint.json \
  --n-ev 100 --T 5 --K 50 \
  --out outputs/rrsi_manifest.json

python3 harness/audit_harness.py audit \
  --input outputs/rrsi_run_log.json \
  --manifest outputs/rrsi_manifest.json \
  --out-dir outputs/rrsi_audit
```

See [`harness/README.md`](harness/README.md) for the full JSONL schema and Stage 3 blinded human-annotation workflow.

---

## Citation

If you use this harness, statistical framework, or simulation benchmark, please cite using [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{bhat2026rsiaudit,
  author       = {Bhat, K N Nivedh},
  title        = {How Much of Recursive Self-Improvement Survives Fresh Evaluation?
                  A Structured Evidence Synthesis, Statistical Failure-Mode Simulation Study,
                  and Executable Frozen-Checkpoint Audit Harness},
  year         = {2026},
  version      = {v4},
  note         = {ORCID: 0009-0008-5766-8526; not preregistered: OSF 7mxz4 registration attempt failed to archive}
}
```
