# Auditing Frozen Self-Improving Agents: A Five-Channel Statistical Core and Executable Fresh-Evaluation Harness

Companion repository for the paper *Auditing Frozen Self-Improving Agents* (next repository release **v6.2.0**, not yet released; formerly titled *How Much of Recursive Self-Improvement Survives Fresh Evaluation?*). The project provides a frozen-checkpoint audit harness, seeded Monte Carlo simulations, and an unpooled evidence synthesis for evaluating claims about recursive self-improvement (RSI).

**Author:** KNNivedh Bhat — Indian Institute of Information Technology Dharwad (IIIT Dharwad)  
**ORCID:** [0009-0008-5766-8526](https://orcid.org/0009-0008-5766-8526) · **Contact:** `nivedh.26mtrda06@iiitdwd.ac.in`  
**Paper:** [Zenodo (all versions)](https://doi.org/10.5281/zenodo.25709480)  
**Registration status:** The audit protocol is **pre-specified in the paper; it is not preregistered**.  
**License:** [MIT](LICENSE) (code) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (manuscript, data, figures, and structured bibliography)

## Availability and scope

> **This repository currently contains the v4.1 harness (19 tests) and the v4.1 manuscript.** The full v6 code described by the current paper, including its 34 tests and additional audit data, is not yet in this repository. No v6 release has been cut.

| Paper material | Included here? |
| :--- | :--- |
| Four-stage checkpoint audit harness, adapters, and 19 tests | Yes — [`harness/`](harness/README.md), unchanged v4.1 implementation |
| Simulations 1–5 and six v4 figures | Yes — [`paper/sim_results.json`](paper/sim_results.json) |
| Track 3A SWE-bench Verified audit (1,615 patches) | Yes — [`harness/run_track3a_swebench.py`](harness/run_track3a_swebench.py), [`paper/track3a_real_audit.json`](paper/track3a_real_audit.json) |
| Current manuscript, BibTeX, result macros, and ten figures | Not yet; the paper is available on [Zenodo](https://doi.org/10.5281/zenodo.25709480) |
| Extended simulations (1b, 2b, 2c, 2d, 4b, 5b, 6) and extended results | Not yet |
| Unpaired Welch–Satterthwaite Fieller implementation, stratified IPW, clustered BCa, anytime-valid e-values, and other v5/v6 harness additions | Not yet |
| RRSI/RSIBench, community DGM, and Bandit audit code and results; optional Bandit plugin; 50-item detector fixture | Not yet |
| Updated test suite (the paper describes 34 tests, including Hypothesis fuzzing) | Not yet |
| `paper/generate_macros.py`, Croissant 1.1 metadata (`croissant.json`), Dockerfile, Kaggle notebook (`notebooks/kaggle_track3b_live_audit.ipynb`), and updated CI | Not yet |

No live post-cutoff audit of an evolved self-improving checkpoint has been executed by this project. `audit_harness.py demo` uses an explicitly watermarked synthetic fixture solely for pipeline verification. Any protocol amendment will be recorded as a dated entry in this repository before inspecting post-cutoff outcomes.

## What the current paper covers

- A procedural five-channel accounting decomposition of reported gains into selection, adaptive overfitting, invalid or unsafe shortcuts, compute, and remaining gain.
- Stratified inverse-probability-weighted validity adjustment, unpaired Welch–Satterthwaite Fieller sets for disjoint evaluation splits, and symmetric 2×2 Shapley attribution.
- Simulation diagnostics for repository clustering, sequential peeking, and adjudicator noise.
- Audits of public artifacts: SWE-bench Verified patches, deterministic static pre-checks in RRSI and RSIBench, PyCQA/bandit examples, and a re-analysis of a community Darwin Gödel Machine archive. These exercise parts of the protocol; static alerts are intended for human review.

**Bibliography counts.** The older [`paper/verified_refs_full.json`](paper/verified_refs_full.json) contains 48 records: 47 verified records and one quarantined secondary blog. Only the 47 verified records are used in the paper's evidence synthesis.

---

## Repository Structure

```text
rsi-fresh-eval-audit/
├── harness/
│   ├── audit_harness.py             # 4-stage CLI: manifest, audit, demo
│   ├── stats_and_plots.py           # Paired BCa, McNemar, Holm, Fieller sets, MDE, Shapley, Wilson CIs
│   ├── adapters.py                  # JSONL adapters for RRSI, AFlow, Gödel Agent, SWE-bench; annotation merger
│   ├── run_simulations.py           # Monte Carlo simulations 1–5 and six v4 figures
│   ├── run_track3a_swebench.py      # Track 3A retrospective SWE-bench Verified audit
│   ├── run_free_gpu_audit.py        # Optional Track 3B live-audit runner (Kaggle 2xT4 / Colab)
│   ├── tests/
│   │   └── test_harness.py          # 19 pytest unit and integration tests
│   └── README.md                    # CLI and adapter schema documentation (v4.1 harness)
├── paper/
│   ├── RSI_Fresh_Eval_Audit_Paper_v4.docx     # Superseded v4.1 Word manuscript
│   ├── RSI_Fresh_Eval_Audit_Paper_v4.md       # Superseded v4.1 Markdown manuscript
│   ├── main.tex                               # Superseded v4.1 LaTeX scaffold
│   ├── build_docx_v4.py                       # DOCX builder for the superseded v4.1 manuscript
│   ├── sim_results.json                       # v4.1 simulation outputs (master seed 20261228)
│   ├── track3a_real_audit.json                # Track 3A audit results
│   ├── verified_refs_full.json                # v4 bibliography: 47 verified + 1 quarantined record
│   ├── verified_refs_full.md                  # Formatted v4 bibliography
│   ├── figures_v4/                            # Seven v4.1 figures (six simulation figures + Track 3A)
│   └── DOUBLE_BLIND_CHECKLIST.md              # Checklist for anonymous submissions
├── .github/workflows/ci.yml         # Tests and CLI smoke test on Python 3.10–3.12
├── CHANGELOG_v2_to_v4.md            # Historical log (v2 → v3 → v4)
├── CITATION.cff                     # GitHub citation metadata
├── LICENSE                          # MIT License
├── pyproject.toml                   # Package and pytest configuration
└── requirements.txt                 # Python dependencies
```

The manuscripts under `paper/` and the historical changelog are retained records of v4.1. They still contain references to an earlier registration and its preregistration claim; those statements are superseded by the registration status above.

---

## Quickstart & Reproducibility

Run these commands from the repository root.

```bash
# 1. Install dependencies (Python 3.10+)
python3 -m pip install -r requirements.txt

# 2. Run the automated test suite (19 tests)
python3 -m pytest -v harness/tests/test_harness.py

# 3. Smoke-test the full 4-stage audit pipeline on the watermarked synthetic fixture
python3 harness/audit_harness.py demo --out-dir harness/outputs/demo

# 4. Print the Minimum Detectable Effect (MDE) table
python3 harness/stats_and_plots.py

# 5. Reproduce the v4.1 Monte Carlo simulations (Sims 1–5) and six v4 figures
python3 harness/run_simulations.py

# 6. Regenerate the six v4 figures only, from paper/sim_results.json
python3 harness/run_simulations.py --plots-only

# 7. See the options for rerunning the Track 3A audit (requires a local clone of swe-bench/experiments)
python3 harness/run_track3a_swebench.py --help

# 8. Rebuild the superseded v4.1 Word manuscript from its Markdown source (optional)
python3 paper/build_docx_v4.py
```

---

## Running on Real Open-Artifact RSI Checkpoints

Use `harness/adapters.py` to normalize per-episode JSONL logs from open artifacts (`RRSI`, `AFlow`, `Gödel Agent`), lock the checkpoints before touching `D_post`, and run the audit:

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

If you use this work, please cite the paper.

The Zenodo concept DOI, which links to all versions, is [10.5281/zenodo.25709480](https://doi.org/10.5281/zenodo.25709480). The DOI 10.5281/zenodo.25709481 identifies an earlier version of the paper. Software citation metadata is also available in [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{bhat2026rsiaudit,
  author       = {Bhat, KNNivedh},
  title        = {{Auditing Frozen Self-Improving Agents:
                  A Five-Channel Statistical Core and Executable Fresh-Evaluation Harness}},
  year         = {2026},
  doi          = {10.5281/zenodo.25709480},
  url          = {https://doi.org/10.5281/zenodo.25709480},
  note         = {Preprint. ORCID: 0009-0008-5766-8526}
}
```
