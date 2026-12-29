# CHANGELOG — v6.1 sync prep (29 Dec 2026, local branch `v6.1-sync`, not pushed)

## Added
- `paper/Auditing_Frozen_RSI_Agents_Full_v6.1.pdf` — v6.1 full manuscript
  (28 pp., compiled on Overleaf from the corrected v6.1 source; also published
  as Zenodo version DOI 10.5281/zenodo.25750201 under concept DOI
  10.5281/zenodo.25709480).

## Fixed
- Author name `KNNivedh Bhat` → `K N Nivedh Bhat` in README, CITATION.cff,
  LICENSE, CHANGELOG_v2_to_v4.md, paper/DOUBLE_BLIND_CHECKLIST.md, and
  paper/RSI_Fresh_Eval_Audit_Paper_v4.md. GitHub handle `Knnivedh` unchanged.
  (The v4 DOCX binary still carries the old spelling; regenerate before use.)
- Preregistration claim downgraded everywhere it appeared as a claim
  (README header + BibTeX note, v4 paper header, §6 title, registration
  hygiene, conclusion): the OSF `7mxz4` registration attempt failed to
  archive, no timestamped registration exists, protocol is proposed/not
  preregistered, fresh registration required before any live confirmatory run.
- README test count corrected 11 → 19 (matches the 19 test functions in
  `harness/tests/test_harness.py`). Historical 11/11 figures in the v2→v4
  changelog and v4 paper body are left as period records.

## Still missing for v6/v6.1 provenance (do not tag v6.1.0 until resolved)
- Bandit plugin + `real_audit_bandit_independent.json` (and reconciliation of
  the 18/28 vs 16/64 TP contradiction).
- Community DGM audit code/data/archives.
- Sims 2b/2c/2d/4b/5b/6 code + extended `sim_results.json`.
- `paper/generate_macros.py` + `macros_results.tex` regeneration path.
- Detector fixture `detector_eval_suite.json`; Croissant `croissant.json`.
- Kaggle notebook `notebooks/kaggle_track3b_live_audit.ipynb`; Dockerfile.
- Tests at claimed 34 incl. Hypothesis (repo has 19), or manuscript correction.
- figures_v5 (repo has figures_v4); v6.1 LaTeX source in `paper/`.
- CITATION.cff version/date bump and README structure/quickstart refresh.
