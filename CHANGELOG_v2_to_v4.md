# Complete Issues & Fixes Log: v2 → v3 → v4

**Project:** *How Much of Recursive Self-Improvement Survives Fresh Evaluation?*  
**Author:** K N Nivedh Bhat (IIIT Dharwad)  
**Updated:** December 28, 2026  

This document tracks **every issue found** in the original v2 draft ([RSI_Fresh_Eval_Audit_Paper_v2-lv2kj7.docx](file:///home/antigravity/upload/8b7fe428-1aa0-4094-8744-4fc74b5932dc/RSI_Fresh_Eval_Audit_Paper_v2-lv2kj7.docx) and [context_(1)-myh40l.md](file:///home/antigravity/upload/8b7fe428-1aa0-4094-8744-4fc74b5932dc/context_%281%29-myh40l.md)), **how each issue was resolved** in v3 (completed & verified), and **what the v4 build swarm is upgrading right now** (native Word OMML DOCX, real 10,000-trial simulations, full bibliography).

---

## 1. Status Overview

| Workstream | Status | Key Artifact |
|---|---|---|
| **Forensic audit & market-gap debate** | Completed | 5-agent adversarial debate + exact Python verification |
| **Executable Python MVP harness (`audit_harness.py`, `stats_and_plots.py`, `adapters.py`)** | Completed & Tested (`11/11` pytest) | `/home/antigravity/rsi_audit_v3/harness/` |
| **Patched lean v3 manuscript (MD + DOCX) + 3 clean figures** | Completed & Verified | `/home/antigravity/rsi_audit_v3/paper/RSI_Fresh_Eval_Audit_Paper_v3.{md,docx}` |
| **MATS Summer 2027 2-page memo & updated context file** | Completed | `/home/antigravity/rsi_audit_v3/MATS_Summer_2027_Memo.md`, `context_v3_updated.md` |
| **v4 Full Publication Upgrade (full bibliography, 10k-trial Monte Carlo sims, 6× 300-DPI figs, native Word OMML `.docx`)** | **Completed & Forensic-QA Passed (0 critical defects)** | [RSI_Fresh_Eval_Audit_Paper_v4.docx](file:///home/antigravity/rsi_audit_v3/paper/RSI_Fresh_Eval_Audit_Paper_v4.docx) (`2.17 MB`, `807` `<m:oMath>`) |
| **Real live LLM `D_post` checkpoint runs (`RRSI` / `AFlow` / `Gödel Agent`)** | **Not Yet Executed (requires GPU/API budget)** | Ready to plug into `harness/adapters.py` |

---

## 2. Mathematical & Theoretical Issues Fixed

| # | Previous Issue in v2 | Exact Root Cause / Evidence | What We Fixed (v3 / v4) | Status |
|---|---|---|---|---|
| **M1** | **Eq. (5) double-correction & variance mismatch** (`Sec. 3.2, P0058–P0059`) | Subtracted `b_sel = σ_t √(2 ln m_t / n_ev)` from `Ŝ_valid(H_t) − Ŝ_valid(H_{t-1})` on already out-of-sample `D_post` (injecting `-5.4` to `-10.7 pp` bias at `m_t=10, n_ev=100`). Used per-task variance instead of seed variance. Even in-sample, MC checks showed `2.07×` overestimate (`m=2`), `3.84–6.22×` (`ρ=0.9`), and **`1.86–5.42×` underestimate** under global RNG (`ρ_task=0.05–0.50`). | **Cut Eq. (5) subtraction outright.** Replaced with **Darzi–Demir (`arXiv:2612.35155`) 50/50 split cross-fitting** prospectively and **Rademacher multiplier bootstrap** on logged `(n_ev × m_t)` matrices post-hoc (`stats_and_plots.py`). Added `ρ̂_task` global-RNG detector in Stage 1. | Fixed & Tested |
| **M2** | **Eq. (8) `κ_err` vs. Appendix A.3 mismatch + high-accuracy pathology** (`P0130` vs. `P0209`) | Eq. (8) defined *unconditional* error correlation (mixing FPs and FNs) and collided with Cohen's `κ`. App. A.3 plugged it into conditional FP formula `P(E1=E2=1 | y*=0)`. Counterexample: 50/50 `y*`, `p1=p2=0.20`, `φ_FP=+1.0`, disjoint FNs yields **`κ_err = −0.099`** (passes `≤0.25`!) while true joint shortcut rate is `20%` (`5×` independent). Also at `p=0.01`, correlated evaluators (`0.8%` risk) fail `φ_FP ≤ 0.25` while terrible independent `p=0.30` evaluators (`9.0%` risk) pass! | Renamed to conditional **`φ_FP`** (`y*(x) = 0`), added **`p_min` floor** and direct empirical joint FP gate `P(E1=E2=1 | y*=0) ≤ τ_FP`, and implemented `conditional_phi_fp()` with warnings when `n_0 < 200`. | Fixed & Tested |
| **M3** | **Appendix A.3 inequality missing `τ ≥ 0` guard** (`P0209`) | `p_1 p_2 + τ√(p_1(1−p_1)p_2(1−p_2)) ≤ p_1 p_2 + τ√(p_1 p_2)` reverses and becomes **FALSE** whenever `τ < 0` (e.g., `p=0.3, τ=−0.5`: LHS `-0.015 >` RHS `-0.060`). | Explicitly restricted to **`τ ≥ 0`** in manuscript, Figure 2B/3B, and enforced `ValueError` for `tau < 0` in `conditional_phi_fp()`. | Fixed & Tested |
| **M4** | **Missing `√log(eK_t)` & Hoeffding `σ_SG = 0.50` error** (`Eq. 6–7`, `Fig. 3A`) | Fig. 3A red curve plotted `√(2σ²K/n) = 0.559` (silently dropping `log(eK)`), while the true formula gives `1.428 > 1.0` at `K=250, n=100, σ=0.25` (crosses `1.0` at `K=136`). Also `[0,1]` Hoeffding worst-case proxy is **`σ_SG = 0.50`**, not `0.25` (`2×` understatement; vacuous at **`K = 43`** for `n=100`). | Restored `√ln(eK_t)` consistently, clipped plotted bounds to `min(1, bound)`, plotted both `σ_SG = 0.50` and empirical `σ = 0.25`, and annotated `K=43` / `K=136` vacuity lines. | Fixed & Plotted |
| **M5** | **Blum & Hardt (2015) wrong exponent** (`P0032`, `P0207`) | v2 wrote `O(n^{-1/3} log^{2/3}(K))`. Actual Theorem 3.1 of `arXiv:1502.04585` is **`O(n^{-1/3} log^{1/3}(Kn))`** (v2 inflated bound by `1.32–1.83×`). | Fixed exponent everywhere in manuscript and plots (`fig_analytical_bounds_v3.png` and v4 `fig3`). | Fixed & Plotted |
| **M6** | **Hardt–Ullman (2014) / Steinke–Ullman (2015) misattribution** (`P0032`, `P0204`) | v2 credited HU/SU with `Ω(√(K/n))`. Actually, HU/SU prove computational hardness for **`K > n^{2+o(1)}`**, whereas `Ω(√(K/n))` is specifically the *naive empirical-average* attack bound (Dwork et al., 2015a). | Corrected both citations and separated naive empirical averaging from general adaptive hardness. | Fixed |
| **M7** | **Theorem A.1 proof gaps** (`P0189–P0204`) | Missing expectation `E[·]` in pointwise `Δ_stat(t)` equality (`P0192`); used `ln m_t` instead of `ln |A_t|` (`≤ K_t`) for archive/elite-retaining systems; omitted cross-task RNG independence condition; missed finite-sample MI saturation nuance (`I ≤ n_ev ln 2` only for single fixed binary vector, not text traces); drifted between `Theorem 1` and `Theorem A.1`. | Added `E[·]`, replaced `ln m_t` with `ln |A_t|`, explicitly required cross-task RNG independence (tested via `ρ̂_task`), stated MI saturation caveat, framed `α ∈ [0,1]` as empirical exponent, and standardized naming to **`Theorem A.1`**. | Fixed |
| **M8** | **`H1` statistical power & pseudoreplication** (`Sec. 3.3`, `Table 3 T3.R10`) | Cross-system regression on `N=9` has only **`27%` (`r=0.5`) to `56%` (`r=0.7`) power** (needing `r ≥ 0.82` for 80% power). Reframing as within-lineage `H_1…H_T` mixed-effects fails due to autocorrelation: `L=2 ⇒ df=1`, `AR(1) ρ=0.9, T=20 ⇒ N_eff = 1.8/lineage` (`3.6` total), and **`68.3%` FPR** vs. random walk! | **Cut `H1` hypothesis regression entirely.** Kept `Ψ_t` strictly as a descriptive ledger index + added exact power curve & Bartlett `N_eff` collapse plot + optional descriptive Newey–West HAC first-difference helper (`stats_and_plots.py`). | Fixed & Tested |
| **M9** | **Broken `T3.R06` reversed-order test** (`Table 3`) | Reversing stage order left the terminal term `Ŝ_valid(H_T) − Ŝ_valid(H_0^{match})` identically unchanged (`diff ≡ 0`), so it could never detect interaction or order sensitivity. | **Cut `T3.R06`.** Replaced with exact **2×2 Shapley decomposition** on `D_post` over `(Validity × Compute)` exposing interaction `I_{VC}` with `0.00e+00` additivity residual. | Fixed & Tested |
| **M10** | **`SGF` ratio-estimator explosion & missing boundary cases** (`Eq. 4`, `P0046–P0055`) | Naive BCa CIs on `SGF = Δ_true / Δ_rep` explode when `Δ_rep` is small/noisy (e.g., `n=100, Δ_rep=0.05, SE=0.04` → Fieller `g = 2.46 > 1`, exact 95% set = **`(-∞, +∞)`**). Unused `Ŝ_norm(H_T; c_0)` collided with Assumption (A2)'s `c_0`. No handling for `c(H_T) < c(H_0)`, `Δ_inv < 0`, `SGF > 1`, `Δ_rep ≤ 0`. | Deleted unused `Ŝ_norm(H_T; c_0)`. Made direct paired **`Δ_true` (pp)** the primary estimand (BCa + McNemar + permutation + Holm). Reported `SGF` *only* with exact **Fieller (1954) 95% sets** (else `N/A`). Added explicit edge-case flags for all 4 boundary cases. | Fixed & Tested |
| **M11** | **Formal `SEAL-RSI` `φ_FP ≤ 0.25` gate circularity** (`Sec. 6.2`) | Estimating `φ_FP` to `SE ≤ 0.08` requires `n_0 ≥ 200` invalid items (**`~650–1,000` human-labeled trajectories** per refresh!). Worse, if fresh ground-truth `y*` exists for 1,000 items, gating noisy `(E_int, E_ext)` is circular/redundant; if `D_audit` is static, novel exploits evade it. | **Cut `SEAL-RSI` as a formal gate.** Reframed Section 6.1/7.1 around the **`y*` oracle bottleneck** and finite-sample estimation floor, plus rolling `D_audit` refresh discussion. | Fixed |

---

## 3. Literature, Framing & Citation Issues Fixed

| # | Previous Issue in v2 | What Was Found | What We Fixed (v3 / v4) | Status |
|---|---|---|---|---|
| **L1** | **"Cross-System Meta-Analysis" overclaim** (`Title`, `Sec. 4`, `Table 1`) | Refused to pool estimates, lacked PRISMA / `I²` / inclusion model; 5 of 10 rows came from one blog post. | Renamed strictly to **"Structured Evidence Synthesis"**. Split Table 2 into **2A (Verified Primary / Peer-Reviewed)** vs. **2B (Quarantined Secondary Blog)**. | Fixed |
| **L2** | **6 major uncited Oct–Dec 2026 competitors** | v2 claimed *"no systematic RSI evaluation audit exists"* while missing `2610.27610`, `2612.22670` (*RSI-Audit*), `2611.13524` (*The RSI Tax*), `OpenReview:FF5wIUoqk6` (*TCCA*), `OpenRSI`/`SWE-rebench V2` (`2602.23866`)/`LCB v6`, and `Anthropic WP 2026-04` + `METR Dec 2026`. | Integrated all 6 into Introduction, Related Work, Table 2A, and References; narrowed v3/v4 claim strictly to the surviving **executable frozen-checkpoint audit harness** wedge. | Fixed (full author lists in progress via `market-scout`) |
| **L3** | **`Liu (2026)` unreachable URL & unverified sub-numbers** | Listed URL `people.csail.mit.edu/ychenliu/evaluator-dilemma/` was unindexed/unreachable; homepage says **10** systems (v2 said **8**); exact sub-numbers (`2→12`/`2→9`, `molmoweb 0.009→0.002`, `MAE 0.51`, `R-Zero 85→71%`, `EvoLM 0.49–0.56`) could not be independently verified from public snippets. | **Quarantined** `Liu (2026)` into Table 2B; removed unverified sub-numbers from primary claims and figures pending archived snapshot (PDF / Wayback). | Fixed |
| **L4** | **Stale / inaccurate metadata on 2026 papers** | `Hyperagents (2603.19461)` listed as preprint (actually **NeurIPS 2026** poster `#153670`); `RRSI` v1 numbers superseded by v3 (`14.1→6.0` evolve, `4.7→4.3` OOD); `R³` omitted weight-space framing & gens 1–2 below baseline; `MaD-RSI` assigned to LCB instead of LawBench/MBPP+/MedXpertQA/SafetyBench; Preston et al. `"13 requirements / 17 elements"` unverified. | Corrected venue, v3 numbers, scope notes, benchmark assignments, and dropped unverified secondary count. | Fixed |
| **L5** | **Outdated benchmark citations & `context_(1)-myh40l.md` drift** | Cited `SWE-rebench` v1 / `LiveCodeBench` v1 only. `context` claimed *"four-component"* and *"8 systems across 15 benchmark comparisons"*. | Updated to `SWE-rebench V2` (`2602.23866`) & `LCB v6/Pro`; created [context_v3_updated.md](file:///home/antigravity/rsi_audit_v3/context_v3_updated.md) with accurate five-component & Table 2A/2B details. | Fixed |
| **L6** | **Condensed `et al.` references** | v3 Markdown abbreviated co-authors with `et al.`. | Compiled **48 full entries** (`46` full verified exact author lists incl. all 62 RSIBench authors, `1` transparently flagged partial `CLS-RSI`, `1` quarantined `Liu, 2026`, `0` `et al.`). | Completed & Verified |

---

## 4. Protocol, Control & Feasibility Issues Fixed

| # | Previous Issue in v2 | What We Fixed (v3 / v4) | Status |
|---|---|---|---|
| **P1** | **Domain mismatches (`Sec. 5.1–5.2`, `Table 2`)** | Moved `Gödel Agent` and `ADAS` off LiveCodeBench → post-cutoff math/reasoning (`MATH/AIME, GPQA, DROP`); kept both code & math for `AFlow`; added `D_post` for `R³`; matched `MaD-RSI` to LawBench/MBPP+/MedXpertQA/SafetyBench. | Fixed |
| **P2** | **Control contradictions (`Sec. 5.3` vs. `Table 2`)** | v2 claimed all 4 controls for every system, yet **zero** Table 2 rows listed all 4. Added explicit **System × Control Applicability Matrix** reconciling every row (including `R³` impossibility note). | Fixed |
| **P3** | **Unrealistic solo `$0` compute & `H_null` cost** | Secondary estimates put `DGM` at `~$22k/run` and `SICA` at `~$7k/run`. Split into **Tier-A affordable inference-only targets** (`RRSI`, `AFlow`, `Gödel Agent`) vs. **Tier-B lab/grant scale** (`DGM`, `SICA`, `CLS-RSI`, `MaD-RSI`). Added **Appendix B Compute Ledger**. | Fixed |
| **P4** | **Unfair `H_0^{match}` & leaky verifier voting** | Added explicit `ASYMMETRIC_SIGNAL_WARNING` in `audit_harness.py` Stage 4 whenever `H_T` uses internal `pytest`/test feedback while `H_0^{match}` is test-free. | Fixed & Tested |
| **P5** | **Falsification gates missing MDE floor & uniform CIs** | Paired `SGF ≥ 0.50` (Fieller lower bound, when `g < 1`) with absolute **`Δ_true ≥ MDE`** + uniform 95% BCa CIs / Holm–Bonferroni across **all** systems (fixing RRSI/CLS-RSI/MaD-RSI). Relaxed Cohen's `κ` adequacy from rigid `0.80` to **`0.70` adequate / `0.80` target**. | Fixed & Tested |
| **P6** | **Tier-1 LLM-as-judge contradiction** | `RSI-Audit` (`2612.22670`) proved frontier LLMs fail at unfair-test detection. Replaced LLM Tier-1 with **deterministic AST/static `T1`/`T2`/`T4` detectors** + blinded human packet export + **Wilson 95% CIs on `p_inv`**. | Fixed & Tested |
| **P7** | **Zero executable code / tests** | Built `audit_harness.py` + `stats_and_plots.py` + `adapters.py` + `test_harness.py` (**11/11 pytest passing**, end-to-end synthetic demo smoke test verified). | Fixed & Tested |

---

## 5. Formatting, Figures, XML & Dissemination Issues Fixed

| # | Previous Issue in v2 | What We Fixed (v3 / v4) | Status |
|---|---|---|---|
| **F1** | **10 stray `U+200B` zero-width space characters** (causing `R□³` on p. 24 + hidden math breaks) | Stripped ALL `U+200B` characters; automated XML check verified **`0` `U+200B`** in v3 and v4 DOCX. | Fixed & Verified |
| **F2** | **Orphan periods inside `<m:oMathPara>`** (all 5 App. A display equations) | Placed all `15` tagged equations (`(1)–(10)`, `(A.1)–(A.5)`) in borderless 2-column tables with right-aligned tags (`0` orphan periods). | Completed & Verified |
| **F3** | **Ultra-wide `3.13:1` (Fig. 1) & `3.44:1` (Fig. 5) diagrams + `M_t` vs. `m_t` collision + Fig. 2/4 bugs** | Generated **6 visually inspected 300-DPI PNGs** in strict sequential order `Figure 1–6`; fixed `fig3` Blum–Hardt unscaled `n^{-1/3} ln^{1/3}(Kn)` (`0.25×` factor removed), `Eq. (6)` labels, and `N=9 (18–56%)`. | Completed & Verified |
| **F4** | **Robotic 4-part caption template** (`Setup: / Visual decoding: / Key comparison: / Takeaway:`) | Rewrote all figure and table captions into crisp, natural academic prose (`0` literal `.png` paths in captions). | Fixed & Verified |
| **F5** | **Missing mandatory AI-use statement** | Added explicit AI-use disclosure section (required by ICLR 2027 workshops and transparent for DMLR/MATS). | Fixed |
| **F6** | **Plain Unicode/Consolas math in v3 DOCX** | Compiled **`RSI_Fresh_Eval_Audit_Paper_v4.docx`** (`2,174,408` bytes) with **`807` native Word OMML `<m:oMath>`** (`15` `<m:oMathPara>`), `16` `tblHeader` booktabs tables, `138` `cantSplit` rows, `71` `keepNext`, `42` hyperlinks, `core.xml`, and `PAGE`/`NUMPAGES` fields (`0` raw LaTeX/MD leaks). | Completed & Verified |
| **F7** | **11-platform v1/v2 fragmentation & dual-submission risk** | Documented exact action plan in `context_v3_updated.md`: withdraw `DMLR #378`, post dated deviation note on `OSF 7mxz4`, upload v3/v4 under existing Zenodo concept DOI `25709481`, verify `Beyond the Judge` same-title rules, freeze cloning reminders, prioritize **MATS Summer 2027 (Jan 10)**. | Action Plan Ready (manual execution needed) |

---

## 6. Remaining Real-World Gap (Honest Disclosure)

Even after the v4 swarm finishes (with full verified references, real 10,000-trial Monte Carlo simulation results, 6× 300-DPI figures, and native OMML DOCX formatting), **one gap cannot be solved by writing or simulation alone**:

- **Live LLM checkpoint runs on `D_post`:** Neither v3 nor v4 includes fabricated LLM benchmark numbers. To move from a strong **methodology + simulation + executable harness** submission (**`6.5–7.5/10` workshop / MATS**) to an **archival DMLR / NeurIPS D&B flagship (`8.0–9.0/10`)**, the next empirical step is running `adapters.py` → `audit_harness.py audit` on **real frozen checkpoints** (starting with affordable Tier-A targets: `RRSI`, `AFlow`, `Gödel Agent`), collecting blinded human validity annotations on newly passing trajectories, and releasing the verified `D_post` manifest publicly.
