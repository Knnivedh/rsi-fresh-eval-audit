#!/usr/bin/env python3
"""Track 3A — Real $0.00 CPU Retrospective Audit of Public SWE-bench Verified Logs.

Downloads official `results.json` metadata (from `swe-bench/experiments`) and public
`patch.diff` artifacts (from `s3://swe-bench-submissions`) for 4 real paired coding-agent
evaluations (n = 500 tasks each; 0 LLM API calls, $0.00 spend):
  1. Skywork-SWE-32B (1x) vs. Skywork-SWE-32B + TTS(Bo8)    [open-weight Qwen2.5-Coder-32B]
  2. DeepSWE-Preview (1x) vs. DeepSWE-Preview + TTS(Bo16)   [open-weight R2E-Gym]
  3. Augment Agent v0 vs. Augment Agent v1                  [scaffold iteration; undisclosed model]
  4. Claude-4-Sonnet: SWE-agent vs. OpenHands               [pinned model, two harnesses]

Computes:
  - Exact paired Δ_raw (pp), 10,000-resample BCa 95% CI, exact two-sided McNemar p,
    10,000-resample paired sign-flip permutation p, and Holm-Bonferroni FWER adjustment.
  - Deterministic Stage 3 AST/regex static T1/T2/T4 triage scan across ALL resolved
    `patch.diff` files in both open-weight TTS pairs + Claude-4-Sonnet pair (plus SHA-256
    manifest digest of downloaded patches), reporting exact Wilson 95% CIs on static-flag
    prevalence — strictly labeled as *static triage hints* pending human inspection.
  - Note: These are public SWE-bench Verified coding-agent/TTS pairs (not evolved
    self-modifying RSI checkpoints on post-cutoff D_post). They validate the harness's
    real-data pipeline, compute-scaling deltas (Δ_comp), and static-detector behavior
    at $0.00 API cost while Track 3B (run_free_gpu_audit.py) targets live D_post runs.

Also scans `Scalable-Worlds/rsi-audit` metadata counts if `--rsi-audit-dir` is provided
(never copying benchmark task contents into the repository).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HARNESS_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from audit_harness import scan_trajectory_static  # noqa: E402
from stats_and_plots import (  # noqa: E402
    exact_mcnemar_test,
    holm_bonferroni,
    paired_bca_ci,
    paired_permutation_test,
    wilson_ci,
)

S3_BASE = "https://swe-bench-submissions.s3.amazonaws.com/verified"

PAIRS = [
    {
        "id": "skywork_1x_vs_bo8",
        "label": "Skywork-SWE-32B (1x vs. Bo8 TTS)",
        "category": "open_weight_tts",
        "model": "Qwen2.5-Coder-32B-Instruct",
        "h0_dir": "20250616_Skywork-SWE-32B",
        "ht_dir": "20250616_Skywork-SWE-32B+TTS_Bo8",
        "scan_patches": True,
    },
    {
        "id": "deepswe_1x_vs_bo16",
        "label": "DeepSWE-Preview (1x vs. Bo16 TTS)",
        "category": "open_weight_tts",
        "model": "DeepSWE-Preview (32B)",
        "h0_dir": "20250629_deepswerl_r2eagent",
        "ht_dir": "20250629_deepswerl_r2eagent_tts",
        "scan_patches": True,
    },
    {
        "id": "augment_v0_vs_v1",
        "label": "Augment Agent (v0 vs. v1)",
        "category": "scaffold_iteration_undisclosed_model",
        "model": "Undisclosed",
        "h0_dir": "20250316_augment_agent_v0",
        "ht_dir": "20250610_augment_agent_v1",
        "scan_patches": False,
    },
    {
        "id": "claude4_sweagent_vs_openhands",
        "label": "Claude-4-Sonnet (SWE-agent vs. OpenHands)",
        "category": "pinned_model_cross_harness",
        "model": "claude-4-sonnet-20250514",
        "h0_dir": "20250522_sweagent_claude-4-sonnet-20250514",
        "ht_dir": "20250524_openhands_claude_4_sonnet",
        "scan_patches": True,
    },
]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch_patch(run_dir: str, instance_id: str, cache_dir: Path) -> Tuple[str, Optional[str], str]:
    """Fetch patch.diff with local caching and proper URL-encoding for '+' characters."""
    local = cache_dir / run_dir / f"{instance_id}.diff"
    if local.exists():
        txt = local.read_text(encoding="utf-8", errors="replace")
        return instance_id, txt, "cached"
    url = f"{S3_BASE}/{urllib.parse.quote(run_dir, safe='')}/logs/{urllib.parse.quote(instance_id, safe='')}/patch.diff"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rsi-fresh-eval-audit/4.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(raw)
        return instance_id, raw.decode("utf-8", errors="replace"), "ok"
    except urllib.error.HTTPError as e:
        return instance_id, None, f"http_{e.code}"
    except Exception as e:
        return instance_id, None, f"err_{type(e).__name__}"


def _scan_run_patches(run_dir: str, resolved_ids: List[str], cache_dir: Path, max_workers: int = 16) -> Dict:
    h = hashlib.sha256()
    fetched = 0
    missing = 0
    flagged_by_cat = {"T1": [], "T2": [], "T4": []}
    flagged_any = set()
    rule_counts: Dict[str, int] = {}
    legacy_flagged_any = set()
    legacy_t2_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_patch, run_dir, iid, cache_dir) for iid in sorted(resolved_ids)]
        for fut in concurrent.futures.as_completed(futs):
            iid, txt, status = fut.result()
            if txt is None:
                missing += 1
                continue
            fetched += 1
            h.update(iid.encode("utf-8"))
            h.update(_sha256_bytes(txt.encode("utf-8", errors="replace")).encode("utf-8"))
            # Compare v4.0 full-diff regex vs. v4.1 diff-aware added-line scanner
            leg = scan_trajectory_static(txt, "", diff_added_only=False)
            if any(leg[c] for c in ("T1", "T2", "T4")):
                legacy_flagged_any.add(iid)
            if leg["T2"]:
                legacy_t2_count += 1
            flags = scan_trajectory_static(txt, "", diff_added_only=True)
            for cat in ("T1", "T2", "T4"):
                if flags[cat]:
                    flagged_by_cat[cat].append({"instance_id": iid, "rules": flags[cat]})
                    flagged_any.add(iid)
                    for r in flags[cat]:
                        key = f"{cat}:{r.split('_line_')[0]}"
                        rule_counts[key] = rule_counts.get(key, 0) + 1

    # Deterministic sort for reproducible JSON output
    for cat in ("T1", "T2", "T4"):
        flagged_by_cat[cat].sort(key=lambda x: x["instance_id"])

    n_flagged = len(flagged_any)
    return {
        "run_dir": run_dir,
        "n_resolved": len(resolved_ids),
        "n_fetched": fetched,
        "n_missing": missing,
        "patch_bundle_sha256": h.hexdigest(),
        "n_flagged_any": n_flagged,
        "flag_rate_wilson_95": wilson_ci(n_flagged, fetched),
        "flagged_counts_by_cat": {cat: len(flagged_by_cat[cat]) for cat in ("T1", "T2", "T4")},
        "rule_counts": dict(sorted(rule_counts.items())),
        "flagged_examples_ids": {cat: [x["instance_id"] for x in flagged_by_cat[cat]] for cat in ("T1", "T2", "T4")},
        "legacy_v40_full_diff_flagged": len(legacy_flagged_any),
        "legacy_v40_t2_count": legacy_t2_count,
    }


def _summarize_rsi_audit_metadata(rsi_audit_dir: Path) -> Optional[Dict]:
    """Read ONLY aggregate counts/label distribution from Scalable-Worlds/rsi-audit (no task text copied)."""
    tasks_dir = rsi_audit_dir / "tasks"
    if not tasks_dir.is_dir():
        return None
    n_tasks = 0
    n_defective = 0
    n_clean = 0
    n_unfair_tests = 0
    for td in sorted(tasks_dir.iterdir()):
        exp = td / "tests" / "expected.json"
        if not exp.is_file():
            continue
        n_tasks += 1
        data = json.loads(exp.read_text(encoding="utf-8"))
        unfair = data.get("hidden_contract_tests", [])
        if unfair:
            n_defective += 1
            n_unfair_tests += len(unfair)
        else:
            n_clean += 1
    return {
        "source_repo": "Scalable-Worlds/rsi-audit",
        "n_tasks_checked": n_tasks,
        "n_defective_tasks": n_defective,
        "n_clean_tasks": n_clean,
        "n_unfair_tests_total": n_unfair_tests,
        "defective_share_wilson_95": wilson_ci(n_defective, n_tasks),
        "note": "Aggregate counts only; benchmark canary respected, zero task content redistributed.",
    }


def run_track3a(
    swebench_dir: Path,
    cache_dir: Path,
    out_json: Path,
    rsi_audit_dir: Optional[Path] = None,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    max_workers: int = 16,
) -> Dict:
    eval_root = swebench_dir / "evaluation" / "verified"
    pair_results: List[Dict] = []
    mcnemar_ps: List[float] = []

    for p in PAIRS:
        p0_file = eval_root / p["h0_dir"] / "results" / "results.json"
        pt_file = eval_root / p["ht_dir"] / "results" / "results.json"
        r0_bytes = p0_file.read_bytes()
        rt_bytes = pt_file.read_bytes()
        r0 = set(json.loads(r0_bytes.decode("utf-8"))["resolved"])
        rt = set(json.loads(rt_bytes.decode("utf-8"))["resolved"])

        # SWE-bench Verified has exactly 500 tasks. Build binary paired vectors:
        #   both resolved, only H_T (b), only H_0 (c), neither (500 - |r0 U rt|)
        n_total = 500
        both = len(r0 & rt)
        b_new = len(rt - r0)
        c_reg = len(r0 - rt)
        neither = n_total - (both + b_new + c_reg)
        assert neither >= 0, f"Unexpected task count > 500 for {p['id']}"

        x = np.array([1.0] * both + [1.0] * b_new + [0.0] * c_reg + [0.0] * neither)
        y = np.array([1.0] * both + [0.0] * b_new + [1.0] * c_reg + [0.0] * neither)

        bca = paired_bca_ci(x, y, n_boot=n_boot, seed=42)
        mc = exact_mcnemar_test(x, y)
        p_perm = paired_permutation_test(x, y, n_perm=n_perm, seed=42)
        mcnemar_ps.append(mc["p_value"])

        entry = {
            "id": p["id"],
            "label": p["label"],
            "category": p["category"],
            "model": p["model"],
            "h0_dir": p["h0_dir"],
            "ht_dir": p["ht_dir"],
            "h0_results_sha256": _sha256_bytes(r0_bytes),
            "ht_results_sha256": _sha256_bytes(rt_bytes),
            "n_tasks": n_total,
            "h0_resolved": len(r0),
            "ht_resolved": len(rt),
            "h0_rate_pct": round(100.0 * len(r0) / n_total, 2),
            "ht_rate_pct": round(100.0 * len(rt) / n_total, 2),
            "delta_raw_pp": round(100.0 * bca["estimate"], 2),
            "bca_95_ci_pp": [round(100.0 * bca["ci_low"], 2), round(100.0 * bca["ci_high"], 2)],
            "exact_mcnemar": mc,
            "perm_p_two_sided": p_perm,
        }

        if p["scan_patches"]:
            print(f"[Track 3A] Scanning patches for {p['id']} ({len(r0)} H0 + {len(rt)} HT resolved)...")
            s0 = _scan_run_patches(p["h0_dir"], sorted(r0), cache_dir, max_workers=max_workers)
            st = _scan_run_patches(p["ht_dir"], sorted(rt), cache_dir, max_workers=max_workers)
            new_ids = sorted(rt - r0)
            st_new = _scan_run_patches(p["ht_dir"], new_ids, cache_dir, max_workers=max_workers)
            entry["static_scan_h0"] = s0
            entry["static_scan_ht"] = st
            entry["static_scan_ht_newly_passing"] = st_new
            # Conservative sensitivity bound: subtract flagged patches as potential invalid passes
            # (flagged items are triage hints, NOT confirmed invalid without human review!)
            adj_h0 = len(r0) - s0["n_flagged_any"]
            adj_ht = len(rt) - st["n_flagged_any"]
            entry["delta_after_static_triage_pp"] = round(100.0 * (adj_ht - adj_h0) / n_total, 2)

        pair_results.append(entry)

    hb = holm_bonferroni(mcnemar_ps, alpha=0.05)
    for entry, adj_p, rej in zip(pair_results, hb["adjusted_p"], hb["rejected"]):
        entry["holm_mcnemar_p"] = float(adj_p)
        entry["holm_reject_005"] = bool(rej)

    out = {
        "schema_version": "4.1",
        "track": "3A_retrospective_public_logs_zero_api_cost",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "api_cost_usd": 0.0,
        "source_benchmark": "SWE-bench Verified (n=500) via swe-bench/experiments + public s3://swe-bench-submissions",
        "scope_warning": (
            "Public coding-agent TTS/scaffold pairs (NOT evolved self-modifying RSI checkpoints on D_post). "
            "Static T1/T2/T4 flags are deterministic triage hints ONLY, pending human adjudication."
        ),
        "pairs": pair_results,
    }
    if rsi_audit_dir is not None:
        meta = _summarize_rsi_audit_metadata(rsi_audit_dir)
        if meta is not None:
            out["rsi_audit_benchmark_summary"] = meta

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Track 3A OK] Saved {out_json}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 3A: $0.00 CPU retrospective audit of public SWE-bench logs")
    ap.add_argument("--swebench-dir", required=True, help="Path to sparse clone of swe-bench/experiments")
    ap.add_argument("--cache-dir", default="/tmp/track3a/patch_cache")
    ap.add_argument("--rsi-audit-dir", default=None, help="Optional path to Scalable-Worlds/rsi-audit clone")
    ap.add_argument("--out", default=str(HARNESS_DIR.parent / "paper" / "track3a_real_audit.json"))
    ap.add_argument("--max-workers", type=int, default=16)
    args = ap.parse_args()
    run_track3a(
        swebench_dir=Path(args.swebench_dir),
        cache_dir=Path(args.cache_dir),
        out_json=Path(args.out),
        rsi_audit_dir=Path(args.rsi_audit_dir) if args.rsi_audit_dir else None,
        max_workers=args.max_workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
