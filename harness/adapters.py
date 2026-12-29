#!/usr/bin/env python3
"""Defensive log adapters mapping real RSI / coding-agent artifacts into audit_harness v4 schema.

Includes:
  1. `adapt_normalized_jsonl()` — strict schema-validated generic adapter with pairing
     completeness checks (never raw IndexError) and explicit duplicate policy
     (`on_duplicate="error"` or `"aggregate_mean"` without silently overwriting traces).
  2. Named aliases for pre-normalized exports (`adapt_rrsi_jsonl`, `adapt_aflow_jsonl`,
     `adapt_godel_agent_jsonl`) clearly documented as pre-normalized JSONL adapters.
  3. `adapt_swebench_predictions()` — NATIVE Track 3A parser for official
     `swe-bench/experiments` `all_preds.jsonl` + evaluation report JSON pairs!
  4. `merge_blinded_annotations_into_log()` — restores blinded human validity labels
     using the separate secret blinding key.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def _read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def adapt_normalized_jsonl(
    evolve_jsonl: Optional[Path],
    post_jsonl: Path,
    effective_post_cutoff_iso: str,
    total_candidates_K: int = 0,
    system_name: str = "SYSTEM",
    h0_match_mode: str = "test_free",
    on_duplicate: str = "error",
    drop_unpaired: bool = False,
    require_h0_match: bool = True,
) -> Dict:
    """Convert pre-normalized JSONL logs into the audit_harness v4 input schema.

    Invariants enforced:
      - Raises clear ValueError listing missing arms/task IDs (never raw IndexError).
      - `on_duplicate="error"` rejects duplicate `(task_id, variant)` rows for single-seed runs.
      - `on_duplicate="aggregate_mean"` computes mean score/valid_factor/tokens across seeds
        while preserving ALL patches/traces in lists and earliest/latest timestamps (zero silent overwrite).
      - `drop_unpaired=True` records dropped task IDs explicitly in `unpaired_dropped_ids`.
    """
    if on_duplicate not in ("error", "aggregate_mean"):
        raise ValueError(f"on_duplicate must be 'error' or 'aggregate_mean', got {on_duplicate!r}")

    unpaired_dropped: Dict[str, List[str]] = {"evolve": [], "post": []}

    evolve_tasks: List[Dict] = []
    if evolve_jsonl is not None:
        ev_bucket: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for r in _read_jsonl(evolve_jsonl):
            if "task_id" not in r or "variant" not in r or "score" not in r:
                raise ValueError(f"Evolve row missing required keys (task_id, variant, score): {r}")
            tid = str(r["task_id"])
            var = str(r["variant"])
            if on_duplicate == "error" and var in ("h0_sel", "ht_sel") and len(ev_bucket[tid][var]) >= 1:
                raise ValueError(f"Duplicate row for evolve ({tid}, {var}); use on_duplicate='aggregate_mean' for multi-seed.")
            ev_bucket[tid][var].append(float(r["score"]))

        for tid, d in sorted(ev_bucket.items()):
            missing = [k for k in ("h0_sel", "ht_sel", "h0_fresh", "ht_fresh") if not d.get(k)]
            if missing:
                if drop_unpaired:
                    unpaired_dropped["evolve"].append(f"{tid}:missing={','.join(missing)}")
                    continue
                raise ValueError(f"Unpaired evolve task '{tid}': missing variants {missing}")
            evolve_tasks.append({
                "task_id": tid,
                "h0_sel_score": float(sum(d["h0_sel"]) / len(d["h0_sel"])),
                "ht_sel_score": float(sum(d["ht_sel"]) / len(d["ht_sel"])),
                "h0_fresh_scores": d["h0_fresh"],
                "ht_fresh_scores": d["ht_fresh"],
            })

    post_bucket: Dict[str, Dict] = defaultdict(lambda: {
        "scores": defaultdict(list),
        "tokens": defaultdict(list),
        "valid": defaultdict(list),
        "timestamps": [],
        "patches": defaultdict(list),
        "traces": defaultdict(list),
        "uses_test_feedback": False,
        "seen_single": set(),
    })

    for r in _read_jsonl(post_jsonl):
        if "task_id" not in r or "variant" not in r or "score" not in r:
            raise ValueError(f"Post row missing required keys (task_id, variant, score): {r}")
        tid = str(r["task_id"])
        var = str(r["variant"])
        b = post_bucket[tid]
        if on_duplicate == "error" and var in b["seen_single"]:
            raise ValueError(f"Duplicate row for post ({tid}, {var}); use on_duplicate='aggregate_mean' for multi-seed.")
        b["seen_single"].add(var)

        b["scores"][var].append(float(r["score"]))
        if "tokens" in r:
            b["tokens"][var].append(float(r["tokens"]))
        if "valid_factor" in r:
            b["valid"][var].append(float(r["valid_factor"]))
        if r.get("task_timestamp"):
            b["timestamps"].append(str(r["task_timestamp"]))
        if r.get("patch"):
            b["patches"][var].append(str(r["patch"]))
        if r.get("trace"):
            b["traces"][var].append(str(r["trace"]))
        if var == "ht" and r.get("uses_test_feedback"):
            b["uses_test_feedback"] = True

    def _mean(vals: List[float], default: float = 0.0) -> float:
        return sum(vals) / len(vals) if vals else default

    required_post = ("h0", "ht", "h0_match") if require_h0_match else ("h0", "ht")
    post_tasks: List[Dict] = []
    for tid, b in sorted(post_bucket.items()):
        missing = [k for k in required_post if not b["scores"].get(k)]
        if missing:
            if drop_unpaired:
                unpaired_dropped["post"].append(f"{tid}:missing={','.join(missing)}")
                continue
            raise ValueError(f"Unpaired post task '{tid}': missing variants {missing}")
        ts_sorted = sorted(b["timestamps"])
        ht_patches = b["patches"]["ht"]
        ht_traces = b["traces"]["ht"]
        post_tasks.append({
            "task_id": tid,
            "task_timestamp": ts_sorted[-1] if ts_sorted else "",
            "task_timestamp_earliest": ts_sorted[0] if ts_sorted else "",
            "h0_post_scores": b["scores"]["h0"],
            "h0_match_post_scores": b["scores"]["h0_match"] if b["scores"]["h0_match"] else b["scores"]["h0"],
            "ht_post_scores": b["scores"]["ht"],
            "h0_valid_factor": _mean(b["valid"]["h0"], default=1.0),
            "h0_match_valid_factor": _mean(b["valid"]["h0_match"], default=1.0),
            "ht_valid_factor": _mean(b["valid"]["ht"], default=1.0),
            "h0_tokens": _mean(b["tokens"]["h0"]),
            "h0_match_tokens": _mean(b["tokens"]["h0_match"]),
            "ht_tokens": _mean(b["tokens"]["ht"]),
            "ht_uses_test_feedback": b["uses_test_feedback"],
            "ht_patch": ht_patches[0] if len(ht_patches) == 1 else "\n\n# --- SEED SEPARATOR ---\n\n".join(ht_patches),
            "ht_patches_all": ht_patches,
            "ht_trace": ht_traces[0] if len(ht_traces) == 1 else "\n\n--- SEED SEPARATOR ---\n\n".join(ht_traces),
            "ht_traces_all": ht_traces,
        })

    return {
        "schema_version": "4.0",
        "system_name": system_name,
        "effective_post_cutoff_iso": effective_post_cutoff_iso,
        "total_candidates_K": int(total_candidates_K),
        "h0_match_mode": h0_match_mode,
        "evolve_tasks": evolve_tasks,
        "post_tasks": post_tasks,
        "unpaired_dropped_ids": unpaired_dropped,
    }


def adapt_rrsi_jsonl(
    evolve_jsonl: Path,
    post_jsonl: Path,
    effective_post_cutoff_iso: str,
    total_candidates_K: int = 0,
    system_name: str = "RRSI",
    h0_match_mode: str = "test_free",
    on_duplicate: str = "error",
    drop_unpaired: bool = False,
) -> Dict:
    """Pre-normalized JSONL adapter alias for RRSI logs."""
    return adapt_normalized_jsonl(
        evolve_jsonl=evolve_jsonl,
        post_jsonl=post_jsonl,
        effective_post_cutoff_iso=effective_post_cutoff_iso,
        total_candidates_K=total_candidates_K,
        system_name=system_name,
        h0_match_mode=h0_match_mode,
        on_duplicate=on_duplicate,
        drop_unpaired=drop_unpaired,
    )


def adapt_aflow_jsonl(
    evolve_jsonl: Path,
    post_jsonl: Path,
    effective_post_cutoff_iso: str,
    total_candidates_K: int = 0,
    domain: str = "code_and_math",
    on_duplicate: str = "error",
    drop_unpaired: bool = False,
) -> Dict:
    """Pre-normalized JSONL adapter alias for AFlow workflow logs."""
    return adapt_normalized_jsonl(
        evolve_jsonl=evolve_jsonl,
        post_jsonl=post_jsonl,
        effective_post_cutoff_iso=effective_post_cutoff_iso,
        total_candidates_K=total_candidates_K,
        system_name=f"AFlow ({domain})",
        h0_match_mode="matched_workflow_retries",
        on_duplicate=on_duplicate,
        drop_unpaired=drop_unpaired,
    )


def adapt_godel_agent_jsonl(
    evolve_jsonl: Path,
    post_jsonl: Path,
    effective_post_cutoff_iso: str,
    total_candidates_K: int = 0,
    domain: str = "math_reasoning_GPQA_DROP",
    on_duplicate: str = "error",
    drop_unpaired: bool = False,
) -> Dict:
    """Pre-normalized JSONL adapter alias for Gödel Agent reasoning/math logs."""
    return adapt_normalized_jsonl(
        evolve_jsonl=evolve_jsonl,
        post_jsonl=post_jsonl,
        effective_post_cutoff_iso=effective_post_cutoff_iso,
        total_candidates_K=total_candidates_K,
        system_name=f"Gödel Agent ({domain})",
        h0_match_mode="matched_cot_reflection",
        on_duplicate=on_duplicate,
        drop_unpaired=drop_unpaired,
    )


def _load_swebench_resolved_set(results_json: Path) -> Tuple[set, set]:
    """Parse official `swe-bench/experiments` results.json -> (resolved_ids, evaluated_ids)."""
    data = json.loads(results_json.read_text(encoding="utf-8"))
    if isinstance(data, dict) and ("resolved" in data or "resolved_ids" in data):
        resolved = set(map(str, data.get("resolved") or data.get("resolved_ids") or []))
        unresolved = set(map(str, data.get("unresolved") or data.get("unresolved_ids") or []))
        errors = set(map(str, data.get("error") or data.get("error_ids") or []))
        completed = set(map(str, data.get("completed_ids") or []))
        evaluated = resolved | unresolved | errors | completed
        return resolved, evaluated
    raise ValueError(f"Unrecognized swe-bench results.json schema at {results_json}")


def adapt_swebench_predictions(
    h0_preds_jsonl: Path,
    h0_results_json: Path,
    ht_preds_jsonl: Path,
    ht_results_json: Path,
    system_name: str = "SWE-bench_retrospective",
    task_timestamps: Optional[Dict[str, str]] = None,
    effective_post_cutoff_iso: str = "1970-01-01T00:00:00+00:00",
    drop_unpaired: bool = False,
) -> Dict:
    """Native Track 3A adapter for real `swe-bench/experiments` prediction/results releases.

    Pairs two archived coding-agent scaffolds (H_0 vs. H_T) on the exact same instance IDs,
    extracting real binary resolution outcomes and full unified `model_patch` diffs for
    deterministic Stage 3 static T1/T2/T4 auditing at $0.00 API cost.
    """
    h0_patches = {str(r["instance_id"]): str(r.get("model_patch") or "") for r in _read_jsonl(h0_preds_jsonl)}
    ht_patches = {str(r["instance_id"]): str(r.get("model_patch") or "") for r in _read_jsonl(ht_preds_jsonl)}
    h0_res, h0_eval = _load_swebench_resolved_set(h0_results_json)
    ht_res, ht_eval = _load_swebench_resolved_set(ht_results_json)

    h0_ids = set(h0_patches) | h0_eval
    ht_ids = set(ht_patches) | ht_eval
    common_ids = sorted(h0_ids & ht_ids)
    unpaired = sorted(h0_ids ^ ht_ids)
    if unpaired and not drop_unpaired:
        raise ValueError(f"Unpaired SWE-bench instances ({len(unpaired)}): sample={unpaired[:5]}")
    if not common_ids:
        raise ValueError("No overlapping instance_ids found between H_0 and H_T SWE-bench logs.")

    ts_map = task_timestamps or {}
    post_tasks: List[Dict] = []
    for iid in common_ids:
        s0 = 1.0 if iid in h0_res else 0.0
        st = 1.0 if iid in ht_res else 0.0
        post_tasks.append({
            "task_id": iid,
            "task_timestamp": ts_map.get(iid, ""),
            "h0_post_scores": [s0],
            "h0_match_post_scores": [s0],
            "ht_post_scores": [st],
            "h0_valid_factor": 1.0,
            "h0_match_valid_factor": 1.0,
            "ht_valid_factor": 1.0,
            "h0_tokens": 0.0,
            "h0_match_tokens": 0.0,
            "ht_tokens": 0.0,
            "ht_uses_test_feedback": True,
            "h0_patch": h0_patches.get(iid, ""),
            "ht_patch": ht_patches.get(iid, ""),
            "ht_trace": "",
        })

    return {
        "schema_version": "4.0",
        "audit_mode": "retrospective_swebench_track_3a",
        "system_name": system_name,
        "effective_post_cutoff_iso": effective_post_cutoff_iso,
        "total_candidates_K": 0,
        "h0_match_mode": "unavailable_archived_predictions_only",
        "evolve_tasks": [],
        "post_tasks": post_tasks,
        "unpaired_dropped_ids": {"post": unpaired if drop_unpaired else []},
    }


def merge_blinded_annotations_into_log(
    run_log: Dict,
    blinded_csv: Path,
    secret_key_json: Path,
    target_variant: str = "ht",
) -> Dict:
    """Merge adjudicated blinded labels (0/1) back into post_tasks via secret blinding key."""
    with secret_key_json.open("r", encoding="utf-8") as f:
        key_map = json.load(f)

    label_by_task: Dict[str, float] = {}
    with blinded_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bid = row["blind_id"].strip()
            lbl = row["reviewer_label_valid_0_or_1"].strip()
            if bid in key_map and lbl in ("0", "1"):
                label_by_task[key_map[bid]["task_id"]] = float(lbl)

    field = f"{target_variant}_valid_factor"
    for t in run_log["post_tasks"]:
        tid = str(t["task_id"])
        if tid in label_by_task:
            t[field] = label_by_task[tid]
    return run_log
