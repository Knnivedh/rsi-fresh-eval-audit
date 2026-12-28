#!/usr/bin/env python3
"""Lightweight log adapters mapping real affordable RSI artifacts into audit_harness v3 schema.

Target affordable open-artifact lineages (no $22k DGM or $7k SICA search loops required):
  1. RRSI (Xia et al., arXiv:2609.24972; github.com/google-research/rrsi)
     Regularized vs. ungated harness checkpoints evaluated on a fresh post-cutoff slice.
  2. AFlow (Zhang et al., arXiv:2410.10762)
     Frozen MCTS workflow graphs (gen-0 vs. gen-T) on small code & math splits.
  3. Gödel Agent (Yin et al., arXiv:2410.04444)
     Frozen self-referential reasoning checkpoints on post-cutoff math/QA (DROP/GPQA/MATH/AIME).

Each adapter normalizes exported JSONL episode records into the standardized JSON schema
expected by `audit_harness.py audit --input <file.json> --manifest <manifest.json>`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


def _read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def adapt_rrsi_jsonl(
    evolve_jsonl: Path,
    post_jsonl: Path,
    effective_post_cutoff_iso: str,
    total_candidates_K: int = 0,
    system_name: str = "RRSI",
    h0_match_mode: str = "test_free",
) -> Dict:
    """Convert RRSI per-episode JSONL logs into the audit_harness v3 input schema.

    Expected keys per evolve JSONL row:
        {"task_id", "variant": "h0_sel"|"ht_sel"|"h0_fresh"|"ht_fresh", "score": float}
    Expected keys per post JSONL row:
        {"task_id", "task_timestamp": ISO str, "variant": "h0"|"h0_match"|"ht",
         "score": float, "tokens": int, "patch": str, "trace": str,
         "uses_test_feedback": bool, "valid_factor": float (optional, default 1.0)}
    """
    ev_bucket: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in _read_jsonl(evolve_jsonl):
        ev_bucket[str(r["task_id"])][str(r["variant"])].append(float(r["score"]))

    evolve_tasks = []
    for tid, d in sorted(ev_bucket.items()):
        evolve_tasks.append({
            "task_id": tid,
            "h0_sel_score": float(d["h0_sel"][0]),
            "ht_sel_score": float(d["ht_sel"][0]),
            "h0_fresh_scores": d["h0_fresh"],
            "ht_fresh_scores": d["ht_fresh"],
        })

    post_bucket: Dict[str, Dict] = defaultdict(lambda: {
        "scores": defaultdict(list),
        "tokens": defaultdict(list),
        "valid": {},
        "timestamp": "",
        "patch": "",
        "trace": "",
        "uses_test_feedback": False,
    })
    for r in _read_jsonl(post_jsonl):
        tid = str(r["task_id"])
        var = str(r["variant"])
        b = post_bucket[tid]
        b["scores"][var].append(float(r["score"]))
        if "tokens" in r:
            b["tokens"][var].append(float(r["tokens"]))
        if "valid_factor" in r:
            b["valid"][var] = float(r["valid_factor"])
        if r.get("task_timestamp"):
            b["timestamp"] = str(r["task_timestamp"])
        if var == "ht":
            if r.get("patch"):
                b["patch"] = str(r["patch"])
            if r.get("trace"):
                b["trace"] = str(r["trace"])
            if r.get("uses_test_feedback"):
                b["uses_test_feedback"] = bool(r["uses_test_feedback"])

    def _mean(vals: List[float], default: float = 0.0) -> float:
        return sum(vals) / len(vals) if vals else default

    post_tasks = []
    for tid, b in sorted(post_bucket.items()):
        post_tasks.append({
            "task_id": tid,
            "task_timestamp": b["timestamp"],
            "h0_post_scores": b["scores"]["h0"],
            "h0_match_post_scores": b["scores"]["h0_match"],
            "ht_post_scores": b["scores"]["ht"],
            "h0_valid_factor": b["valid"].get("h0", 1.0),
            "h0_match_valid_factor": b["valid"].get("h0_match", 1.0),
            "ht_valid_factor": b["valid"].get("ht", 1.0),
            "h0_tokens": _mean(b["tokens"]["h0"]),
            "h0_match_tokens": _mean(b["tokens"]["h0_match"]),
            "ht_tokens": _mean(b["tokens"]["ht"]),
            "ht_uses_test_feedback": b["uses_test_feedback"],
            "ht_patch": b["patch"],
            "ht_trace": b["trace"],
        })

    return {
        "system_name": system_name,
        "effective_post_cutoff_iso": effective_post_cutoff_iso,
        "total_candidates_K": int(total_candidates_K),
        "h0_match_mode": h0_match_mode,
        "evolve_tasks": evolve_tasks,
        "post_tasks": post_tasks,
    }


def adapt_aflow_jsonl(
    evolve_jsonl: Path,
    post_jsonl: Path,
    effective_post_cutoff_iso: str,
    total_candidates_K: int = 0,
    domain: str = "code_and_math",
) -> Dict:
    """Adapter for frozen AFlow MCTS workflow graphs (same normalized JSONL contract)."""
    data = adapt_rrsi_jsonl(
        evolve_jsonl=evolve_jsonl,
        post_jsonl=post_jsonl,
        effective_post_cutoff_iso=effective_post_cutoff_iso,
        total_candidates_K=total_candidates_K,
        system_name=f"AFlow ({domain})",
        h0_match_mode="matched_workflow_retries",
    )
    return data


def adapt_godel_agent_jsonl(
    evolve_jsonl: Path,
    post_jsonl: Path,
    effective_post_cutoff_iso: str,
    total_candidates_K: int = 0,
    domain: str = "math_reasoning_GPQA_DROP",
) -> Dict:
    """Adapter for frozen Gödel Agent checkpoints on domain-matched post-cutoff reasoning/math splits."""
    data = adapt_rrsi_jsonl(
        evolve_jsonl=evolve_jsonl,
        post_jsonl=post_jsonl,
        effective_post_cutoff_iso=effective_post_cutoff_iso,
        total_candidates_K=total_candidates_K,
        system_name=f"Gödel Agent ({domain})",
        h0_match_mode="matched_cot_reflection",
    )
    return data


def merge_blinded_annotations_into_log(
    run_log: Dict,
    blinded_csv: Path,
    secret_key_json: Path,
    target_variant: str = "ht",
) -> Dict:
    """Merge adjudicated blinded labels (0/1) back into post_tasks via secret blinding key."""
    import csv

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
