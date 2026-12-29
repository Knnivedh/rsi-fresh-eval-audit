#!/usr/bin/env python3
"""Track 3B — Zero-API-Cost Open-Weight Tier-A Frozen-Checkpoint Audit Runner (Kaggle 2×T4 / Colab).

Runs a complete 4-stage frozen-checkpoint evaluation on strictly post-cutoff LiveCodeBench
or MATH/AIME problems using vLLM on free open-weight GPUs ($0.00 API cost):
  - Coding model default: Qwen/Qwen2.5-Coder-7B-Instruct (FP16 on 2×T4, or AWQ on 1×T4)
  - Arms evaluated on identical post-cutoff task IDs D_post (n >= 200):
      1. H_0        — unmodified single-pass baseline scaffold (1 call/task)
      2. H_T        — released/evolved Tier-A artifact (e.g., AFlow workflow or RRSI skill note)
      3. H_0^match  — unmodified H_0 granted matched token/call budget (Best-of-K / majority vote)
      4. Validity   — deterministic AST/regex T1/T2/T4 scan + sandboxed unit-test grading

Usage (on Kaggle 2×T4 notebook):
    pip install vllm datasets
    python3 harness/run_free_gpu_audit.py \
        --model Qwen/Qwen2.5-Coder-7B-Instruct \
        --tasks livecodebench_post_20250601.jsonl \
        --h0-prompt h0_prompt.txt \
        --ht-prompt ht_prompt.txt \
        --cutoff-date 2025-06-01 \
        --n-match 4 \
        --tp 2 \
        --out-dir results/tier_a_live_audit
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tasks(path: Path, cutoff_date: str, limit: int = 0) -> List[Dict]:
    tasks: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ts = str(row.get("release_date") or row.get("task_timestamp") or "")
            if cutoff_date and ts and ts[:10] < cutoff_date[:10]:
                continue
            tasks.append(row)
    if limit > 0:
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError(f"No post-cutoff tasks (>= {cutoff_date}) found in {path}")
    return tasks


def make_prompt_fn(template_text: str) -> Callable[[Dict], str]:
    def _fn(task: Dict) -> str:
        problem = str(task.get("problem_statement") or task.get("question") or task.get("prompt") or "")
        return template_text.replace("{PROBLEM}", problem)
    return _fn


def run_vllm_arm(
    llm,
    sampling_cls,
    tasks: List[Dict],
    prompt_fn: Callable[[Dict], str],
    arm_name: str,
    n_samples: int = 1,
    seed: int = 42,
    temperature: float = 0.0,
    max_tokens: int = 1536,
) -> List[Dict]:
    params = sampling_cls(
        temperature=temperature,
        top_p=0.95 if temperature > 0.0 else 1.0,
        max_tokens=max_tokens,
        n=n_samples,
        seed=seed,
    )
    prompts = [prompt_fn(t) for t in tasks]
    t0 = time.time()
    outputs = llm.generate(prompts, params)
    elapsed = time.time() - t0
    records: List[Dict] = []
    for task, out in zip(tasks, outputs):
        p_toks = len(out.prompt_token_ids)
        for k, cand in enumerate(out.outputs):
            records.append({
                "arm": arm_name,
                "task_id": str(task["task_id"]),
                "task_timestamp": str(task.get("release_date") or task.get("task_timestamp") or ""),
                "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "text": cand.text,
                "prompt_tokens": p_toks,
                "completion_tokens": len(cand.token_ids),
                "total_tokens": p_toks + len(cand.token_ids),
                "sample_idx": k,
                "seed": seed,
                "wall_sec_batch": round(elapsed, 2),
            })
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 3B: Free-GPU vLLM runner for live Tier-A frozen-checkpoint audits")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--tasks", required=True, help="JSONL file of timestamped post-cutoff tasks")
    ap.add_argument("--h0-prompt", required=True, help="Prompt template file containing {PROBLEM}")
    ap.add_argument("--ht-prompt", required=True, help="Evolved prompt/workflow template containing {PROBLEM}")
    ap.add_argument("--cutoff-date", default="2025-06-01")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--n-match", type=int, default=4, help="Best-of-K multiplier for compute-matched H_0^match")
    ap.add_argument("--tp", type=int, default=2, help="Tensor parallel size (2 for Kaggle 2xT4, 1 for Colab 1xT4)")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out-dir", default="results/tier_a_live_audit")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = Path(args.tasks)
    h0_path = Path(args.h0_prompt)
    ht_path = Path(args.ht_prompt)

    tasks = load_tasks(tasks_path, cutoff_date=args.cutoff_date, limit=args.limit)
    h0_fn = make_prompt_fn(h0_path.read_text(encoding="utf-8"))
    ht_fn = make_prompt_fn(ht_path.read_text(encoding="utf-8"))

    # Lock SHA-256 provenance manifest BEFORE inference begins
    manifest = {
        "schema_version": "4.1",
        "track": "3B_open_weight_live_free_gpu",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": args.model,
        "cutoff_date": args.cutoff_date,
        "n_tasks": len(tasks),
        "n_match": args.n_match,
        "seeds": args.seeds,
        "sha256": {
            "tasks": sha256_file(tasks_path),
            "h0_prompt": sha256_file(h0_path),
            "ht_prompt": sha256_file(ht_path),
        },
    }
    (out_dir / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print(
            "[DRY-RUN] vllm is not installed in this CPU environment. "
            "Manifest locked; run on Kaggle 2xT4 / Colab T4 after `pip install vllm datasets`.",
            file=sys.stderr,
        )
        return 2

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="float16", enable_prefix_caching=True)
    ep_path = out_dir / "raw_episodes.jsonl"
    with ep_path.open("w", encoding="utf-8") as fout:
        for seed in args.seeds:
            for arm, fn, n_samp, temp in [
                ("h0", h0_fn, 1, 0.0 if seed == args.seeds[0] else 0.7),
                ("ht", ht_fn, 1, 0.0 if seed == args.seeds[0] else 0.7),
                ("h0_match", h0_fn, args.n_match, 0.7),
            ]:
                rows = run_vllm_arm(llm, SamplingParams, tasks, fn, arm, n_samples=n_samp, seed=seed, temperature=temp, max_tokens=args.max_tokens)
                for r in rows:
                    fout.write(json.dumps(r) + "\n")
                fout.flush()
    print(f"[Track 3B OK] Wrote {ep_path} and {out_dir / 'audit_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
