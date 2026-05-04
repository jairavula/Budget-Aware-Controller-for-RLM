import json
import time
import traceback
from pathlib import Path

import numpy as np
from src.rag.pipeline import vanilla_llm, rag
from src.rlm.fixed_depth import fixed_depth_rlm
from src.rlm.budget_aware import budget_aware_rlm
from src.evaluation.metrics import evaluate_result
from src.models.embeddings import embed_single
from configs.config import TOKEN_BUDGET, CONVERGENCE_THRESHOLD, MAX_RECURSION_DEPTH


def build_systems(epsilon=CONVERGENCE_THRESHOLD, budget_only=False):
    systems = {}
    if not budget_only:
        systems["vanilla_llm"] = vanilla_llm
        systems["rag"] = rag
        systems["fixed_depth_rlm"] = lambda q: fixed_depth_rlm(q, max_depth=MAX_RECURSION_DEPTH)
    systems[f"budget_aware_rlm_e{epsilon}"] = lambda q: budget_aware_rlm(
        q, token_budget=TOKEN_BUDGET, epsilon=epsilon, max_depth=MAX_RECURSION_DEPTH
    )
    return systems


def semantic_similarity(pred, answers):
    pred_emb = embed_single(pred)
    gt_embs = [embed_single(gt) for gt in answers]
    sims = [float(np.dot(pred_emb, gt) / (np.linalg.norm(pred_emb) * np.linalg.norm(gt) + 1e-9))
            for gt in gt_embs]
    return max(sims)


def best_metrics(result, answers):
    scored = [evaluate_result(result, gt) for gt in answers]
    best = max(scored, key=lambda m: m["f1"])
    best["semantic_similarity"] = semantic_similarity(result["answer"], answers)
    return best


def run_one(query, answers, system_fn):
    t0 = time.time()
    result = system_fn(query)
    elapsed = time.time() - t0

    metrics = best_metrics(result, answers)
    metrics["elapsed"] = round(elapsed, 2)
    metrics["answer"] = result["answer"]
    metrics["ground_truths"] = answers

    if "steps" in result:
        metrics["steps"] = result["steps"]
    if "budget_used" in result:
        metrics["budget_used"] = result["budget_used"]
        metrics["budget_limit"] = result["budget_limit"]

    return metrics


def aggregate(results):
    n = len(results)
    if n == 0:
        return {}
    avg = lambda k: sum(r.get(k, 0.0) for r in results) / n
    return {
        "n": n,
        "avg_exact_match": round(avg("exact_match"), 4),
        "avg_f1": round(avg("f1"), 4),
        "avg_semantic_similarity": round(avg("semantic_similarity"), 4),
        "avg_total_tokens": round(avg("total_tokens"), 1),
        "avg_cost_efficiency": round(avg("cost_efficiency"), 4),
        "avg_recursion_depth": round(avg("recursion_depth"), 2),
        "avg_elapsed": round(avg("elapsed"), 2),
    }


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()


def load_completed(jsonl_path):
    completed = set()
    if not jsonl_path.exists():
        return completed
    with open(jsonl_path) as f:
        for line in f:
            try:
                row = json.loads(line)
                if "system" in row and "sample_idx" in row and "f1" in row:
                    completed.add((row["system"], row["sample_idx"]))
            except json.JSONDecodeError:
                continue
    return completed


def aggregate_from_jsonl(jsonl_path, system_names):
    by_system = {name: [] for name in system_names}
    if not jsonl_path.exists():
        return by_system
    with open(jsonl_path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            system = row.get("system")
            if system in by_system and "f1" in row:
                by_system[system].append(row)
    return by_system


def write_summary(json_path, dataset_label, by_system):
    summary = {name: aggregate(rows) for name, rows in by_system.items()}
    save_data = {
        "dataset": dataset_label,
        "summary": summary,
        "per_query": {
            name: [{k: v for k, v in r.items() if k != "steps"} for r in rows]
            for name, rows in by_system.items()
        },
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(save_data, f, indent=2)


def print_summary(by_system, systems):
    print("\n" + "=" * 90)
    print(f"{'SYSTEM':30s} | {'n':>4s} | {'EM':>6s} | {'F1':>6s} | {'Sem':>6s} | {'Tokens':>8s} | {'Cost Eff':>9s} | {'Depth':>5s} | {'Time':>6s}")
    print("-" * 90)
    for name in systems:
        agg = aggregate(by_system[name])
        if agg:
            print(f"{name:30s} | {agg['n']:>4d} | {agg['avg_exact_match']:6.3f} | {agg['avg_f1']:6.3f} | "
                  f"{agg['avg_semantic_similarity']:6.3f} | {agg['avg_total_tokens']:8.1f} | "
                  f"{agg['avg_cost_efficiency']:9.4f} | {agg['avg_recursion_depth']:5.2f} | {agg['avg_elapsed']:6.1f}s")


def run_evaluation(samples, dataset_label, output_json, resume=False, epsilon=CONVERGENCE_THRESHOLD, budget_only=False):
    systems = build_systems(epsilon=epsilon, budget_only=budget_only)

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    results_jsonl = output_json.with_suffix(".jsonl")
    crashes_jsonl = output_json.with_suffix(".crashes.jsonl")

    completed = load_completed(results_jsonl) if resume else set()
    if completed:
        print(f"Resuming — skipping {len(completed)} already-completed (system, sample) pairs.")

    total_work = len(systems) * len(samples)
    completed_count = sum(1 for (s, _) in completed if s in systems)

    for sys_idx, (system_name, fn) in enumerate(systems.items()):
        sys_done = sum(1 for (s, _) in completed if s == system_name)
        sys_remaining = len(samples) - sys_done
        print(f"\n=== System {sys_idx+1}/{len(systems)}: {system_name} "
              f"({sys_remaining} samples remaining) ===")

        for i, sample in enumerate(samples):
            key = (system_name, i)
            if key in completed:
                continue

            overall_done = completed_count + 1
            pct = 100 * overall_done / total_work
            print(f"  [{i+1:>3}/{len(samples)}] overall: {overall_done}/{total_work} ({pct:.0f}%)", end=" ... ", flush=True)

            query = sample["question"]
            answers = sample["answers"]

            try:
                metrics = run_one(query, answers, fn)
                metrics["system"] = system_name
                metrics["sample_idx"] = i
                metrics["sample_id"] = sample["doc_id"]
                metrics["question"] = query
                append_jsonl(results_jsonl, metrics)
                completed_count += 1
                print(f"EM: {metrics['exact_match']} | F1: {metrics['f1']:.3f} | "
                      f"Sem: {metrics['semantic_similarity']:.3f} | "
                      f"tok: {metrics['total_tokens']:6d} | {metrics['elapsed']:.1f}s")
            except Exception as e:
                crash = {
                    "system": system_name,
                    "sample_idx": i,
                    "sample_id": sample["doc_id"],
                    "question": query[:300],
                    "exception_type": type(e).__name__,
                    "exception_msg": str(e),
                    "traceback": traceback.format_exc(),
                }
                append_jsonl(crashes_jsonl, crash)
                completed_count += 1
                print(f"CRASH {type(e).__name__}: {e}")

        by_system = aggregate_from_jsonl(results_jsonl, list(systems.keys()))
        write_summary(output_json, dataset_label, by_system)

    by_system = aggregate_from_jsonl(results_jsonl, list(systems.keys()))
    print_summary(by_system, systems)
    write_summary(output_json, dataset_label, by_system)

    print(f"\nResults JSON:    {output_json}")
    print(f"Streaming JSONL: {results_jsonl}")
    if crashes_jsonl.exists():
        crash_count = sum(1 for _ in open(crashes_jsonl))
        print(f"Crashes JSONL:   {crashes_jsonl}  ({crash_count} entries)")
