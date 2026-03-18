import sys
import json
import time
import argparse
from pathlib import Path
sys.path.insert(0, ".")

from src.retrieval.load_dataset import load_narrativeqa, index_documents
from src.rag.pipeline import vanilla_llm, rag
from src.rlm.fixed_depth import fixed_depth_rlm
from src.rlm.budget_aware import budget_aware_rlm
from src.evaluation.metrics import evaluate_result

SYSTEMS = {
    "vanilla_llm": vanilla_llm,
    "rag": rag,
    "fixed_depth_rlm": lambda q: fixed_depth_rlm(q, max_depth=5),
    "budget_aware_rlm": lambda q: budget_aware_rlm(q, token_budget=16000, max_depth=5),
}


def run_sample(query, ground_truth, system_fn):
    t0 = time.time()
    result = system_fn(query)
    elapsed = time.time() - t0

    metrics = evaluate_result(result, ground_truth)
    metrics["elapsed"] = round(elapsed, 2)
    metrics["answer"] = result["answer"]
    metrics["ground_truth"] = ground_truth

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
    avg = lambda k: sum(r[k] for r in results) / n
    return {
        "n": n,
        "avg_exact_match": round(avg("exact_match"), 4),
        "avg_f1": round(avg("f1"), 4),
        "avg_total_tokens": round(avg("total_tokens"), 1),
        "avg_cost_efficiency": round(avg("cost_efficiency"), 4),
        "avg_recursion_depth": round(avg("recursion_depth"), 2),
        "avg_elapsed": round(avg("elapsed"), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--output", type=str, default="data/eval_results.json")
    args = parser.parse_args()

    print(f"Loading NarrativeQA ({args.samples} samples)...")
    samples = load_narrativeqa(split="test", limit=args.samples)

    if not args.skip_index:
        print(f"Indexing {len(samples)} samples...")
        index_documents(samples)

    all_results = {name: [] for name in SYSTEMS}

    for i, sample in enumerate(samples):
        query = sample["question"]
        ground_truth = sample["answers"][0]
        print(f"\n[{i+1}/{len(samples)}] {query[:80]}...")

        for name, fn in SYSTEMS.items():
            try:
                metrics = run_sample(query, ground_truth, fn)
                all_results[name].append(metrics)
                print(f"  {name:20s} | F1: {metrics['f1']:.3f} | tokens: {metrics['total_tokens']:6d} | {metrics['elapsed']:.1f}s")
            except Exception as e:
                print(f"  {name:20s} | ERROR: {e}")

    # print summary table
    print("\n" + "=" * 70)
    print(f"{'SYSTEM':20s} | {'EM':>6s} | {'F1':>6s} | {'Tokens':>8s} | {'Cost Eff':>9s} | {'Depth':>5s} | {'Time':>6s}")
    print("-" * 70)

    summary = {}
    for name in SYSTEMS:
        agg = aggregate(all_results[name])
        summary[name] = agg
        if agg:
            print(f"{name:20s} | {agg['avg_exact_match']:6.3f} | {agg['avg_f1']:6.3f} | "
                  f"{agg['avg_total_tokens']:8.1f} | {agg['avg_cost_efficiency']:9.4f} | "
                  f"{agg['avg_recursion_depth']:5.2f} | {agg['avg_elapsed']:6.1f}s")

    # save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_data = {"summary": summary, "per_query": {}}
    for name in SYSTEMS:
        save_data["per_query"][name] = [
            {k: v for k, v in r.items() if k != "steps"}
            for r in all_results[name]
        ]

    with open(output_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
