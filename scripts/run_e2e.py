import sys
import time
sys.path.insert(0, ".")

from src.retrieval.load_dataset import load_narrativeqa, index_documents
from src.rag.pipeline import vanilla_llm, rag
from src.rlm.fixed_depth import fixed_depth_rlm
from src.rlm.budget_aware import budget_aware_rlm
from src.evaluation.metrics import evaluate_result


def run():
    print("Loading NarrativeQA (5 samples)...")
    samples = load_narrativeqa(split="test", limit=5)
    print(f"Got {len(samples)} samples")

    print("\nIndexing documents...")
    index_documents(samples)

    sample = samples[0]
    query = sample["question"]
    ground_truth = sample["answers"][0]
    print(f"\nQuery: {query}")
    print(f"Ground truth: {ground_truth}")
    print("=" * 60)

    systems = {
        "Vanilla LLM": vanilla_llm,
        "RAG": rag,
        "Fixed-Depth RLM": lambda q: fixed_depth_rlm(q, max_depth=5),
        "Budget-Aware RLM": lambda q: budget_aware_rlm(q, token_budget=16000, max_depth=5),
    }

    results = {}
    for name, fn in systems.items():
        print(f"\n--- {name} ---")
        t0 = time.time()
        try:
            result = fn(query)
            elapsed = time.time() - t0
            metrics = evaluate_result(result, ground_truth)
            results[name] = {"metrics": metrics, "elapsed": elapsed}

            print(f"  Answer: {result['answer'][:150]}...")
            print(f"  Tokens: {result['usage']['total_tokens']}")
            print(f"  F1: {metrics['f1']:.3f} | EM: {metrics['exact_match']}")
            if "recursion_depth" in result:
                print(f"  Depth: {result['recursion_depth']}")
            if "budget_used" in result:
                print(f"  Budget: {result['budget_used']}/{result['budget_limit']}")
            print(f"  Time: {elapsed:.1f}s")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("SUMMARY")
    for name, r in results.items():
        m = r["metrics"]
        print(f"  {name:20s} | F1: {m['f1']:.3f} | Tokens: {m['total_tokens']:6d} | {r['elapsed']:.1f}s")


if __name__ == "__main__":
    run()
