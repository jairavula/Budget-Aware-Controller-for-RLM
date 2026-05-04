import sys
import argparse
from pathlib import Path
sys.path.insert(0, ".")

from src.retrieval.load_dataset import load_longbench, index_documents, LONGBENCH_TASKS
from src.retrieval.vectordb import clear_db
from src.evaluation.runner import run_evaluation
from configs.config import CONVERGENCE_THRESHOLD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=LONGBENCH_TASKS, default="qasper")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--epsilon", type=float, default=CONVERGENCE_THRESHOLD)
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--reset-db", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget-only", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    eps_str = f"{args.epsilon:g}"
    output = Path(args.output) if args.output else Path(f"results/longbench_{args.task}_{args.samples}samples_e{eps_str}.json")

    print(f"Loading {args.task} ({args.samples} samples)...")
    samples = load_longbench(task=args.task, limit=args.samples)

    if args.reset_db:
        print("Resetting chunks table...")
        clear_db()

    if not args.skip_index:
        print(f"Indexing {len(samples)} samples...")
        index_documents(samples)

    run_evaluation(samples, f"longbench-{args.task}", output, resume=args.resume, epsilon=args.epsilon,
                   budget_only=args.budget_only)


if __name__ == "__main__":
    main()
