# ECE 5424 Capstone — Budget-Aware RLM

## Requirements

```
pip install -r requirements.txt
```

Python 3.11+. All services run in Docker or via vLLM externally.

---

## Infrastructure

### docker-compose.yml

Runs two services:

- **pgvector** — PostgreSQL with the pgvector extension on port 5433. Used as the vector database for chunk storage and similarity search.
- **vllm-qwen25** — vLLM serving Qwen2.5-32B-Instruct on port 8004 via an OpenAI-compatible API. Requires GPU 1 and the model weights at `/models/huggingface/`.

```bash
docker compose up -d                  # start everything
docker compose up -d vllm-qwen25     # start just the LLM
docker compose down                   # stop
```

The embedding model (embeddinggemma-300m) runs separately as part of another compose project on port 8003.

### configs/config.py

All configuration lives here — LLM endpoint, embedding endpoint, database connection, and hyperparameters (chunk size, top-k, token budget, convergence threshold). Environment variables override defaults.

---

## Scripts

**scripts/setup_db.sh / teardown_db.sh** — start and stop the pgvector container.

**scripts/validate.py** — smoke test. Checks LLM, embeddings, chunker, and DB connection all work.

**scripts/run_e2e.py** — end-to-end test on 5 samples. Loads a few NarrativeQA samples, indexes them, runs one query through all 4 systems, and prints F1/token results.

**scripts/run_evaluation.py** — full evaluation harness.

```bash
python scripts/run_evaluation.py --samples 50 --output results/out.json
python scripts/run_evaluation.py --samples 50 --skip-index --output results/out.json  # skip re-indexing
```

---

## Source

**src/models/llm.py** — wraps the vLLM OpenAI-compatible API. Single `generate()` function. Handles prompt truncation if context exceeds the model's token limit.

**src/models/embeddings.py** — wraps the embedding model API. `embed_texts()` for batches, `embed_single()` for one string.

**src/retrieval/chunker.py** — splits document text into overlapping word-level chunks.

**src/retrieval/vectordb.py** — pgvector helpers: `init_db()`, `insert_chunks()`, `similarity_search()`. Uses HNSW index for cosine similarity search.

**src/retrieval/load_dataset.py** — loads NarrativeQA from HuggingFace and indexes documents into the vector DB.

**src/rag/pipeline.py** — `vanilla_llm()` and `rag()` implementations.

**src/rlm/fixed_depth.py** — fixed-depth recursive retrieval baseline.

**src/rlm/budget_aware.py** — proposed budget-aware recursion controller. Stops on token budget or semantic convergence.

**src/evaluation/metrics.py** — EM, F1, cost efficiency, and `evaluate_result()`.

---

## Results

Evaluation outputs are saved to `results/`. Figures are in `figures/`.
