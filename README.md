# ECE 5424 Capstone — Budget-Aware RLM

Budget-Aware Recursive Language Model for open-domain QA — ECE 5424 Capstone, Virginia Tech.

## Requirements

- Python 3.11+
- Docker (for pgvector)
- An OpenAI-compatible LLM API endpoint
- An OpenAI-compatible embedding model endpoint (768-dim output)

## Setup

**1. Install dependencies**
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. Start the vector database**
```bash
docker compose up -d
```

**3. Configure model endpoints**
```bash
export LLM_BASE_URL=http://your-llm-host/v1
export LLM_API_KEY=your-key
export EMBED_BASE_URL=http://your-embedding-host/v1
export EMBED_API_KEY=your-key
```

All other defaults are in `configs/config.py`.

**4. Download datasets**
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('deepmind/narrativeqa', repo_type='dataset')"
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('THUDM/LongBench', 'data.zip', repo_type='dataset')"
```

**5. Validate**
```bash
python scripts/validate.py
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:8002/v1` | LLM API endpoint |
| `LLM_API_KEY` | `qwen-key` | LLM API key |
| `EMBED_BASE_URL` | `http://localhost:8003/v1` | Embedding model endpoint |
| `EMBED_API_KEY` | `embedding-key` | Embedding API key |
| `PG_PORT` | `5433` | PostgreSQL port |
| `TOKEN_BUDGET` | `16000` | Max tokens per query |
| `CONVERGENCE_THRESHOLD` | `0.05` | Default epsilon |
| `MAX_RECURSION_DEPTH` | `5` | Max recursion depth |

## Running Evaluation

**NarrativeQA**
```bash
python scripts/run_evaluation.py --samples 500 --epsilon 0.01 --output results/narrativeqa_500.json
```

**Qasper**
```bash
python scripts/run_longbench.py --task qasper --samples 200 --epsilon 0.01 --output results/qasper_500.json
```

Flags: `--skip-index` (skip re-indexing), `--resume` (continue interrupted run), `--budget-only` (skip baselines, run one epsilon variant).

## Results

Pre-computed results are in `results/`. `insights.json` contains structured data for all plots and tables.

## Project Structure

```
configs/            configuration
src/
  models/           LLM and embedding wrappers
  retrieval/        chunker, vector DB, dataset loaders
  rag/              vanilla LLM and RAG pipeline
  rlm/              fixed-depth and budget-aware RLM
  evaluation/       metrics and evaluation runner
scripts/
  validate.py       smoke test
  run_e2e.py        5-sample end-to-end test
  run_evaluation.py NarrativeQA evaluation
  run_longbench.py  Qasper/LongBench evaluation
results/            evaluation outputs
figures/            plots
```
