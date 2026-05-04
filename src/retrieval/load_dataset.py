import glob
import json
import os
import zipfile
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from src.retrieval.chunker import chunk_document
from src.retrieval.vectordb import init_db, insert_chunks

LONGBENCH_TASKS = ["narrativeqa", "qasper", "multifieldqa_en"]

_HF_CACHE = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface/hub"))
_NARRATIVEQA_CACHE = os.path.join(_HF_CACHE, "datasets--deepmind--narrativeqa/snapshots/*/data")


def load_narrativeqa(split="test", limit=None):
    shards = sorted(glob.glob(f"{_NARRATIVEQA_CACHE}/{split}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No NarrativeQA {split} parquet shards found in cache")

    samples = []
    for path in shards:
        table = pq.read_table(path).to_pydict()
        for i in range(len(table["question"])):
            samples.append({
                "question": table["question"][i]["text"],
                "answers": [a["text"] for a in table["answers"][i]],
                "doc_id": table["document"][i]["id"],
                "doc_text": table["document"][i]["text"],
            })
            if limit and len(samples) >= limit:
                return samples
    return samples


def load_longbench(task="qasper", limit=None):
    if task not in LONGBENCH_TASKS:
        raise ValueError(f"task must be one of {LONGBENCH_TASKS}")
    zip_path = hf_hub_download(
        repo_id="THUDM/LongBench",
        repo_type="dataset",
        filename="data.zip",
    )
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        with z.open(f"data/{task}.jsonl") as f:
            for line in f:
                rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]
    samples = []
    for row in rows:
        samples.append({
            "question": row["input"],
            "answers": list(row["answers"]),
            "doc_id": f"{task}_{row['_id']}",
            "doc_text": row["context"],
        })
    return samples


def index_documents(samples):
    init_db()

    indexed = set()
    for sample in samples:
        if sample["doc_id"] in indexed:
            continue
        indexed.add(sample["doc_id"])

        print(f"Indexing document {sample['doc_id']}...")
        chunks = chunk_document(sample["doc_id"], sample["doc_text"])
        if chunks:
            insert_chunks(chunks)

    print(f"Done. Indexed {len(indexed)} documents.")
