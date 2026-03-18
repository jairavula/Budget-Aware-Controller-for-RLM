from datasets import load_dataset
from src.retrieval.chunker import chunk_document
from src.retrieval.vectordb import init_db, insert_chunks


def load_narrativeqa(split="test", limit=None):
    ds = load_dataset("deepmind/narrativeqa", split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    samples = []
    for row in ds:
        samples.append({
            "question": row["question"]["text"],
            "answers": [a["text"] for a in row["answers"]],
            "doc_id": row["document"]["id"],
            "doc_text": row["document"]["text"],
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
