import sys
sys.path.insert(0, ".")

from src.models.llm import generate
from src.models.embeddings import embed_texts
from src.retrieval.vectordb import get_connection, init_db
from src.retrieval.chunker import chunk_text

print("=== LLM ===")
answer, usage = generate("Say hello in one sentence.")
print(f"  Response: {answer[:100]}")
print(f"  Tokens: {usage}")

print("\n=== Embeddings ===")
vecs = embed_texts(["hello world", "test query"])
print(f"  Shape: {vecs.shape}")

print("\n=== Chunker ===")
chunks = chunk_text("word " * 1200)
print(f"  1200 words -> {len(chunks)} chunks")

print("\n=== DB ===")
try:
    init_db()
    print("  Schema OK")
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT 1")
    print("  Connection OK")
    cur.close()
    conn.close()
except Exception as e:
    print(f"  Error: {e}")

print("\nDone.")
