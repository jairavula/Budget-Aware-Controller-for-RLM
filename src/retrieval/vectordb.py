import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector
from configs.config import DATABASE_URL, EMBED_DIM
from src.models.embeddings import embed_texts, embed_single


def get_connection(need_vector=True):
    conn = psycopg2.connect(DATABASE_URL)
    if need_vector:
        register_vector(conn)
    return conn


def clear_db():
    conn = get_connection(need_vector=False)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS chunks CASCADE;")
    conn.commit()
    cur.close()
    conn.close()


def init_db():
    conn = get_connection(need_vector=False)
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    register_vector(conn)

    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id SERIAL PRIMARY KEY,
            doc_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            metadata JSONB DEFAULT '{{}}'::jsonb,
            embedding vector({EMBED_DIM})
        );
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS chunks_embedding_idx
        ON chunks USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
    """)

    conn.commit()
    cur.close()
    conn.close()


def insert_chunks(chunks, batch_size=64):
    conn = get_connection()
    cur = conn.cursor()

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["content"] for c in batch]
        embeddings = embed_texts(texts)

        for chunk, emb in zip(batch, embeddings):
            cur.execute(
                "INSERT INTO chunks (doc_id, content, chunk_index, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                (chunk["doc_id"], chunk["content"], chunk["chunk_index"],
                 psycopg2.extras.Json(chunk["metadata"]), emb.tolist())
            )
        conn.commit()
        print(f"  inserted {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

    cur.close()
    conn.close()


def similarity_search(query, top_k=5):
    query_vec = embed_single(query)
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT doc_id, chunk_index, content, 1 - (embedding <=> %s::vector) as similarity
        FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s
    """, (query_vec.tolist(), query_vec.tolist(), top_k))

    results = [
        {"doc_id": r[0], "chunk_index": r[1], "content": r[2], "similarity": float(r[3])}
        for r in cur.fetchall()
    ]
    cur.close()
    conn.close()
    return results
