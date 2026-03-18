from configs.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunk = " ".join(words[start:start + chunk_size])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def chunk_document(doc_id, text, metadata=None):
    pieces = chunk_text(text)
    return [
        {"doc_id": doc_id, "chunk_index": i, "content": c, "metadata": metadata or {}}
        for i, c in enumerate(pieces)
    ]
