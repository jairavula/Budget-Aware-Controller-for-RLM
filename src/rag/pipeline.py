from src.models.llm import generate
from src.retrieval.vectordb import similarity_search
from configs.config import TOP_K

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based on the provided context. "
    "If the context doesn't contain enough information, say so."
)


def build_rag_prompt(query, chunks):
    context = "\n\n---\n\n".join(c["content"] for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"


def vanilla_llm(query, max_tokens=512):
    answer, usage = generate(query, max_tokens=max_tokens)
    return {"answer": answer, "usage": usage, "retrieved_chunks": []}


def rag(query, top_k=TOP_K, max_tokens=512):
    chunks = similarity_search(query, top_k=top_k)
    prompt = build_rag_prompt(query, chunks)
    answer, usage = generate(prompt, system_prompt=RAG_SYSTEM_PROMPT, max_tokens=max_tokens)
    return {"answer": answer, "usage": usage, "retrieved_chunks": chunks}
