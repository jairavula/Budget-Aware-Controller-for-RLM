from src.models.llm import generate
from src.retrieval.vectordb import similarity_search
from configs.config import TOP_K

ANSWER_FORMAT_RULES = """Output rules — follow these exactly:
- Respond with the answer only. No preamble, no explanation, no full sentence.
- Use 1-5 words. Prefer the shortest correct form (a name, entity, number, or short noun phrase).
- Do not include leading articles ("a", "an", "the") unless part of a proper title.
- Do not restate the question or add qualifiers like "the answer is".
- If the answer is not in the context, respond with exactly: unknown

Examples of correct format:
Q: Who killed Macbeth?
A: Macduff
Q: Where does the story take place?
A: Phoenix
Q: How many siblings does the protagonist have?
A: three
Q: What is the name of the ship?
A: Pequod"""

VANILLA_SYSTEM_PROMPT = "You are a helpful assistant answering reading-comprehension questions.\n\n" + ANSWER_FORMAT_RULES

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using only the provided context.\n\n"
    + ANSWER_FORMAT_RULES
)


def build_rag_prompt(query, chunks):
    context = "\n\n---\n\n".join(c["content"] for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"


def vanilla_llm(query, max_tokens=512):
    answer, usage = generate(query, system_prompt=VANILLA_SYSTEM_PROMPT, max_tokens=max_tokens)
    return {"answer": answer, "usage": usage, "retrieved_chunks": []}


def rag(query, top_k=TOP_K, max_tokens=512):
    chunks = similarity_search(query, top_k=top_k)
    prompt = build_rag_prompt(query, chunks)
    answer, usage = generate(prompt, system_prompt=RAG_SYSTEM_PROMPT, max_tokens=max_tokens)
    return {"answer": answer, "usage": usage, "retrieved_chunks": chunks}
