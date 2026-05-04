from src.models.llm import generate
from src.retrieval.vectordb import similarity_search
from src.rag.pipeline import RAG_SYSTEM_PROMPT
from configs.config import TOP_K, MAX_RECURSION_DEPTH

RLM_SYSTEM_PROMPT = (
    "You are a research assistant. Given some context and a question, do one of two things:\n"
    "1. If you have enough information to answer, provide the final answer.\n"
    "2. If you need more information, generate a follow-up search query to find it.\n\n"
    "Respond in this exact format (two lines):\n"
    "STATUS: ANSWER or SEARCH\n"
    "CONTENT: <answer or search query>\n\n"
    "When STATUS is ANSWER, CONTENT must follow these rules:\n"
    "- 1-5 words. The shortest correct form (name, entity, number, or short phrase).\n"
    "- No full sentences. No explanation. No preamble like \"the answer is\".\n"
    "- No leading articles (\"a\", \"an\", \"the\") unless part of a proper title.\n"
    "- If the answer cannot be determined from the context, CONTENT is exactly: unknown\n\n"
    "Examples of an ANSWER response:\n"
    "STATUS: ANSWER\n"
    "CONTENT: Macduff\n\n"
    "STATUS: ANSWER\n"
    "CONTENT: three\n\n"
    "When STATUS is SEARCH, CONTENT is a focused search query (a phrase, not a sentence)."
)


def parse_response(text):
    status = "ANSWER"
    content = text

    for i, line in enumerate(text.strip().split("\n")):
        if not line.strip().upper().startswith("STATUS:"):
            continue

        status = "SEARCH" if "SEARCH" in line.split(":", 1)[1].upper() else "ANSWER"
        rest = text.strip().split("\n")[i + 1:]
        for r in rest:
            if r.strip().upper().startswith("CONTENT:"):
                content = r.split(":", 1)[1].strip()
                idx = rest.index(r)
                if idx + 1 < len(rest):
                    content += "\n" + "\n".join(rest[idx + 1:])
                break
        break

    return status, content.strip()


def dedup_chunks(chunks):
    seen = set()
    out = []
    for c in chunks:
        if c["content"] not in seen:
            seen.add(c["content"])
            out.append(c)
    return out


def fixed_depth_rlm(query, max_depth=MAX_RECURSION_DEPTH, top_k=TOP_K, max_tokens=512):
    all_context = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    current_query = query
    steps = []
    status = None

    for depth in range(max_depth):
        chunks = similarity_search(current_query, top_k=top_k)
        all_context = dedup_chunks(all_context + chunks)

        context_str = "\n\n---\n\n".join(c["content"] for c in all_context)
        prompt = (f"Context:\n{context_str}\n\n"
                  f"Original question: {query}\nCurrent search focus: {current_query}\n\nRespond:")

        answer, usage = generate(prompt, system_prompt=RLM_SYSTEM_PROMPT, max_tokens=max_tokens)
        for k in total_usage:
            total_usage[k] += usage[k]

        status, content = parse_response(answer)
        steps.append({
            "depth": depth + 1, "query": current_query, "status": status,
            "response": content, "chunks_retrieved": len(chunks), "usage": usage,
        })

        if status == "ANSWER":
            break
        current_query = content

    if status != "ANSWER":
        context_str = "\n\n---\n\n".join(c["content"] for c in all_context)
        prompt = f"Context:\n{context_str}\n\nQuestion: {query}\nAnswer:"
        content, usage = generate(prompt, system_prompt=RAG_SYSTEM_PROMPT, max_tokens=max_tokens)
        for k in total_usage:
            total_usage[k] += usage[k]

    return {
        "answer": content, "usage": total_usage, "steps": steps,
        "recursion_depth": len(steps), "retrieved_chunks": all_context,
    }
