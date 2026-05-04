import numpy as np
from src.models.llm import generate
from src.models.embeddings import embed_single
from src.retrieval.vectordb import similarity_search
from src.rlm.fixed_depth import parse_response, dedup_chunks, RLM_SYSTEM_PROMPT
from src.rag.pipeline import RAG_SYSTEM_PROMPT
from configs.config import TOP_K, TOKEN_BUDGET, CONVERGENCE_THRESHOLD, MAX_RECURSION_DEPTH


def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)


def budget_aware_rlm(query, token_budget=TOKEN_BUDGET, epsilon=CONVERGENCE_THRESHOLD,
                      max_depth=MAX_RECURSION_DEPTH, top_k=TOP_K, max_tokens=512):
    all_context = []
    cumulative_tokens = 0
    prev_emb = None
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
        cumulative_tokens += usage["total_tokens"]
        status, content = parse_response(answer)

        cur_emb = embed_single(content)
        delta_t = None
        if prev_emb is not None:
            delta_t = float(1.0 - cosine_sim(cur_emb, prev_emb))
        prev_emb = cur_emb

        budget_exceeded = cumulative_tokens >= token_budget
        converged = delta_t is not None and delta_t < epsilon

        steps.append({
            "depth": depth + 1, "query": current_query, "status": status,
            "response": content, "chunks_retrieved": len(chunks), "usage": usage,
            "cumulative_tokens": cumulative_tokens, "delta_t": delta_t,
            "budget_exceeded": budget_exceeded, "converged": converged,
        })

        if status == "ANSWER" or budget_exceeded or converged:
            break
        current_query = content

    if status != "ANSWER":
        context_str = "\n\n---\n\n".join(c["content"] for c in all_context)
        prompt = f"Context:\n{context_str}\n\nQuestion: {query}\nAnswer:"
        content, usage = generate(prompt, system_prompt=RAG_SYSTEM_PROMPT, max_tokens=max_tokens)
        cumulative_tokens += usage["total_tokens"]

    total_usage = {
        "prompt_tokens": sum(s["usage"]["prompt_tokens"] for s in steps),
        "completion_tokens": sum(s["usage"]["completion_tokens"] for s in steps),
        "total_tokens": cumulative_tokens,
    }
    return {
        "answer": content, "usage": total_usage, "steps": steps,
        "recursion_depth": len(steps), "retrieved_chunks": all_context,
        "budget_used": cumulative_tokens, "budget_limit": token_budget,
    }
