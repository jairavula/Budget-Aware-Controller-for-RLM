from openai import OpenAI, BadRequestError
from configs.config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

_CHARS_PER_TOKEN = 4
_CONTEXT_RESERVE_TOKENS = 8192


def _truncate(prompt, max_tokens, system_prompt):
    overhead = max_tokens + 300 + (len(system_prompt) // _CHARS_PER_TOKEN if system_prompt else 0)
    limit = (_CONTEXT_RESERVE_TOKENS - overhead) * _CHARS_PER_TOKEN
    if len(prompt) > limit:
        prompt = prompt[-limit:]
    return prompt


_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


def generate(prompt, system_prompt=None, max_tokens=1024, temperature=0.3):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=_EXTRA_BODY,
        )
    except BadRequestError:
        prompt = _truncate(prompt, max_tokens, system_prompt)
        messages[-1]["content"] = prompt
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=_EXTRA_BODY,
        )

    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
        "total_tokens": resp.usage.total_tokens,
    }
    return resp.choices[0].message.content, usage
