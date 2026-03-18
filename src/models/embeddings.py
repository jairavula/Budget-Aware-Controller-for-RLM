from openai import OpenAI
import numpy as np
from configs.config import EMBED_BASE_URL, EMBED_API_KEY, EMBED_MODEL

client = OpenAI(base_url=EMBED_BASE_URL, api_key=EMBED_API_KEY)


def embed_texts(texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([item.embedding for item in resp.data], dtype=np.float32)


def embed_single(text):
    return embed_texts([text])[0]
