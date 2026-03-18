import os

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8004/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "qwen-key")
LLM_MODEL = os.getenv("LLM_MODEL", "/models/Qwen2.5-32B-Instruct")

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://localhost:8003/v1")
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "embedding-key")
EMBED_MODEL = os.getenv("EMBED_MODEL", "/models/embeddinggemma-300m")
EMBED_DIM = 768

PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", "5433"))
PG_DB = os.getenv("PG_DB", "capstone_rag")
PG_USER = os.getenv("PG_USER", "capstone")
PG_PASSWORD = os.getenv("PG_PASSWORD", "capstone_dev")
DATABASE_URL = f"postgresql://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_DB}"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
TOP_K = 5
MAX_RECURSION_DEPTH = 5
TOKEN_BUDGET = 16000
CONVERGENCE_THRESHOLD = 0.05
