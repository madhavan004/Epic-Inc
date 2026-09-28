import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

CORPUS_PATH = DATA_DIR / "corpus.json"
SAMPLE_PATH = DATA_DIR / "sample.json"
CHUNKS_PATH = DATA_DIR / "chunks.json"
INDEX_PATH = DATA_DIR / "index.faiss"
QUESTIONS_PATH = DATA_DIR / "questions.json"

# Models required by the assignment rules
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_DIM = 1536

# Chunking configuration
# Target ~400-500 words / ~600 tokens per chunk with ~100 token overlap
CHUNK_SIZE_CHARS = 1200
CHUNK_OVERLAP_CHARS = 200
MIN_CHUNK_CHARS = 50

# Retrieval settings
DEFAULT_TOP_K = 4
SIMILARITY_THRESHOLD = 0.25  # Lower bound for relevance detection

# Pricing per 1,000 tokens (for budget tracking)
COST_EMBEDDING_PER_1K = 0.00002   # $0.02 / 1M tokens
COST_GPT4O_MINI_INPUT_1K = 0.00015 # $0.15 / 1M tokens
COST_GPT4O_MINI_OUTPUT_1K = 0.00060 # $0.60 / 1M tokens

def get_openai_api_key() -> str:
    """Retrieve the OpenAI API key from environment variable."""
    return os.getenv("OPENAI_API_KEY", "").strip()
