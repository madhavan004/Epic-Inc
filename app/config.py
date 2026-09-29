"""
Application configuration and constants.
"""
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
SESSIONS_DIR = DATA_DIR / "sessions"
COST_LOG_PATH = DATA_DIR / "cost_log.json"
FEEDBACK_LOG_PATH = DATA_DIR / "feedback_log.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"

# Create required directories
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Models required by the assignment rules
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_DIM = 1536

# Chunking configuration
CHUNK_SIZE_CHARS = 1200
CHUNK_OVERLAP_CHARS = 200
MIN_CHUNK_CHARS = 50

# Retrieval & Threshold settings
DEFAULT_TOP_K = 4
DEFAULT_CONFIDENCE_THRESHOLD = 0.35  # Confidence score threshold for out-of-domain detection

# Pricing per 1,000 tokens (for budget tracking)
COST_EMBEDDING_PER_1K = 0.00002    # $0.02 / 1M tokens
COST_GPT4O_MINI_INPUT_1K = 0.00015  # $0.15 / 1M tokens
COST_GPT4O_MINI_OUTPUT_1K = 0.00060 # $0.60 / 1M tokens
MAX_BUDGET_USD = 5.00               # $5 budget constraint

def get_openai_api_key() -> str:
    """Retrieve the OpenAI API key from environment variable."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key in {"your_actual_openai_api_key", "sk-your-openai-api-key-here", "sk-..."}:
        return ""
    return key


# Agentic AI Configuration (Assignment 7)
AGENT_TRAJECTORIES_PATH = DATA_DIR / "agent_trajectories.json"
AGENT_MAX_STEPS = 5
AGENT_TEMPERATURE = 0.0
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "").strip()
TEAMS_WEBHOOK_URL = os.getenv("TEAMS_WEBHOOK_URL", "").strip()
MCP_SERVER_COMMAND = os.getenv("MCP_SERVER_COMMAND", "").strip()
