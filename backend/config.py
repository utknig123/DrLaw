"""Central configuration for DrLaw legal platform."""
import os
from dotenv import load_dotenv

load_dotenv()

SITE_NAME = os.environ.get("SITE_NAME", "DrLaw")
SITE_TAGLINE = os.environ.get("SITE_TAGLINE", "Legal guidance made simple")
SITE_URL = os.environ.get("SITE_URL", os.environ.get("BACKEND_URL", "http://localhost:5000"))
SITE_DESCRIPTION = (
    "DrLaw is an AI-powered legal guidance platform for India and beyond. "
    "Get clear explanations of your rights, applicable laws (BNS, BNSS, BSA), "
    "constitutional protections, and practical next steps — in plain language, 24/7."
)

FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# llama-3.1-8b-instant was shut down by Groq; this is their replacement.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_MAX_TOKENS = int(os.environ.get("GROQ_MAX_TOKENS", "2048"))
# llama-3.1-8b-instant TPM limit — keep prompt small to avoid 413
GROQ_MAX_PROMPT_CHARS = int(os.environ.get("GROQ_MAX_PROMPT_CHARS", "3800"))

# Sampling — tuned per call type. Lower temperature = more deterministic/less
# hallucination; top_p trims the unlikely tail without flattening to greedy.
GROQ_TOP_P = float(os.environ.get("GROQ_TOP_P", "0.9"))
GROQ_TEMPERATURE_GENERATE = float(os.environ.get("GROQ_TEMPERATURE_GENERATE", "0.2"))
GROQ_TEMPERATURE_CRITIQUE = float(os.environ.get("GROQ_TEMPERATURE_CRITIQUE", "0.1"))
GROQ_TEMPERATURE_REFINE = float(os.environ.get("GROQ_TEMPERATURE_REFINE", "0.15"))

RAG_CONTEXT_MAX_CHARS = int(os.environ.get("RAG_CONTEXT_MAX_CHARS", "1800"))
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "6"))
RAG_TOP_K_FUSED = int(os.environ.get("RAG_TOP_K_FUSED", "24"))

# Chunking — hierarchical parent/child with overlap (see services/chunking.py)
CHUNK_PARENT_SIZE = int(os.environ.get("CHUNK_PARENT_SIZE", "2000"))
CHUNK_CHILD_SIZE = int(os.environ.get("CHUNK_CHILD_SIZE", "450"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "80"))

# Embeddings — small, CPU-friendly, strong retrieval quality (MTEB-competitive
# for its size), replaces paraphrase-albert-small-v2.
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# BGE models are asymmetric — queries and passages use different prefixes.
EMBEDDING_QUERY_PREFIX = os.environ.get(
    "EMBEDDING_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)

# Reranking
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Semantic cache (Redis) — see services/semantic_cache.py
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", str(12 * 3600)))
CACHE_SIMILARITY_THRESHOLD = float(os.environ.get("CACHE_SIMILARITY_THRESHOLD", "0.93"))

MAX_PROMPT_CHARS = 2500
MAX_CONVERSATIONS = 10
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "20"))

PDF_BUCKET = "legal_pdfs"
DISABLE_REFINEMENT = os.environ.get("DISABLE_REFINEMENT", "false").lower() == "true"
# groq = two-pass via Groq API (recommended); local = distilgpt2 Model B
REFINEMENT_MODE = os.environ.get("REFINEMENT_MODE", "groq")
# Run the local fine-tuned Model B critique in parallel with the Groq critique
# (self-reflection from a second, independently-trained model) — adds ~0 wall
# clock since it runs concurrently with the Groq network round-trip.
ENABLE_MODEL_B_PARALLEL_CRITIQUE = os.environ.get("ENABLE_MODEL_B_PARALLEL_CRITIQUE", "true").lower() == "true"

JURISDICTIONS = ["India", "US", "UK", "UAE", "Singapore", "Canada", "Australia"]

LANGUAGES = {
    "en": "English", "hi": "Hindi", "bn": "Bengali", "te": "Telugu", "mr": "Marathi",
    "ta": "Tamil", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam",
    "pa": "Punjabi", "or": "Odia",
}

LEGAL_CATEGORIES = [
    "Judgements", "Constitution", "BNS", "BNSS", "BSA", "Evidence Act",
    "Labour Laws", "Tax", "RBI Circulars", "SEBI", "Supreme Court",
    "High Courts", "Tribunal Orders", "Government Notifications", "Gazette",
]
