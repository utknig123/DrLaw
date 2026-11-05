from flask_cors import CORS
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash, Response
from werkzeug.middleware.proxy_fix import ProxyFix
from authlib.integrations.flask_client import OAuth
import os
import json
import nltk
import numpy as np
import PyPDF2
import nltk.data
import time
import requests
import urllib.parse
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from supabase import create_client, Client
from dotenv import load_dotenv
import threading
import re
import sys

# Local modules
from config import (
    SITE_NAME, SITE_TAGLINE, SITE_URL, SITE_DESCRIPTION,
    GROQ_API_KEY, GROQ_API_URL, GROQ_MODEL, GROQ_MAX_TOKENS,
    GROQ_TEMPERATURE_GENERATE, GROQ_TEMPERATURE_CRITIQUE, GROQ_TEMPERATURE_REFINE,
    LANGUAGES, MAX_PROMPT_CHARS, MAX_CONVERSATIONS, DISABLE_REFINEMENT, REFINEMENT_MODE,
    ENABLE_MODEL_B_PARALLEL_CRITIQUE,
    PDF_BUCKET, SUPABASE_URL as CFG_SUPABASE_URL, SUPABASE_KEY as CFG_SUPABASE_KEY,
    RAG_CONTEXT_MAX_CHARS, RAG_TOP_K, RAG_TOP_K_FUSED,
    CHUNK_PARENT_SIZE, CHUNK_CHILD_SIZE, CHUNK_OVERLAP,
    EMBEDDING_MODEL, EMBEDDING_QUERY_PREFIX,
)
from prompts import build_generation_prompt, build_refinement_prompt, build_critique_prompt
from security import rate_limit, validate_question, apply_security_headers
from services.groq_client import call_groq, call_groq_with_usage, stream_groq
from services.knowledge_graph import KnowledgeGraph
from services.chunking import HierarchicalChunker
from services.vector_store import VectorStore
from services.lexical_index import BM25Index
from services.retrieval_pipeline import retrieve as pipeline_retrieve
from services.semantic_cache import SemanticCache
from services.contract_genome import analyze_contract
from services.finance_analysis import analyze_financial_docs
from services.legal_topics import detect_topics, get_topic_guidance
from services.legal_citations import linkify_citations
from services.answer_validator import validate_and_fix
from services.llm_metrics import log_query_metrics
from services.rag_monitoring import compute_metrics_summary
from services import legal_news
from services import lawyers as lawyer_service
from services import lawyer_chat
from features_data import FEATURES

# Windows consoles default to cp1252 which cannot print the emoji used in
# our log messages; force UTF-8 so startup doesn't crash.
for _stream in (sys.stdout, sys.stderr):
    if _stream and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# Load environment variables
load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", os.urandom(24))

cors_origins_env = os.environ.get("CORS_ORIGINS", "http://localhost:3000")
cors_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]
CORS(app, supports_credentials=True, origins=cors_origins)

# Hugging Face Spaces (and any other reverse proxy) terminates HTTPS in front
# of the container. Trust the forwarded host/proto so sessions, redirects, and
# the Google OAuth callback use the public https URL.
_behind_proxy = (
    os.environ.get("TRUST_PROXY", "").lower() in ("1", "true", "yes")
    or bool(os.environ.get("SPACE_ID"))
    or os.environ.get("RENDER", "").lower() == "true"
)
if _behind_proxy:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
    app.config["PREFERRED_URL_SCHEME"] = "https"
    app.config["SESSION_COOKIE_SECURE"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Initialize Supabase client with error handling
SUPABASE_URL = CFG_SUPABASE_URL
SUPABASE_KEY = CFG_SUPABASE_KEY

if not SUPABASE_URL or not SUPABASE_KEY:
    print("⚠️ WARNING: SUPABASE_URL or SUPABASE_KEY not set in environment variables")
    print("⚠️ Database operations will fail. Please set these in your .env file")
    supabase = None
else:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        # Test connection
        supabase.table("users").select("user_id").limit(1).execute()
        print("✅ Supabase connection successful")
    except Exception as e:
        print(f"❌ ERROR: Failed to connect to Supabase: {e}")
        print(f"   SUPABASE_URL: {SUPABASE_URL[:50] if SUPABASE_URL else 'NOT SET'}...")
        print(f"   Check your .env file and network connection")
        supabase = None

FRONTEND_URL = os.environ.get('FRONTEND_URL', 'http://localhost:3000')
BACKEND_URL = os.environ.get('BACKEND_URL', 'http://localhost:5000')

oauth = OAuth(app)
# OIDC discovery gives Authlib the token/authorize/jwks endpoints it needs
# to validate Google's id_token (the legacy v1 endpoints broke this).
google = oauth.register(
    name='google',
    client_id=os.environ.get('GOOGLE_CLIENT_ID', ''),
    client_secret=os.environ.get('GOOGLE_CLIENT_SECRET', ''),
    server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
    client_kwargs={'scope': 'openid email profile'},
)

@app.context_processor
def inject_globals():
    return {
        "site_name": SITE_NAME,
        "site_tagline": SITE_TAGLINE,
        "site_url": SITE_URL.rstrip("/"),
        "site_description": SITE_DESCRIPTION,
    }

@app.after_request
def add_security_headers(response):
    return apply_security_headers(response)


from concurrent.futures import ThreadPoolExecutor

# Runs Model B's local critique concurrently with the Groq critique call so
# self-reflection from a second model costs ~0 extra wall-clock time.
_critique_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="model_b_critique")

# Model B was fine-tuned on generic/US-flavored synthetic data — filter out
# critiques that clearly don't apply to Indian law rather than let them
# confuse the refinement pass.
_US_LAW_MARKERS = re.compile(r"\b(Federal Rule|FLSA|United States|U\.S\.|Fair Labor Standards)\b", re.I)


def _is_sane_model_b_critique(text: str | None) -> bool:
    if not text or len(text.strip()) < 15:
        return False
    if _US_LAW_MARKERS.search(text):
        return False
    return True


critique_model = None
critique_tokenizer = None
critique_model_loaded = False

def load_critique_model():
    global critique_model, critique_tokenizer, critique_model_loaded
    
    if critique_model_loaded:
        return True
    
    try:
        load_start = time.time()
        
        # Check for fine-tuned model first
        finetuned_model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "modelBfinetuning",
            "models",
            "distilgpt2-critique-lora",
            "final"
        )
        
        # Check if fine-tuned model exists (check for config.json or pytorch_model.bin)
        use_finetuned = os.path.exists(finetuned_model_path) and (
            os.path.exists(os.path.join(finetuned_model_path, "config.json")) or
            os.path.exists(os.path.join(finetuned_model_path, "adapter_config.json"))
        )
        
        if use_finetuned:
            print("🔄 Loading Model B (Fine-tuned distilgpt2) for critique generation...")
            try:
                try:
                    from peft import PeftModel
                    from transformers import AutoTokenizer, AutoModelForCausalLM
                    import torch
                except ImportError:
                    print("⚠️ PEFT/torch not installed. Install them to use the fine-tuned model:")
                    print("   pip install peft torch transformers")
                    raise ImportError("PEFT library required for fine-tuned model")
                
                print("🔄 Loading base model...")
                base_model = AutoModelForCausalLM.from_pretrained(
                    "distilgpt2",
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True
                )
                
                print("🔄 Loading LoRA weights...")
                critique_model = PeftModel.from_pretrained(base_model, finetuned_model_path)
                critique_model = critique_model.merge_and_unload()
                
                critique_tokenizer = AutoTokenizer.from_pretrained(finetuned_model_path)
                if critique_tokenizer.pad_token is None:
                    critique_tokenizer.pad_token = critique_tokenizer.eos_token
                
                critique_model = critique_model.to('cpu')
                critique_model.eval()
                
                total_time = time.time() - load_start
                print(f"✅ Fine-tuned Model B loaded successfully in {total_time:.2f}s")
                critique_model_loaded = True
                return True
            except Exception as e:
                print(f"⚠️ Failed to load fine-tuned model: {e}")
                print("🔄 Falling back to base model...")
        
        # Fallback to base model
        print("🔄 Loading Model B (distilgpt2 ~82M params) for fast critique generation...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        model_name = "distilgpt2"
        
        print("🔄 Loading tokenizer...")
        tokenizer_start = time.time()
        critique_tokenizer = AutoTokenizer.from_pretrained(model_name)
        if critique_tokenizer.pad_token is None:
            critique_tokenizer.pad_token = critique_tokenizer.eos_token
        tokenizer_time = time.time() - tokenizer_start
        print(f"✅ Tokenizer loaded in {tokenizer_time:.2f}s")
        
        print(f"🔄 Loading model: {model_name} (~82M params, ~350MB)...")
        model_start = time.time()
        critique_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        critique_model = critique_model.to('cpu')
        critique_model.eval()
        model_time = time.time() - model_start
        print(f"✅ Model loaded in {model_time:.2f}s")
        
        critique_model_loaded = True
        total_time = time.time() - load_start
        print(f"✅ Model B (distilgpt2) loaded successfully in {total_time:.2f}s total")
        return True
    except Exception as e:
        error_str = str(e)
        print(f"⚠️ Warning: Failed to load Model B: {error_str}")
        print("⚠️ System will continue in legacy mode (Model A only)")
        critique_model_loaded = False
        return False

def translate_text(text, dest_language='hi', src_language='en'):
    try:
        if not text or text.strip() == '':
            return text
            
        max_chunk_length = 4000
        chunks = []
        
        if len(text) <= max_chunk_length:
            chunks = [text]
        else:
            sentences = text.split('. ')
            current_chunk = ""
            for sentence in sentences:
                if len(current_chunk) + len(sentence) + 2 <= max_chunk_length:
                    current_chunk += sentence + ". "
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = sentence + ". "
            if current_chunk:
                chunks.append(current_chunk.strip())
        
        translated_chunks = []
        for chunk in chunks:
            if not chunk.strip():
                continue
            encoded_text = urllib.parse.quote(chunk)
            url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={src_language}&tl={dest_language}&dt=t&q={encoded_text}"
            response = requests.get(url, timeout=15)
            if response.status_code == 200:
                translation_data = response.json()
                if translation_data and len(translation_data) > 0 and len(translation_data[0]) > 0:
                    translated_segments = []
                    for segment in translation_data[0]:
                        if segment and len(segment) > 0:
                            translated_segments.append(segment[0])
                    if translated_segments:
                        translated_chunks.append(''.join(translated_segments))
                    else:
                        translated_chunks.append(chunk)
                else:
                    translated_chunks.append(chunk)
            else:
                print(f"Translation API error {response.status_code} for chunk")
                translated_chunks.append(chunk)
        
        if translated_chunks:
            return ' '.join(translated_chunks)
        return text
        
    except Exception as e:
        print(f"Translation error: {e}")
        import traceback
        traceback.print_exc()
        return text

def generate_critique_with_gemma(question: str, initial_answer: str) -> str:
    global critique_model, critique_tokenizer, critique_model_loaded
    
    start_time = time.time()
    print(f"⏱️ [TIMING] Model B critique started at {time.strftime('%H:%M:%S')}")
    
    if not critique_model_loaded:
        print("⚠️ Model B not loaded, attempting to load...")
        if not load_critique_model():
            print("❌ Failed to load Model B, returning None")
            return None
        print("✅ Model B loaded successfully")
    
    try:
        print("🔍 Model B: Analyzing answer for errors...")
        
        # Create concise prompt for faster generation
        prompt_start = time.time()
        critique_prompt = build_critique_prompt(question, initial_answer)

        prompt_time = time.time() - prompt_start
        print(f"⏱️ [TIMING] Prompt creation: {prompt_time:.3f}s")
        
        # Tokenize input
        tokenize_start = time.time()
        inputs = critique_tokenizer(
            critique_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512  # Reduced for speed
        )
        inputs = {k: v.to('cpu') for k, v in inputs.items()}
        tokenize_time = time.time() - tokenize_start
        print(f"⏱️ [TIMING] Tokenization: {tokenize_time:.3f}s ({inputs['input_ids'].shape[1]} tokens)")
        
        # Generate critique (fast with small model)
        generation_start = time.time()
        with torch.no_grad():
            outputs = critique_model.generate(
                **inputs,
                max_new_tokens=150,  # Short output for speed
                temperature=0.7,
                do_sample=True,
                pad_token_id=critique_tokenizer.eos_token_id,
                num_beams=1,  # Greedy decoding (fastest)
                early_stopping=True,
                repetition_penalty=1.2,  # Prevent repetition
                no_repeat_ngram_size=3  # Prevent 3-gram repetition
            )
        generation_time = time.time() - generation_start
        print(f"⏱️ [TIMING] Generation: {generation_time:.3f}s ({outputs.shape[1]} tokens)")
        
        # Decode response
        decode_start = time.time()
        critique_raw = critique_tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove prompt from output
        if critique_prompt in critique_raw:
            critique_raw = critique_raw.split(critique_prompt)[-1].strip()
        decode_time = time.time() - decode_start
        print(f"⏱️ [TIMING] Decoding: {decode_time:.3f}s")
        
        # Format critique as HTML table (like Model A output)
        format_start = time.time()
        critique_html = format_critique_as_html(critique_raw, question)
        format_time = time.time() - format_start
        print(f"⏱️ [TIMING] HTML formatting: {format_time:.3f}s")
        
        total_time = time.time() - start_time
        print(f"⏱️ [TIMING] Model B total: {total_time:.3f}s")
        print("✅ Model B: Critique analysis complete")
        return critique_html
        
    except Exception as e:
        error_time = time.time() - start_time
        print(f"❌ [TIMING] Model B error after {error_time:.3f}s: {e}")
        import traceback
        traceback.print_exc()
        return None

def format_critique_as_html(critique_text: str, question: str) -> str:
    """Format Model B critique output as HTML table (similar to Model A format)"""
    categories = [
        "Factual Accuracy Errors",
        "Logical and Reasoning Errors",
        "Legal Terminology Errors",
        "Completeness Gaps",
        "Compliance Issues",
        "Structural Problems",
        "Contextual Relevance",
        "Practical Applicability"
    ]
    
    # Parse critique text to extract category issues
    critique_lower = critique_text.lower()
    category_issues = {}
    
    for i, category in enumerate(categories, 1):
        # Look for category mentions in critique
        category_keywords = category.lower().split()
        found = False
        issue_text = "No significant issues found"
        
        # Try to find category-specific issues
        for keyword in category_keywords:
            if keyword in critique_lower:
                # Extract text after this category mention
                idx = critique_lower.find(keyword)
                if idx != -1:
                    # Get text after keyword (up to next category or end)
                    remaining = critique_text[idx:idx+200]
                    if remaining.strip():
                        issue_text = remaining.strip()[:150]
                        found = True
                        break
        
        category_issues[category] = issue_text
    
    # Build HTML table
    html = f"""
    <div class="critique-analysis">
        <h2>🔍 Error Analysis Report</h2>
        <p><strong>Question:</strong> {question[:100]}{'...' if len(question) > 100 else ''}</p>
        
        <table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; width: 100%; margin: 20px 0;">
            <thead>
                <tr style="background-color: #f0f0f0;">
                    <th style="text-align: left; padding: 10px;">Category</th>
                    <th style="text-align: left; padding: 10px;">Analysis</th>
                    <th style="text-align: center; padding: 10px;">Status</th>
                </tr>
            </thead>
            <tbody>
"""
    
    for category, issue in category_issues.items():
        status = "✅ OK" if "no significant" in issue.lower() or "ok" in issue.lower() else "⚠️ Needs Review"
        status_color = "#28a745" if "✅" in status else "#ffc107"
        
        html += f"""
                <tr>
                    <td style="padding: 10px; font-weight: bold;">{category}</td>
                    <td style="padding: 10px;">{issue}</td>
                    <td style="padding: 10px; text-align: center; color: {status_color}; font-weight: bold;">{status}</td>
                </tr>
"""
    
    html += """
            </tbody>
        </table>
        
        <div style="margin-top: 20px; padding: 15px; background-color: #e7f3ff; border-left: 4px solid #2196F3;">
            <h3>📋 Summary</h3>
            <p>This analysis identifies potential errors, gaps, and improvements needed in the legal answer. Review each category above for specific recommendations.</p>
        </div>
    </div>
"""
    
    return html

class PDFProcessor:
    def extract_text(self, pdf_path: str) -> str:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                # handle pages where extract_text() may return None
                page_text = page.extract_text() or ""
                text += page_text + "\n"
        return text

def call_groq_api(prompt: str, api_key: str) -> str:
    """Backward-compatible wrapper."""
    return call_groq(prompt, api_key)

class RAGSystem:
    def __init__(self, api_key: str = None, supabase_client=None):
        if api_key is None:
            api_key = GROQ_API_KEY

        # Lazy loading components
        self.pdf_processor = None
        self.chunker = None
        self.embedding_model = None
        self.llm = None
        self.chunks = []          # list of dicts: chunk_id/parent_id/text/parent_text/source/page
        self.chunks_by_id = {}
        self.supabase = supabase_client
        self.pdf_bucket = PDF_BUCKET
        self.api_key_missing = False

        # Storage setup
        self.storage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage")
        os.makedirs(self.storage_dir, exist_ok=True)
        self.metadata_path = os.path.join(self.storage_dir, "chunks_metadata_v2.json")
        self.knowledge_graph = KnowledgeGraph(self.storage_dir)
        self.vector_store = VectorStore(self.storage_dir)
        self.bm25_index = BM25Index()
        self.semantic_cache = SemanticCache()
        self.last_citations = []
        self.last_retrieval_timings = {}

        self.index_initialized = False

        try:
            if not api_key:
                self.api_key_missing = True
                print("Warning: GROQ_API_KEY not set. Set GROQ_API_KEY in environment.")
        except Exception as e:
            print(f"Warning: API init failed: {e}")

    def load_pdf_processor(self):
        if self.pdf_processor is None:
            self.pdf_processor = PDFProcessor()

    def load_chunker(self):
        if self.chunker is None:
            self.chunker = HierarchicalChunker(
                parent_size=CHUNK_PARENT_SIZE, child_size=CHUNK_CHILD_SIZE, overlap=CHUNK_OVERLAP,
            )

    def load_embedding_model(self, force_reload=False):
        if force_reload:
            self.embedding_model = None
            self._embed_backend = None
        if self.embedding_model is None:
            backend = os.environ.get("EMBEDDING_BACKEND", "auto").lower()
            if backend in ("auto", "sentence-transformers", "sentence_transformers"):
                try:
                    from sentence_transformers import SentenceTransformer
                    print(f"Loading embedding model {EMBEDDING_MODEL} via sentence-transformers (CPU)...")
                    self.embedding_model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
                    self._embed_backend = "st"
                    print("Embedding model loaded successfully")
                    return
                except Exception as e:
                    if backend != "auto":
                        raise
                    print(f"sentence-transformers unavailable ({e}); using fastembed")
            from fastembed import TextEmbedding
            cache_dir = os.environ.get("FASTEMBED_CACHE_PATH") or None
            print(f"Loading embedding model {EMBEDDING_MODEL} via fastembed...")
            embed_kwargs = {"model_name": EMBEDDING_MODEL}
            if cache_dir:
                embed_kwargs["cache_dir"] = cache_dir
            self.embedding_model = TextEmbedding(**embed_kwargs)
            self._embed_backend = "fastembed"
            print("Embedding model loaded successfully")

    def _encode_passages(self, texts: list[str]):
        """Batch-encode passages/sentences (no query prefix)."""
        self.load_embedding_model()
        if getattr(self, "_embed_backend", None) == "fastembed":
            return [np.asarray(v, dtype=float) for v in self.embedding_model.embed(list(texts))]
        return self.embedding_model.encode(texts, show_progress_bar=False, batch_size=32)

    def encode_query(self, text: str):
        """Encode a query with auto-reload if torch meta-tensor corruption occurs."""
        import threading
        if not hasattr(self, '_emb_lock'):
            self._emb_lock = threading.Lock()
        with self._emb_lock:
            for attempt in range(2):
                try:
                    self.load_embedding_model(force_reload=(attempt > 0))
                    if getattr(self, "_embed_backend", None) == "fastembed":
                        # fastembed applies the BGE query prefix itself.
                        return np.asarray(next(self.embedding_model.query_embed([text])), dtype=float)
                    return self.embedding_model.encode([EMBEDDING_QUERY_PREFIX + text], show_progress_bar=False)
                except (NotImplementedError, RuntimeError) as e:
                    print(f"⚠️ Embedding encode failed (attempt {attempt + 1}): {e}")
                    self.embedding_model = None
                    self._embed_backend = None
            raise RuntimeError("Embedding model failed after reload")

    def load_llm(self):
        if self.api_key_missing:
            raise RuntimeError("GROQ_API_KEY is missing. Please set it in your environment.")
        if self.llm is None:
            self.llm = "groq_loaded"

    def load_or_create_index(self):
        """Load persisted chunk metadata (vectors live in Qdrant's own on-disk
        storage and are loaded by VectorStore itself — nothing to do there)."""
        if self.index_initialized:
            return
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, 'r', encoding='utf-8') as f:
                    self.chunks = json.load(f)
                self.chunks_by_id = {c["chunk_id"]: c for c in self.chunks}
                print(f"✅ Loaded {len(self.chunks)} chunks; {self.vector_store.count()} vectors in Qdrant")
                if self.chunks and not self.knowledge_graph.nodes:
                    self.knowledge_graph.build_from_chunks(self.chunks)
                if self.chunks:
                    self.bm25_index.build(self.chunks)
            except Exception as e:
                print(f"⚠️ Failed to load chunk metadata: {e}. Starting empty.")
                self.chunks, self.chunks_by_id = [], {}
        self.index_initialized = True

    def save_chunks(self):
        try:
            with open(self.metadata_path, 'w', encoding='utf-8') as f:
                json.dump(self.chunks, f, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving chunk metadata: {e}")

    def _ingest_text(self, text: str, source: str) -> int:
        """Hierarchically chunk, batch-embed, and upsert one document's text.
        Returns the number of child chunks added."""
        self.load_chunker()
        self.load_embedding_model()
        new_chunks = self.chunker.chunk_document(text, source=source)
        if not new_chunks:
            return 0

        batch_size = 8 if getattr(self, "_embed_backend", None) == "fastembed" else 32
        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i:i + batch_size]
            vectors = self._encode_passages([c["text"] for c in batch])
            self.vector_store.upsert(batch, vectors)
            self.chunks.extend(batch)

        return len(new_chunks)

    def ingest_local_pdfs(self, pdf_dir: str | None = None) -> str:
        """Process every *.pdf sitting next to the app directly from disk —
        no Supabase round-trip needed. Skips files already ingested."""
        pdf_dir = pdf_dir or os.path.dirname(os.path.abspath(__file__))
        if not self.index_initialized:
            self.load_or_create_index()
        self.load_pdf_processor()

        existing_sources = {c.get("source") for c in self.chunks}
        pdf_files = sorted(f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf"))
        processed, skipped, total_chunks = [], [], 0

        for pdf_name in pdf_files:
            if pdf_name in existing_sources:
                skipped.append(pdf_name)
                continue
            path = os.path.join(pdf_dir, pdf_name)
            try:
                text = self.pdf_processor.extract_text(path)
                n = self._ingest_text(text, source=pdf_name)
                total_chunks += n
                processed.append(pdf_name)
                print(f"✅ Ingested {pdf_name}: {n} chunks")
            except Exception as e:
                print(f"⚠️ Failed to ingest {pdf_name}: {e}")

        if processed:
            self.save_chunks()
            self.chunks_by_id = {c["chunk_id"]: c for c in self.chunks}
            self.bm25_index.build(self.chunks)
            self.knowledge_graph.build_from_chunks(self.chunks)

        msg = f"Ingested {len(processed)} new PDF(s), {total_chunks} chunks. Skipped {len(skipped)} already-processed."
        print(msg)
        return msg

    def download_and_process_pdf(self, pdf_name: str) -> str:
        """Admin path: pull one PDF from Supabase storage and ingest it (for
        documents uploaded there rather than shipped alongside the app)."""
        temp_path = os.path.join(self.storage_dir, pdf_name)
        try:
            if not self.index_initialized:
                self.load_or_create_index()
            self.load_pdf_processor()

            if any(pdf_name == c.get('source', '') for c in self.chunks):
                return f"PDF {pdf_name} was already processed."

            print(f"Downloading {pdf_name} from Supabase...")
            pdf_data = self.supabase.storage.from_(self.pdf_bucket).download(pdf_name)
            with open(temp_path, 'wb') as f:
                f.write(pdf_data)

            text = self.pdf_processor.extract_text(temp_path)
            n = self._ingest_text(text, source=pdf_name)

            self.save_chunks()
            self.chunks_by_id = {c["chunk_id"]: c for c in self.chunks}
            self.bm25_index.build(self.chunks)
            self.knowledge_graph.build_from_chunks(self.chunks)
            return f"Successfully processed {n} chunks from {pdf_name}"
        except Exception as e:
            return f"Error processing PDF from Supabase: {str(e)}"
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _retrieve_context(self, question: str, top_k: int | None = None) -> str:
        """Parallel hybrid retrieval (dense vector + BM25 + knowledge graph)
        → RRF fusion → cross-encoder rerank → extractive compression."""
        top_k = top_k or RAG_TOP_K
        if not self.index_initialized:
            self.load_or_create_index()
        self.load_embedding_model()
        if not self.chunks or self.vector_store.count() == 0:
            return "No legal documents have been processed yet."
        try:
            query_emb = self.encode_query(question)
            context, citations, timings = pipeline_retrieve(
                question, query_emb, self.chunks_by_id,
                self.vector_store, self.bm25_index, self.knowledge_graph,
                top_k_fused=RAG_TOP_K_FUSED, top_k_final=top_k,
                max_context_chars=RAG_CONTEXT_MAX_CHARS,
                embed_fn=self._encode_passages,
            )
            self.last_citations = citations
            self.last_retrieval_timings = timings
            return context
        except Exception as e:
            print(f"Retrieval pipeline error: {e}")
            return "No legal documents have been processed yet."

    def _trim_conversation(self, conversation_history, max_turns=2) -> str:
        if not conversation_history:
            return ""
        recent = conversation_history[-(max_turns * 2):]
        lines = []
        for message in recent:
            role = "User" if message.get("role") == "user" else "DrLaw"
            content = (message.get("content") or "")[:400]
            lines.append(f"{role}: {content}")
        return "Recent conversation:\n" + "\n".join(lines) if lines else ""

    def prepare_prompt(self, question: str, conversation_history=None, language='en', top_k: int | None = None) -> str:
        context = self._retrieve_context(question, top_k)
        conversation_context = self._trim_conversation(conversation_history)
        output_language = LANGUAGES.get(language, 'English')
        question_for_model = translate_text(question, 'en', language) if language != 'en' else question
        topic_guidance = get_topic_guidance(question_for_model)
        return build_generation_prompt(
            context=context,
            conversation_context=conversation_context,
            question=question_for_model,
            output_language=output_language,
            topic_guidance=topic_guidance,
        )

    def generate_quality_answer(
        self, question: str, conversation_history=None, language='en',
    ) -> tuple[str, dict]:
        """Two-pass Groq generation + validation (Model A + Groq critique/refine),
        with Model B run as a parallel second-model self-reflection check, and
        a Redis semantic cache short-circuit for repeated first-turn questions."""
        t0 = time.time()
        meta = {"refinement_used": False, "validation_issues": [], "topics": detect_topics(question), "cache_hit": False}
        output_language = LANGUAGES.get(language, 'English')
        question_en = translate_text(question, 'en', language) if language != 'en' else question

        is_first_turn = not conversation_history
        cache_query_emb = None
        if is_first_turn:
            try:
                cache_query_emb = self.encode_query(question_en)[0]
            except Exception as e:
                print(f"⚠️ Cache embedding failed (continuing without semantic cache lookup): {e}")
            cached = self.semantic_cache.get(question_en, language, query_embedding=cache_query_emb)
            if cached:
                meta["cache_hit"] = True
                meta["cache_type"] = cached.get("cache_type")
                answer = cached["answer"]
                log_query_metrics(
                    question, model=GROQ_MODEL, latency_ms=(time.time() - t0) * 1000,
                    refinement_used=cached.get("meta", {}).get("refinement_used", False),
                    validation_issues=[], source_count=cached.get("meta", {}).get("source_count", 0),
                    answer_chars=len(answer), topics=meta["topics"], cache_hit=True,
                )
                meta["source_count"] = cached.get("meta", {}).get("source_count", 0)
                return answer, meta

        prompt = self.prepare_prompt(question, conversation_history, language)
        source_count = len(getattr(self, 'last_citations', []) or [])
        usage = {}

        try:
            initial, usage = call_groq_with_usage(prompt, GROQ_API_KEY, temperature=GROQ_TEMPERATURE_GENERATE)
        except Exception as e:
            log_query_metrics(question, model=GROQ_MODEL, latency_ms=(time.time()-t0)*1000,
                              refinement_used=False, validation_issues=[], source_count=source_count,
                              answer_chars=0, topics=meta["topics"], error=str(e))
            raise

        final = initial
        if not DISABLE_REFINEMENT and REFINEMENT_MODE == "groq":
            meta["refinement_used"] = True

            model_b_future = None
            if ENABLE_MODEL_B_PARALLEL_CRITIQUE:
                model_b_future = _critique_executor.submit(generate_critique_with_gemma, question_en, initial)

            try:
                critique = call_groq(
                    build_critique_prompt(question_en, initial),
                    GROQ_API_KEY, temperature=GROQ_TEMPERATURE_CRITIQUE,
                )
            except Exception as e:
                print(f"⚠️ Groq critique failed: {e}")
                critique = ""

            if model_b_future is not None:
                try:
                    model_b_critique = model_b_future.result(timeout=8)
                except Exception as e:
                    print(f"⚠️ Model B critique failed/timed out: {e}")
                    model_b_critique = None
                if _is_sane_model_b_critique(model_b_critique):
                    critique = f"{critique}\n\nSecond-model automated check:\n{model_b_critique[:400]}"
                    meta["model_b_used"] = True

            if critique.strip():
                try:
                    final = call_groq(
                        build_refinement_prompt(initial, output_language, critique, question_en,
                                                 is_followup=bool(conversation_history)),
                        GROQ_API_KEY, temperature=GROQ_TEMPERATURE_REFINE,
                    )
                except Exception as e:
                    print(f"⚠️ Groq refinement failed, using initial answer: {e}")
                    final = initial
                    meta["refinement_used"] = False

        final, issues = validate_and_fix(final, question_en)
        meta["validation_issues"] = issues
        final = linkify_citations(final)

        if is_first_turn and not issues and source_count > 0:
            self.semantic_cache.set(
                question_en, language, final,
                meta={"source_count": source_count, "refinement_used": meta["refinement_used"]},
                query_embedding=cache_query_emb,
            )

        log_query_metrics(
            question, model=GROQ_MODEL,
            latency_ms=(time.time() - t0) * 1000,
            refinement_used=meta["refinement_used"],
            validation_issues=issues,
            source_count=source_count,
            answer_chars=len(final),
            topics=meta["topics"],
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            retrieval_timings=self.last_retrieval_timings,
            cache_hit=False,
            model_b_used=meta.get("model_b_used", False),
        )
        meta["source_count"] = source_count
        return final, meta

    def query(self, question: str, conversation_history=None, language='en', top_k: int = 8) -> str:
        query_start_time = time.time()
        print(f"\n{'='*60}")
        print(f"⏱️ [QUERY START] {time.strftime('%H:%M:%S')} - Question: {question[:50]}...")
        print(f"{'='*60}")
        
        try:
            if self.api_key_missing:
                return ("Error generating answer: Missing GROQ_API_KEY. "
                        "Set GROQ_API_KEY in your .env file, then restart.")
            
            if not self.index_initialized:
                self.load_or_create_index()
            
            self.load_embedding_model()
            self.load_llm()
            context = self._retrieve_context(question, RAG_TOP_K)
            
            conversation_context = self._trim_conversation(conversation_history)
            
            output_language = LANGUAGES.get(language, 'English')
            disable_refinement = DISABLE_REFINEMENT
            
            question_for_model = question
            if language != 'en':
                question_for_model = translate_text(question, 'en', language)
            
            jurisdiction = "India"
            if conversation_history:
                for msg in conversation_history:
                    content = msg.get('content', '').lower()
                    if 'jurisdiction:' in content:
                        jurisdiction = content.split('jurisdiction:')[-1].strip().title()
                        break
            
            generation_prompt = build_generation_prompt(
                context=context,
                conversation_context=conversation_context,
                question=question_for_model,
                output_language=output_language,
                jurisdiction=jurisdiction,
                topic_guidance=get_topic_guidance(question_for_model),
            )

            # Retry logic for rate limits
            max_retries = 3
            retry_delay = 2  # Start with 2 seconds
            initial_answer = None  # Initialize to avoid UnboundLocalError
            model_a_start = time.time()  # Start timing for Model A
            
            for attempt in range(max_retries):
                try:
                    api_start = time.time()
                    initial_answer = call_groq_api(generation_prompt, GROQ_API_KEY)
                    api_time = time.time() - api_start
                    model_a_time = time.time() - model_a_start
                    print(f"✅ Model A: Initial answer generated in {api_time:.3f}s")
                    print(f"⏱️ [TIMING] Model A total (Step 1): {model_a_time:.3f}s")
                    break  # Success, exit retry loop
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "quota" in error_str.lower() or "rate limit" in error_str.lower():
                        if attempt < max_retries - 1:
                            # Extract retry delay from error if available
                            delay_match = re.search(r'retry in (\d+\.?\d*)s', error_str)
                            if delay_match:
                                retry_delay = float(delay_match.group(1)) + 5  # Add buffer
                            else:
                                retry_delay = retry_delay * (2 ** attempt)  # Exponential backoff
                            
                            print(f"⚠️ Rate limit hit. Retrying in {retry_delay:.1f} seconds... (Attempt {attempt + 1}/{max_retries})")
                            time.sleep(retry_delay)
                            continue  # Retry
                        else:
                            # All retries exhausted
                            return ("⚠️ Rate limit exceeded after all retries. Please wait a few minutes and try again, "
                                   "or upgrade to paid tier. You can also set DISABLE_REFINEMENT=true to reduce API calls. "
                                   f"Error: {error_str[:200]}")
                    else:
                        # Non-rate-limit error, raise immediately
                        raise
            
            # Check if initial_answer was set (should always be set if we reach here)
            if initial_answer is None:
                return ("⚠️ Failed to generate initial answer. Please try again or check your API key.")
            
            # STEP 2: MODEL B CRITIQUE (skip if refinement disabled)
            print(f"\n{'─'*60}")
            print("🔄 STEP 2: Model B - Generating critique...")
            print(f"{'─'*60}")
            model_b_start = time.time()
            critique = None
            if not disable_refinement:
                critique = generate_critique_with_gemma(question, initial_answer)
                model_b_time = time.time() - model_b_start
                print(f"⏱️ [TIMING] Model B total (Step 2): {model_b_time:.3f}s")
            else:
                print("ℹ️ Refinement disabled (DISABLE_REFINEMENT=true)")
            
            # STEP 3: MODEL A REFINEMENT (if critique available and not disabled)
            print(f"\n{'─'*60}")
            print("🔄 STEP 3: Model A - Refining answer based on critique...")
            print(f"{'─'*60}")
            model_a_refine_start = time.time()
            if not disable_refinement and critique and critique.strip():
                # Extract only the critique text, not the HTML formatting
                critique_text = critique
                # Remove HTML tags if present
                import re
                critique_text = re.sub(r'<[^>]+>', '', critique_text)
                # Get just the key issues, not the full HTML table
                critique_summary = critique_text[:500] if len(critique_text) > 500 else critique_text
                
                refinement_prompt = build_refinement_prompt(
                    initial_answer=initial_answer,
                    output_language=output_language,
                    critique_summary=critique_summary,
                    is_followup=bool(conversation_history),
                )

                # Retry logic for refinement step
                for attempt in range(max_retries):
                    try:
                        refine_api_start = time.time()
                        final_answer = call_groq_api(refinement_prompt, GROQ_API_KEY)
                        refine_api_time = time.time() - refine_api_start
                        refine_total_time = time.time() - model_a_refine_start
                        print(f"✅ Model A: Answer refined successfully in {refine_api_time:.3f}s")
                        print(f"⏱️ [TIMING] Model A refinement total (Step 3): {refine_total_time:.3f}s")
                        break
                    except Exception as e:
                        error_str = str(e)
                        if "429" in error_str or "quota" in error_str.lower() or "rate limit" in error_str.lower():
                            if attempt < max_retries - 1:
                                delay_match = re.search(r'retry in (\d+\.?\d*)s', error_str)
                                if delay_match:
                                    retry_delay = float(delay_match.group(1)) + 5
                                else:
                                    retry_delay = retry_delay * (2 ** attempt)
                                
                                print(f"⏱️ [RATE LIMIT] Groq API rate limit hit. Retrying in {retry_delay:.1f}s... (Attempt {attempt + 1}/{max_retries})")
                                time.sleep(retry_delay)
                                continue
                            else:
                                # Fallback to initial answer if refinement fails
                                print("⚠️ Refinement failed due to rate limit. Using initial answer.")
                                final_answer = initial_answer
                                break
                        else:
                            raise
            else:
                # Use initial answer if critique unavailable or refinement disabled
                if disable_refinement:
                    print("ℹ️ Using initial answer (refinement disabled)")
                else:
                    print("⚠️ Using initial answer (critique unavailable)")
                final_answer = initial_answer
            
            clean_start = time.time()
            unwanted_phrases = [
                "Revised Answer",
                "Expert Critique Response", 
                "Final Assessment",
                "The revised answer",
                "revised answer",
                "expert critique",
                "final assessment",
                "Additional Guidance",
                "Disclaimer",
                "Greetings and Introduction",
                "Dear Client",
                "Dear client",
                "I hope this response finds you well",
                "As a legal AI advisor",
                "I am here to assist",
                "I am DrLAW"
            ]
            
            # Remove sections that start with these phrases (but preserve HTML tables)
            lines = final_answer.split('\n')
            cleaned_lines = []
            skip_section = False
            in_table = False
            
            for i, line in enumerate(lines):
                line_lower = line.lower().strip()
                
                # Track if we're inside an HTML table
                if '<table' in line_lower:
                    in_table = True
                if '</table>' in line_lower:
                    in_table = False
                    cleaned_lines.append(line)
                    continue
                
                # If inside table, always keep the line
                if in_table:
                    cleaned_lines.append(line)
                    continue
                
                # Check if this line starts an unwanted section
                if any(phrase.lower() in line_lower[:50] for phrase in unwanted_phrases):
                    skip_section = True
                    continue
                # Skip rating/assessment lines
                if skip_section and ('rating' in line_lower or 'assessment' in line_lower or '%' in line or 'factual accuracy:' in line_lower or 'logical reasoning:' in line_lower):
                    continue
                if skip_section and line.strip() == '':
                    skip_section = False
                    continue
                skip_section = False
                cleaned_lines.append(line)
            
            final_answer = '\n'.join(cleaned_lines)
            
            # Remove greeting paragraphs at the start
            lines = final_answer.split('\n')
            start_idx = 0
            for i, line in enumerate(lines):
                line_lower = line.lower().strip()
                if any(greeting in line_lower for greeting in ['dear', 'greeting', 'hope this', 'as a legal', 'i am here', 'i am drlaw']):
                    start_idx = i + 1
                elif line.strip() and not any(greeting in line_lower for greeting in ['dear', 'greeting', 'hope this']):
                    break
            
            if start_idx > 0:
                final_answer = '\n'.join(lines[start_idx:])
            
            # Remove any remaining unwanted phrases
            for phrase in unwanted_phrases:
                final_answer = final_answer.replace(phrase, '')
                final_answer = final_answer.replace(phrase.lower(), '')
            
            clean_time = time.time() - clean_start
            print(f"⏱️ [TIMING] Answer cleaning: {clean_time:.3f}s")
            
            # Translate if needed (preserve HTML tables)
            translate_start = time.time()
            if language != 'en':
                print(f"🔄 Translating answer to {output_language} (preserving HTML tables)...")
                # Split by HTML tags, translate only text content
                import re
                parts = re.split(r'(<[^>]+>)', final_answer)
                translated_parts = []
                
                for part in parts:
                    if part.startswith('<') and part.endswith('>'):
                        # This is an HTML tag, keep it as-is
                        translated_parts.append(part)
                    elif part.strip():
                        # This is text content, translate it
                        translated_text = translate_text(part, language, 'en')
                        translated_parts.append(translated_text)
                    else:
                        translated_parts.append(part)
                
                final_answer = ''.join(translated_parts)
                translate_time = time.time() - translate_start
                print(f"✅ Translation complete in {translate_time:.3f}s")
                print(f"⏱️ [TIMING] Translation: {translate_time:.3f}s")
            
            total_query_time = time.time() - query_start_time
            print(f"\n{'='*60}")
            print(f"⏱️ [QUERY COMPLETE] Total time: {total_query_time:.3f}s ({total_query_time/60:.2f} minutes)")
            print(f"{'='*60}\n")
            print("✅ Final answer ready")
            return final_answer
            
        except Exception as e:
            error_str = str(e)
            print(f"❌ Error in query: {error_str}")
            
            # Provide user-friendly error messages
            if "429" in error_str or "quota" in error_str.lower() or "rate limit" in error_str.lower():
                return ("⚠️ **Rate Limit Exceeded**\n\n"
                       "You've exceeded the API rate limits. This happens because:\n"
                       "- V2 architecture makes 2 API calls per question (generate + refine)\n"
                       "- Free tier allows ~15 requests/minute\n\n"
                       "**Solutions:**\n"
                       "1. Wait 1-2 minutes and try again\n"
                       "2. Upgrade to paid tier: https://aistudio.google.com/app/usage\n"
                       "3. Set DISABLE_REFINEMENT=true to use 1 API call per question\n\n"
                       "The system will automatically retry, but you may need to wait.")
            else:
                return f"Error generating answer: {error_str[:500]}"

# Initialize RAG system with Supabase client
rag = RAGSystem(api_key=GROQ_API_KEY, supabase_client=supabase)

_rag_initialized = False

def initialize_rag_system():
    global _rag_initialized
    if _rag_initialized:
        print("RAG system already initialized, skipping...")
        return
    
    print("Initializing RAG system (this happens once at startup)...")

    # Ingest every *.pdf shipped alongside the app directly from disk — this
    # is the full legal corpus (Constitution, BNS/BNSS/BSA-era codes, Banking
    # Regulation Act, Motor Vehicles Act, Prevention of Corruption Act, Code
    # of Civil Procedure, etc.), not just constitution.pdf. Already-ingested
    # files are skipped, so this is a no-op on every restart after the first.
    result = rag.ingest_local_pdfs(os.path.dirname(os.path.abspath(__file__)))
    print(result)

    _rag_initialized = True
    print("✅ RAG system initialization complete. PDFs processed and indexed.")

# Database helper functions
def get_user_by_email(email):
    try:
        if not supabase:
            print("❌ ERROR: Supabase client not initialized")
            return None
        response = supabase.table("users").select("*").eq("email", email).execute()
        return response.data[0] if response.data else None
    except Exception as e:
        print(f"❌ Error getting user by email: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_user(username, email, password_hash=None, google_id=None, phone_number=None):
    try:
        if not supabase:
            print("❌ ERROR: Supabase client not initialized - cannot create user")
            return None
        user_data = {"username": username, "email": email}
        if password_hash:
            user_data["password_hash"] = password_hash
        if google_id:
            user_data["google_id"] = google_id
        if phone_number:
            # users.phone_number is numeric in Supabase - keep digits only
            digits = re.sub(r"\D", "", str(phone_number))
            if digits:
                user_data["phone_number"] = int(digits)
            
        response = supabase.table("users").insert(user_data).execute()
        return response.data[0]["user_id"]
    except Exception as e:
        print(f"❌ Error creating user: {e}")
        import traceback
        traceback.print_exc()
        return None

# ─────────────────────────────────────────────────────────────
# Conversations live inside the `chats` table (recovered schema
# has no separate `conversations` table). Every chat row carries
# a `title`; rows sharing a title (per user) form one
# conversation, so renames persist in chats.title as required.
# ─────────────────────────────────────────────────────────────

def generate_conversation_title(first_question):
    text = (first_question or "").strip()
    title = text[:50].strip()
    if not title:
        title = "New chat"
    if len(text) > 50:
        title += "..."
    return title

def get_conversations(user_id):
    """Return [{title, updated_at}] newest-first, backfilling any
    legacy rows whose title is still null."""
    try:
        if not supabase:
            print("❌ ERROR: Supabase client not initialized - cannot get conversations")
            return []
        if not user_id or str(user_id).strip() in ("None", ""):
            return []

        response = supabase.table("chats").select("chat_id,title,question,timestamp") \
            .eq("user_id", user_id).order("timestamp", desc=True).execute()
        rows = response.data or []

        # Backfill null titles so old chats show up with real names
        existing_titles = {r["title"] for r in rows if r.get("title")}
        for r in rows:
            if not r.get("title"):
                base = generate_conversation_title(r.get("question"))
                title, n = base, 2
                while title in existing_titles:
                    title = f"{base} ({n})"
                    n += 1
                supabase.table("chats").update({"title": title}).eq("chat_id", r["chat_id"]).execute()
                r["title"] = title
                existing_titles.add(title)

        conversations = {}
        for r in rows:  # rows are newest-first
            t = r["title"]
            if t not in conversations:
                conversations[t] = {"title": t, "updated_at": r["timestamp"]}
        return list(conversations.values())
    except Exception as e:
        print(f"❌ Error getting conversations: {e}")
        import traceback
        traceback.print_exc()
        return []

def conversation_exists(user_id, title):
    try:
        response = supabase.table("chats").select("chat_id").eq("user_id", user_id).eq("title", title).limit(1).execute()
        return bool(response.data)
    except Exception as e:
        print(f"❌ Error checking conversation: {e}")
        return False

def rename_conversation(user_id, old_title, new_title):
    try:
        if not supabase:
            return False, "Database not available"
        new_title = (new_title or "").strip()[:100]
        if not new_title:
            return False, "Title cannot be empty"
        if new_title == old_title:
            return True, new_title
        if conversation_exists(user_id, new_title):
            return False, "You already have a chat with this name"
        supabase.table("chats").update({"title": new_title}).eq("user_id", user_id).eq("title", old_title).execute()
        return True, new_title
    except Exception as e:
        print(f"❌ Error renaming conversation: {e}")
        return False, "Rename failed"

def delete_conversation(user_id, title):
    try:
        supabase.table("chats").delete().eq("user_id", user_id).eq("title", title).execute()
        return True
    except Exception as e:
        print(f"Error deleting conversation: {e}")
        return False

def save_chat(user_id, question, answer, title=None):
    if not user_id:
        raise ValueError("user_id is required")
    try:
        if not supabase:
            print("❌ ERROR: Supabase client not initialized - cannot save chat")
            return
        chat_data = {
            "user_id": user_id,
            "question": question,
            "answer": answer
        }
        if title:
            chat_data["title"] = title
        supabase.table("chats").insert(chat_data).execute()
    except Exception as e:
        print(f"Error saving chat: {e}")
        raise

def get_chat_history(user_id, title=None):
    try:
        query = supabase.table("chats").select("*").eq("user_id", user_id)
        if title:
            query = query.eq("title", title)
        response = query.order("timestamp", desc=False).execute()
        return response.data
    except Exception as e:
        print(f"Error getting chat history: {e}")
        return []

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            # For API calls (JSON requests), return JSON error
            if request.is_json or request.path.startswith('/api'):
                return jsonify({'error': 'Authentication required. Please log in.'}), 401
            # For web requests, redirect to login
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    return render_template('landing.html')

@app.route('/chat')
@login_required
def chat_page():
    return render_template('chat.html')

@app.route('/privacy')
def privacy_page():
    return render_template('privacy.html')

@app.route('/terms')
def terms_page():
    return render_template('terms.html')

@app.route('/about')
def about_page():
    return render_template('about.html')

@app.route('/features/<feature>')
def features_page(feature):
    if feature not in FEATURES:
        return redirect(url_for('index'))
    data = FEATURES[feature]
    if data.get("live_url") and not data.get("coming_soon"):
        return redirect(url_for(data["live_url"]))
    return render_template(
        'feature.html',
        feature_data=data,
        page_title=f"{data['title']} | {SITE_NAME}",
        meta_description=data['description'],
    )

# ── Legal Search (hybrid vector + knowledge graph) ──
# Universal search is built into chat RAG — redirect standalone page
@app.route('/search')
@login_required
def legal_search():
    return redirect(url_for('chat_page'))

@app.route('/api/search', methods=['POST'])
@login_required
@rate_limit
def api_legal_search():
    data = request.json or {}
    query = data.get('query', '').strip()
    if not query:
        return jsonify({'error': 'Query required'}), 400
    rag.load_or_create_index()
    query_emb = rag.encode_query(query)
    context, citations, timings = pipeline_retrieve(
        query, query_emb, rag.chunks_by_id, rag.vector_store, rag.bm25_index, rag.knowledge_graph,
        top_k_fused=RAG_TOP_K_FUSED, top_k_final=RAG_TOP_K, max_context_chars=RAG_CONTEXT_MAX_CHARS,
        embed_fn=rag._encode_passages,
    )
    results = [
        {
            'text': (rag.chunks_by_id.get(c.get('chunk_id'), {}) or {}).get('text', '')[:500],
            'source': c.get('source', ''),
            'page': c.get('page', 'N/A'),
        }
        for c in citations
    ]
    entities = rag.knowledge_graph.extract_entities(query)
    return jsonify({
        'query': query,
        'results': results,
        'entities_detected': [e['label'] for e in entities],
        'graph_entities': len(rag.knowledge_graph.nodes),
        'search_type': 'hybrid (dense vector + BM25 + knowledge graph, RRF-fused, cross-encoder reranked)',
        'timings_ms': timings,
    })

# ── Contract Genome ──
@app.route('/contract')
@login_required
def contract_page():
    return render_template('contract.html', page_title=f"Contract Genome | {SITE_NAME}")

@app.route('/api/contract/analyze', methods=['POST'])
@login_required
@rate_limit
def api_contract_analyze():
    data = request.json or {}
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'Contract text required'}), 400
    result = analyze_contract(text)
    if result.get('error'):
        return jsonify(result), 400
    return jsonify(result)

# ── Finance / ITR Analysis ──
@app.route('/finance')
@login_required
def finance_page():
    return render_template('finance.html', page_title=f"Tax & Accounts | {SITE_NAME}")

@app.route('/api/finance/analyze', methods=['POST'])
@login_required
@rate_limit
def api_finance_analyze():
    data = request.json or {}
    text = data.get('text', '')
    doc_type = data.get('doc_type', 'balance_sheet')
    result = analyze_financial_docs(text, doc_type)
    if result.get('error'):
        return jsonify(result), 400
    return jsonify(result)

# ── Legal News Digest ──
@app.route('/news')
def legal_news_page():
    items = legal_news.get_todays_digest()
    return render_template('legal_news.html', news_items=items, page_title=f"Legal News | {SITE_NAME}")

@app.route('/api/news/subscribe', methods=['POST'])
def api_news_subscribe():
    data = request.json or request.form or {}
    email = data.get('email', '')
    ok, msg = legal_news.subscribe(email)
    if request.is_json or request.headers.get('X-Requested-With') == 'fetch':
        return jsonify({'success': ok, 'message': msg}), (200 if ok else 400)
    flash(msg, 'success' if ok else 'danger')
    return redirect(url_for('legal_news_page'))

@app.route('/api/news/unsubscribe', methods=['GET', 'POST'])
def api_news_unsubscribe():
    email = (request.json or request.form or request.args).get('email', '')
    if email:
        legal_news.unsubscribe(email)
    return jsonify({'message': 'Unsubscribed.'})

@app.route('/api/news/send-digest', methods=['POST'])
@login_required
def api_send_digest():
    result = legal_news.send_digest_to_all()
    return jsonify(result)

# ── Lawyer Dashboard ──
@app.route('/lawyer/dashboard')
@login_required
def lawyer_dashboard():
    user_id = session.get('user_id')
    lawyer = lawyer_service.get_lawyer_by_user(user_id)
    leads = lawyer_service.get_all_leads_for_lawyer(lawyer['id']) if lawyer else []
    bookings = lawyer_service.get_bookings_for_lawyer(lawyer['id']) if lawyer else []
    return render_template('lawyer_dashboard.html',
        lawyer=lawyer, leads=leads, bookings=bookings,
        page_title=f"Lawyer Dashboard | {SITE_NAME}")

@app.route('/api/lawyer/register', methods=['POST'])
@login_required
def api_lawyer_register():
    ok, msg, lawyer = lawyer_service.register_lawyer(session['user_id'], request.json or {})
    return jsonify({'success': ok, 'message': msg, 'lawyer': lawyer}), (200 if ok else 400)

@app.route('/api/lawyer/leads/<lead_id>/accept', methods=['POST'])
@login_required
def api_accept_lead(lead_id):
    lawyer = lawyer_service.get_lawyer_by_user(session['user_id'])
    if not lawyer:
        return jsonify({'error': 'Not registered as lawyer'}), 403
    ok, msg = lawyer_service.accept_lead(lead_id, lawyer['id'])
    return jsonify({'success': ok, 'message': msg}), (200 if ok else 400)

@app.route('/api/lawyer/leads/<lead_id>/reject', methods=['POST'])
@login_required
def api_reject_lead(lead_id):
    lawyer = lawyer_service.get_lawyer_by_user(session['user_id'])
    if not lawyer:
        return jsonify({'error': 'Not registered as lawyer'}), 403
    ok, msg = lawyer_service.reject_lead(lead_id, lawyer['id'])
    return jsonify({'success': ok, 'message': msg}), (200 if ok else 400)

@app.route('/api/lawyer/bookings/<booking_id>/status', methods=['POST'])
@login_required
def api_update_booking_status(booking_id):
    lawyer = lawyer_service.get_lawyer_by_user(session['user_id'])
    if not lawyer:
        return jsonify({'error': 'Not registered as lawyer'}), 403
    status = (request.json or {}).get('status', '')
    ok, msg = lawyer_service.update_booking_status(booking_id, lawyer['id'], status)
    return jsonify({'success': ok, 'message': msg}), (200 if ok else 400)

@app.route('/api/lawyer/profile', methods=['POST'])
@login_required
def api_update_lawyer_profile():
    lawyer = lawyer_service.get_lawyer_by_user(session['user_id'])
    if not lawyer:
        return jsonify({'error': 'Not registered as lawyer'}), 403
    ok, msg = lawyer_service.update_lawyer_profile(lawyer['id'], request.json or {})
    return jsonify({'success': ok, 'message': msg}), (200 if ok else 400)

@app.route('/api/bookings/<booking_id>/cancel', methods=['POST'])
@login_required
def api_cancel_booking(booking_id):
    ok, msg = lawyer_service.cancel_booking(booking_id, session['user_id'])
    return jsonify({'success': ok, 'message': msg}), (200 if ok else 400)

@app.route('/api/leads', methods=['POST'])
@login_required
def api_create_lead():
    lead = lawyer_service.create_lead(session['user_id'], request.json or {})
    return jsonify({'success': True, 'lead': lead})

# ── Booking ──
@app.route('/book')
@login_required
def booking_page():
    specialty = request.args.get('specialty', '')
    city = request.args.get('city', '')
    lawyers_list = lawyer_service.get_lawyers(specialty, city)
    return render_template('booking.html',
        lawyers=lawyers_list, specialty=specialty, city=city,
        page_title=f"Book a Lawyer | {SITE_NAME}")

@app.route('/api/lawyers')
def api_lawyers():
    specialty = request.args.get('specialty', '')
    city = request.args.get('city', '')
    return jsonify({'lawyers': lawyer_service.get_lawyers(specialty, city)})

@app.route('/api/lawyers/<lawyer_id>/slots')
def api_lawyer_slots(lawyer_id):
    return jsonify({'slots': lawyer_service.get_available_slots(lawyer_id)})

@app.route('/api/bookings', methods=['POST'])
@login_required
@rate_limit
def api_create_booking():
    ok, msg, booking = lawyer_service.create_booking(session['user_id'], request.json or {})
    return jsonify({'success': ok, 'message': msg, 'booking': booking}), (200 if ok else 400)

@app.route('/api/bookings/mine')
@login_required
def api_my_bookings():
    return jsonify({'bookings': lawyer_service.get_bookings_for_user(session['user_id'])})

@app.route('/api/bookings/<booking_id>/rate', methods=['POST'])
@login_required
def api_rate_booking(booking_id):
    data = request.json or {}
    ok, msg = lawyer_service.rate_booking(booking_id, session['user_id'], int(data.get('rating', 5)), data.get('review', ''))
    return jsonify({'success': ok, 'message': msg}), (200 if ok else 400)

# ── Lawyer ↔ User secure chat ──
@app.route('/api/chat/lawyer/<booking_id>', methods=['GET'])
@login_required
def get_lawyer_chat(booking_id):
    booking = lawyer_service.get_booking_by_id(booking_id)
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    l = lawyer_service.get_lawyer(booking['lawyer_id'])
    lawyer_uid = l.get('user_id') if l else None
    if not lawyer_chat.can_access(booking, session['user_id'], lawyer_uid):
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify({'messages': lawyer_chat.get_thread(booking_id)})

@app.route('/api/chat/lawyer/<booking_id>', methods=['POST'])
@login_required
@rate_limit
def post_lawyer_chat(booking_id):
    data = request.json or {}
    text = data.get('text', '')
    booking = lawyer_service.get_booking_by_id(booking_id)
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    l = lawyer_service.get_lawyer(booking['lawyer_id'])
    lawyer_uid = l.get('user_id') if l else None
    if not lawyer_chat.can_access(booking, session['user_id'], lawyer_uid):
        return jsonify({'error': 'Unauthorized'}), 403
    lawyer = lawyer_service.get_lawyer_by_user(session['user_id'])
    role = 'lawyer' if lawyer and lawyer['id'] == booking['lawyer_id'] else 'user'
    msg = lawyer_chat.send_message(booking_id, session['user_id'], role, text)
    if msg.get('error'):
        return jsonify(msg), 400
    return jsonify({'message': msg})

@app.route('/robots.txt')
def robots_txt():
    content = f"""User-agent: *
Allow: /
Disallow: /chat
Disallow: /ask
Disallow: /admin/

User-agent: GPTBot
Allow: /

User-agent: CCBot
Allow: /

User-agent: Google-Extended
Allow: /

Sitemap: {SITE_URL.rstrip('/')}/sitemap.xml
"""
    return Response(content, mimetype='text/plain')

@app.route('/sitemap.xml')
def sitemap_xml():
    pages = [
        ('/', 'daily', '1.0'),
        ('/about', 'monthly', '0.8'),
        ('/privacy', 'monthly', '0.5'),
        ('/terms', 'monthly', '0.5'),
        ('/login', 'monthly', '0.6'),
        ('/signup', 'monthly', '0.7'),
        ('/news', 'daily', '0.9'),
        ('/book', 'weekly', '0.8'),
        ('/search', 'weekly', '0.8'),
        ('/contract', 'weekly', '0.8'),
        ('/lawyer/dashboard', 'weekly', '0.7'),
    ]
    for feat in FEATURES:
        pages.append((f'/features/{feat}', 'weekly', '0.8'))
    base = SITE_URL.rstrip('/')
    xml = '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    for path, freq, priority in pages:
        xml += f'  <url><loc>{base}{path}</loc><changefreq>{freq}</changefreq><priority>{priority}</priority></url>\n'
    xml += '</urlset>'
    return Response(xml, mimetype='application/xml')

@app.route('/llms.txt')
def llms_txt():
    content = f"""# {SITE_NAME}

> {SITE_DESCRIPTION}

## What is {SITE_NAME}?
{SITE_NAME} is an AI-powered legal guidance platform for India and 6 other jurisdictions.
It provides cited legal analysis using BNS, BNSS, BSA, Constitution, and case law.

## Key Pages
- Home: {SITE_URL}/
- About: {SITE_URL}/about
- Features: {SITE_URL}/features/search

## Contact
- Website: {SITE_URL}
"""
    return Response(content, mimetype='text/plain')

@app.route('/admin/metrics')
@login_required
def admin_metrics():
    """Private LLM performance metrics — visible to logged-in users only."""
    metrics = compute_metrics_summary(limit=1000)
    cache_stats = rag.semantic_cache.stats()
    rag_stats = {
        "chunks": len(rag.chunks),
        "vectors": rag.vector_store.count(),
        "graph_entities": len(rag.knowledge_graph.nodes),
        "graph_edges": len(rag.knowledge_graph.edges),
    }
    return render_template(
        'admin_metrics.html', page_title=f"Metrics | {SITE_NAME}",
        metrics=metrics, cache_stats=cache_stats, rag_stats=rag_stats,
    )

def post_login_redirect():
    role = request.args.get('role') or session.pop('login_role', None)
    if role == 'lawyer':
        return redirect(url_for('lawyer_dashboard'))
    if lawyer_service.get_lawyer_by_user(session.get('user_id')) and request.args.get('role') == 'lawyer':
        return redirect(url_for('lawyer_dashboard'))
    return redirect(url_for('chat_page'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return post_login_redirect()
    if request.method == 'GET' and request.args.get('role') == 'lawyer':
        session['login_role'] = 'lawyer'
    
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        role = request.form.get('role') or session.pop('login_role', None)
        wants_json = request.accept_mimetypes.best == 'application/json' or request.headers.get('X-Requested-With') == 'fetch'
        
        def fail(message, code=401):
            if wants_json:
                return jsonify({'error': message}), code
            flash(message, 'danger')
            return render_template('login.html', login_role=session.get('login_role') or request.form.get('role') or '')
        
        if not email or not password:
            return fail('Email and password are required', 400)
        
        if not supabase:
            return fail('Database connection error. Please contact support.', 500)
        
        user = get_user_by_email(email)
        
        if not user:
            print(f"⚠️ Login attempt failed: User not found for email: {email}")
            return fail('Invalid email or password')
        
        # Check if user has password_hash (not Google-only account)
        if 'password_hash' not in user or not user['password_hash']:
            print(f"⚠️ Login attempt failed: No password hash for user: {email}")
            return fail('This account was created with Google. Please use Google login.')
        
        # Verify password
        if check_password_hash(user['password_hash'], password):
            session['user_id'] = user['user_id']
            session['username'] = user.get('username', email.split('@')[0])
            session.permanent = True  # Make session persistent
            print(f"✅ User logged in: {user['user_id']} ({email})")
            if wants_json:
                dest = url_for('lawyer_dashboard') if role == 'lawyer' else url_for('chat_page')
                return jsonify({'status': 'ok', 'username': session['username'], 'redirect': dest})
            flash('Logged in successfully!', 'success')
            if role == 'lawyer':
                return redirect(url_for('lawyer_dashboard'))
            return redirect(url_for('chat_page'))
        else:
            print(f"⚠️ Login attempt failed: Invalid password for email: {email}")
            return fail('Invalid email or password')
    
    return render_template('login.html', login_role=session.get('login_role', request.args.get('role', '')))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if 'user_id' in session:
        return redirect(url_for('chat_page'))
        
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        phone_number = request.form.get('phone_number')
        wants_json = request.accept_mimetypes.best == 'application/json' or request.headers.get('X-Requested-With') == 'fetch'
        
        def fail(message, code=400):
            if wants_json:
                return jsonify({'error': message}), code
            flash(message, 'danger')
            return redirect(url_for('signup'))
        
        if not username or not email or not password:
            return fail('Name, email and password are required')
        
        if get_user_by_email(email):
            return fail('Email already registered', 409)
        
        try:
            password_hash = generate_password_hash(password)
            user_id = create_user(username, email, password_hash, phone_number=phone_number)
            if not user_id:
                return fail('Error creating account', 500)
            session['user_id'] = user_id
            session['username'] = username
            session.permanent = True
            if wants_json:
                return jsonify({'status': 'ok', 'username': username})
            flash('Account created successfully!', 'success')
            return redirect(url_for('chat_page'))
        except Exception as e:
            print(f"❌ Signup error: {e}")
            return fail('Error creating account', 500)
    
    return render_template('signup.html')

@app.route('/login/google')
def google_login():
    # Build the callback from the actual request host so the port always
    # matches whatever the app is running on (BACKEND_URL was hardcoded
    # to port 5000 while the app runs on 10000 - that broke OAuth).
    redirect_uri = url_for('google_authorize', _external=True)
    return google.authorize_redirect(redirect_uri)

@app.route('/login/google/authorize')
def google_authorize():
    try:
        token = google.authorize_access_token()
        user_info = token.get('userinfo')
        if not user_info:
            user_info = google.userinfo(token=token)
        google_id = user_info.get('sub') or user_info.get('id')
        email = user_info['email']
        
        response = supabase.table("users").select("*").eq("google_id", google_id).execute()
        user = response.data[0] if response.data else None
        
        if not user:
            response = supabase.table("users").select("*").eq("email", email).execute()
            user = response.data[0] if response.data else None
            
            if user:
                supabase.table("users").update({"google_id": google_id}).eq("user_id", user['user_id']).execute()
            else:
                username = user_info.get('name', email.split('@')[0])
                user_id = create_user(username=username, email=email, google_id=google_id, phone_number=None)
                if not user_id:
                    raise RuntimeError("Failed to create user from Google account")
                user = {'user_id': user_id, 'username': username}
        
        session['user_id'] = user['user_id']
        session['username'] = user['username']
        session.permanent = True
        return redirect(url_for('chat_page'))
    
    except Exception as e:
        print(f"❌ Google OAuth error: {e}")
        import traceback
        traceback.print_exc()
        flash('Error logging in with Google', 'danger')
        return redirect(url_for('login'))

@app.route('/logout', methods=['GET','POST'])
def logout():
    session.clear()
    if request.method == 'POST':
        return jsonify({'status': 'ok'})
    flash('Logged out successfully', 'success')
    return redirect(url_for('login'))

@app.route('/ask', methods=['POST'])
@login_required
@rate_limit
def ask():
    try:
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401
            
        data = request.json
        question = data.get('question')
        language = data.get('language', 'en')
        conversation_history = data.get('conversation_history', [])
        title = data.get('title') or data.get('conversation_id')

        valid, err = validate_question(question or '')
        if not valid:
            return jsonify({'error': err}), 400
        
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({'error': 'Authentication required. Please log in.'}), 401
            
        if not title:
            # Starting a new conversation: derive title from first question,
            # ensure uniqueness, and enforce the conversation limit
            existing = get_conversations(user_id)
            if len(existing) >= MAX_CONVERSATIONS:
                return jsonify({'error': f'Chat limit reached ({MAX_CONVERSATIONS}). Delete an old chat to start a new one.'}), 400
            base = generate_conversation_title(question)
            existing_titles = {c['title'] for c in existing}
            title, n = base, 2
            while title in existing_titles:
                title = f"{base} ({n})"
                n += 1
        
        answer = rag.query(question, conversation_history, language)
        save_chat(user_id, question, answer, title)
        
        return jsonify({
            'question': question,
            'answer': answer,
            'language': language,
            'title': title,
            'conversation_id': title
        })
        
    except Exception as e:
        print(f"🔍 DEBUG: ERROR in /ask route: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/ask/stream', methods=['POST'])
@login_required
@rate_limit
def ask_stream():
    """SSE streaming — quality two-pass answer streamed after generation."""
    try:
        data = request.json
        question = data.get('question')
        language = data.get('language', 'en')
        conversation_history = data.get('conversation_history', [])
        title = data.get('title') or data.get('conversation_id')

        valid, err = validate_question(question or '')
        if not valid:
            return jsonify({'error': err}), 400

        user_id = session.get('user_id')
        if not user_id:
            return jsonify({'error': 'Authentication required'}), 401

        if not title:
            existing = get_conversations(user_id)
            if len(existing) >= MAX_CONVERSATIONS:
                return jsonify({'error': f'Chat limit reached ({MAX_CONVERSATIONS}).'}), 400
            base = generate_conversation_title(question)
            existing_titles = {c['title'] for c in existing}
            title, n = base, 2
            while title in existing_titles:
                title = f"{base} ({n})"
                n += 1

        def generate():
            try:
                answer, meta = rag.generate_quality_answer(
                    question, conversation_history, language,
                )
                yield f"data: {json.dumps({'meta': {'sources': meta.get('source_count', 0), 'search': 'hybrid', 'refined': meta.get('refinement_used'), 'validated': len(meta.get('validation_issues', []))}})}\n\n"
                # Stream word-by-word for UX
                words = answer.split(' ')
                chunk_size = 4
                for i in range(0, len(words), chunk_size):
                    piece = ' '.join(words[i:i + chunk_size])
                    if i + chunk_size < len(words):
                        piece += ' '
                    yield f"data: {json.dumps({'token': piece})}\n\n"
                save_chat(user_id, question, answer, title)
                yield f"data: {json.dumps({'done': True, 'title': title, 'conversation_id': title})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)[:200]})}\n\n"

        return Response(generate(), mimetype='text/event-stream', headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
@app.route('/test', methods=['POST'])
def test_chat():
    try:
        data = request.json
        question = data.get('question', 'Test question')
        language = data.get('language', 'en')
        answer = rag.query(question, language=language)
        return jsonify({
            'question': question, 
            'answer': answer, 
            'language': language,
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500   

@app.route('/chat/history')
@login_required
def chat_history():
    title = request.args.get('title') or request.args.get('conversation_id')
    history = get_chat_history(session['user_id'], title)
    return jsonify([dict(row) for row in history])

@app.route('/conversations', methods=['GET'])
@login_required
def get_user_conversations():
    try:
        conversations = get_conversations(session['user_id'])
        return jsonify({'conversations': conversations, 'max': MAX_CONVERSATIONS})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/conversations/rename', methods=['POST'])
@login_required
def rename_user_conversation():
    try:
        data = request.json or {}
        old_title = (data.get('old_title') or '').strip()
        new_title = (data.get('new_title') or '').strip()
        if not old_title or not new_title:
            return jsonify({'error': 'old_title and new_title are required'}), 400
        if not conversation_exists(session['user_id'], old_title):
            return jsonify({'error': 'Conversation not found'}), 404
        ok, result = rename_conversation(session['user_id'], old_title, new_title)
        if ok:
            return jsonify({'status': 'renamed', 'title': result}), 200
        return jsonify({'error': result}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/conversations/delete', methods=['POST'])
@login_required
def delete_user_conversation():
    try:
        data = request.json or {}
        title = (data.get('title') or '').strip()
        if not title:
            return jsonify({'error': 'title is required'}), 400
        success = delete_conversation(session['user_id'], title)
        if success:
            return jsonify({'status': 'deleted'}), 200
        return jsonify({'error': 'Conversation not found or unauthorized'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'rag_initialized': rag.index_initialized if rag else False
    }), 200

def preload_model_b():
    # Model B now also runs as a parallel second-model self-reflection check
    # in the live groq refinement path (ENABLE_MODEL_B_PARALLEL_CRITIQUE), not
    # just REFINEMENT_MODE=="local" — preload it in either case so the first
    # real request isn't the one paying the (multi-second) cold-load cost.
    if DISABLE_REFINEMENT or not (REFINEMENT_MODE == "local" or ENABLE_MODEL_B_PARALLEL_CRITIQUE):
        print(f"ℹ️ Model B preload skipped (REFINEMENT_MODE={REFINEMENT_MODE}, "
              f"ENABLE_MODEL_B_PARALLEL_CRITIQUE={ENABLE_MODEL_B_PARALLEL_CRITIQUE}, DISABLE_REFINEMENT={DISABLE_REFINEMENT})")
        return
    import time
    time.sleep(1)
    print("\n" + "="*60)
    print("🔄 Pre-loading Model B (distilgpt2) at startup...")
    print("="*60)
    preload_start = time.time()
    try:
        load_critique_model()
        rag.embedding_model = None  # reset — Model B can corrupt torch state
        preload_time = time.time() - preload_start
        print(f"✅ Model B pre-loaded successfully in {preload_time:.3f}s")
        print("="*60 + "\n")
    except Exception as e:
        print(f"⚠️ Model B pre-loading failed: {e}")
        print("   Will load on first query (may be slower)")
        print("="*60 + "\n")

def initialize_rag_background():
    import time
    time.sleep(2)
    print("\n" + "="*60)
    print("🔄 Starting RAG system initialization in background...")
    print("="*60)
    rag_start = time.time()
    with app.app_context():
        try:
            initialize_rag_system()
            rag_time = time.time() - rag_start
            print(f"✅ RAG system initialization completed in {rag_time:.3f}s")
            print("="*60 + "\n")
        except Exception as e:
            print(f"❌ Error during RAG system initialization: {e}")
            print("="*60 + "\n")

_skip_background_init = os.environ.get("SKIP_BACKGROUND_INIT", "").lower() in ("1", "true", "yes")
if not _skip_background_init:
    print("\n🚀 Starting background initialization threads...")
    try:
        added = lawyer_service.merge_expanded_directory()
        if added:
            print(f"✅ Added {added} lawyers to directory (top 10 cities)")
    except Exception as e:
        print(f"⚠️ Lawyer directory merge skipped: {e}")
    model_b_thread = threading.Thread(target=preload_model_b, daemon=True)
    rag_thread = threading.Thread(target=initialize_rag_background, daemon=True)
    model_b_thread.start()
    rag_thread.start()
    print("✅ Background threads started (Model B pre-loading + RAG initialization)")

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)






