from flask_cors import CORS
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash
from authlib.integrations.flask_client import OAuth
import os
import json
import nltk
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer
import faiss
import nltk.data
import time
import requests
import urllib.parse
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from supabase import create_client, Client
from dotenv import load_dotenv
import threading
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import re
import sys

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

# Initialize Supabase client with error handling
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")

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

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# llama-3.1-8b-instant was shut down by Groq (Aug 16, 2026); use their recommended replacement
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")


critique_model = None
critique_tokenizer = None
critique_model_loaded = False

def translate_text(text, dest_language='hi', src_language='en'):
    try:
        if not text or text.strip() == '':
            return text
            
        # Split long text into chunks (Google Translate has URL length limits)
        max_chunk_length = 4000  # Safe chunk size
        chunks = []
        
        # If text is short, translate directly
        if len(text) <= max_chunk_length:
            chunks = [text]
        else:
            # Split by sentences or paragraphs to preserve meaning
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
        
        # Translate each chunk and combine
        translated_chunks = []
        for chunk in chunks:
            if not chunk.strip():
                continue
                
            # URL encode the chunk
            encoded_text = urllib.parse.quote(chunk)
            
            # Google Translate API endpoint
            url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={src_language}&tl={dest_language}&dt=t&q={encoded_text}"
            
            response = requests.get(url, timeout=15)
            if response.status_code == 200:
                translation_data = response.json()
                if translation_data and len(translation_data) > 0 and len(translation_data[0]) > 0:
                    # Concatenate all translation segments (not just first word!)
                    translated_segments = []
                    for segment in translation_data[0]:
                        if segment and len(segment) > 0:
                            translated_segments.append(segment[0])
                    if translated_segments:
                        translated_chunk = ''.join(translated_segments)
                        translated_chunks.append(translated_chunk)
                    else:
                        translated_chunks.append(chunk)  # Fallback to original
                else:
                    translated_chunks.append(chunk)  # Fallback to original
            else:
                print(f"Translation API error {response.status_code} for chunk")
                translated_chunks.append(chunk)  # Fallback to original
        
        # Combine all translated chunks
        if translated_chunks:
            return ' '.join(translated_chunks)
        else:
            return text  # Return original if all translations failed
        
    except Exception as e:
        print(f"Translation error: {e}")
        import traceback
        traceback.print_exc()
        return text  # Return original text on any error

LANGUAGES = {
    'en': 'English', 'hi': 'Hindi', 'bn': 'Bengali', 'te': 'Telugu', 'mr': 'Marathi',
    'ta': 'Tamil', 'gu': 'Gujarati', 'kn': 'Kannada', 'ml': 'Malayalam', 'pa': 'Punjabi', 'or': 'Odia'
}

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
                except ImportError:
                    print("⚠️ PEFT library not installed. Install it to use fine-tuned model:")
                    print("   pip install peft")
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
        critique_prompt = f"""Analyze this legal answer for errors in 8 categories:

1. Factual accuracy errors
2. Logical and reasoning errors  
3. Legal terminology errors
4. Completeness gaps
5. Compliance issues
6. Structural problems
7. Contextual relevance
8. Practical applicability

Question: {question[:200]}

Answer: {initial_answer[:1000]}

Provide critique in this format:
- Category 1: [issue or "OK"]
- Category 2: [issue or "OK"]
... (one line per category, be concise)"""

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

class TextChunker:
    def __init__(self, chunk_size: int = 500):
        self.chunk_size = chunk_size
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
    
    def chunk_text(self, text: str) -> list:
        sentences = nltk.sent_tokenize(text)
        chunks = []
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > self.chunk_size:
                chunks.append(current_chunk)
                current_chunk = sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        if current_chunk:
            chunks.append(current_chunk)
        return chunks

def call_groq_api(prompt: str, api_key: str) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    data = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 2048
    }
    response = requests.post(GROQ_API_URL, json=data, headers=headers, timeout=30)
    if response.status_code == 200:
        result = response.json()
        message = result["choices"][0]["message"]
        content = (message.get("content") or "").strip()
        if content:
            return content
        # Some Groq reasoning models may return empty content with reasoning filled
        reasoning = (message.get("reasoning") or "").strip()
        if reasoning:
            return reasoning
        raise Exception(f"Groq API returned empty content for model {GROQ_MODEL}")
    else:
        error_msg = f"Groq API error {response.status_code}: {response.text}"
        raise Exception(error_msg)

class RAGSystem:
    def __init__(self, api_key: str = None, supabase_client=None):
        if api_key is None:
            api_key = GROQ_API_KEY

        # Lazy loading components
        self.pdf_processor = None
        self.chunker = None
        self.embedding_model = None
        self.llm = None
        self.index = None
        self.chunks = []
        self.is_trained = False
        self.supabase = supabase_client
        self.pdf_bucket = "legal_pdfs"
        self.api_key_missing = False

        # Storage setup
        self.storage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage")
        os.makedirs(self.storage_dir, exist_ok=True)
        self.index_path = os.path.join(self.storage_dir, "faiss_index.bin")
        self.metadata_path = os.path.join(self.storage_dir, "chunks_metadata.json")

        # Initialize index as None - will be loaded lazily
        self.index = None
        self.index_initialized = False

        # Initialize API key only
        try:
            if not api_key:
                self.api_key_missing = True
                print("Warning: GROQ_API_KEY not set. Set GROQ_API_KEY in environment.")
            else:
                # Groq API key validated on first request
                pass
        except Exception as e:
            print(f"Warning: API init failed: {e}")
    
    def load_pdf_processor(self):
        if self.pdf_processor is None:
            self.pdf_processor = PDFProcessor()
    
    def load_chunker(self):
        if self.chunker is None:
            self.chunker = TextChunker()
    
    def load_embedding_model(self):
        if self.embedding_model is None:
            print("Loading sentence transformer model...")
            self.embedding_model = SentenceTransformer('paraphrase-albert-small-v2')
            print("Model loaded successfully")
    
    def load_llm(self):
        if self.api_key_missing:
            raise RuntimeError("GROQ_API_KEY is missing. Please set it in your environment.")
        if self.llm is None:
            self.llm = "groq_loaded"
    
    def load_or_create_index(self):
        if self.index_initialized:
            return
        
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                print("Loading existing FAISS index...")
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, 'r') as f:
                    self.chunks = json.load(f)
                self.index_initialized = True
                self.is_trained = len(self.chunks) > 0
                print(f"✅ Loaded existing index with {len(self.chunks)} chunks")
                return
            except Exception as e:
                print(f"⚠️ Failed to load existing index: {e}. Creating new one...")
        
        self.load_embedding_model()
        test_embedding = self.embedding_model.encode(["test"])
        dimension = test_embedding.shape[1]
        
        quantizer = faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIVFFlat(quantizer, dimension, 50)
        self.chunks = []
        self.index_initialized = True
        print(f"Created new FAISS index with dimension: {dimension}")
    
    def save_index_and_chunks(self):
        try:
            faiss.write_index(self.index, self.index_path)
            with open(self.metadata_path, 'w') as f:
                json.dump(self.chunks, f)
        except Exception as e:
            print(f"Error saving index: {e}")
    
    def download_and_process_pdf(self, pdf_name: str) -> str:
        try:
            # Ensure index is initialized
            if not self.index_initialized:
                self.load_or_create_index()
            
            self.load_pdf_processor()
            self.load_chunker()
            self.load_embedding_model()
            
            # Check if already processed
            if any(pdf_name in chunk.get('source', '') for chunk in self.chunks):
                return f"PDF {pdf_name} was already processed."
            
            # Download PDF from Supabase
            print(f"d {pdf_name} from Supabase...")
            pdf_data = self.supabase.storage.from_(self.pdf_bucket).download(pdf_name)
            
            # Save to temporary file
            temp_path = os.path.join(self.storage_dir, pdf_name)
            with open(temp_path, 'wb') as f:
                f.write(pdf_data)
            
            # Process the PDF
            text = self.pdf_processor.extract_text(temp_path)
            new_chunks = self.chunker.chunk_text(text)
            
            # Process chunks in batches to reduce memory peaks
            batch_size = 5
            for i in range(0, len(new_chunks), batch_size):
                batch_chunks = new_chunks[i:i+batch_size]
                embeddings = self.embedding_model.encode(batch_chunks)
                
                # Train index if needed
                if not self.is_trained and len(embeddings) >= 50:
                    self.index.train(embeddings.astype(np.float32))
                    self.is_trained = True
                
                # Add to index if trained
                if self.is_trained:
                    self.index.add(embeddings.astype(np.float32))
                
                # Add metadata
                chunk_metadata = [{'text': chunk, 'source': pdf_name} for chunk in batch_chunks]
                self.chunks.extend(chunk_metadata)
            
            self.save_index_and_chunks()
            
            # Clean up temporary file
            os.remove(temp_path)
            
            return f"Successfully processed {len(new_chunks)} chunks from {pdf_name}"
            
        except Exception as e:
            # Clean up if temp file was created
            temp_path = os.path.join(self.storage_dir, pdf_name)
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return f"Error processing PDF from Supabase: {str(e)}"
    
    def query(self, question: str, conversation_history=None, language='en', top_k: int = 3) -> str:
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
            query_embedding = self.embedding_model.encode([question])
            if len(self.chunks) == 0 or not self.is_trained:
                context = "No legal documents have been processed yet. The system is still initializing."
            else:
                try:
                    scores, indices = self.index.search(query_embedding.astype(np.float32), top_k)
                    context = " ".join([self.chunks[i]['text'] for i in indices[0] if i < len(self.chunks)])
                except Exception as e:
                    print(f"Error searching index: {e}")
                    context = "No legal documents have been processed yet. The system is still initializing."
            
            conversation_context = ""
            if conversation_history:
                conversation_context = "Previous conversation:\n"
                for message in conversation_history:
                    role = "User" if message.get('role') == 'user' else "DrLAW"
                    conversation_context += f"{role}: {message.get('content')}\n"
            
            output_language = LANGUAGES.get(language, 'English')
            disable_refinement = os.environ.get('DISABLE_REFINEMENT', 'false').lower() == 'true'
            
            question_for_model = question
            if language != 'en':
                question_for_model = translate_text(question, 'en', language)
            
            generation_prompt = f"""You are DrLAW, a legal AI advisor. Provide detailed legal advice based on the following context:

CONTEXT FROM LEGAL DOCUMENTS:
{context}

{conversation_context}

Current Question: {question_for_model}

CRITICAL: Format your response EXACTLY as follows with proper HTML table tags. DO NOT include any greetings, introductions, or "Dear Client" text. Start directly with the answer:

1. **Brief Answer** section (200-300 words) - explain the legal situation clearly

2. **Detailed Explanation** section with EXACTLY these HTML tables:

### Legal Roadmap
<table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; width: 100%;">
<thead>
<tr style="background-color: #f0f0f0;">
<th>Step</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr><td>1. [Step name]</td><td>[Description of the step]</td></tr>
<tr><td>2. [Step name]</td><td>[Description of the step]</td></tr>
<tr><td>3. [Step name]</td><td>[Description of the step]</td></tr>
</tbody>
</table>

### Required Documentation
<table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; width: 100%;">
<thead>
<tr style="background-color: #f0f0f0;">
<th>Document</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr><td>[Document name]</td><td>[Description of the document]</td></tr>
</tbody>
</table>

### Applicable Laws
<table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; width: 100%;">
<thead>
<tr style="background-color: #f0f0f0;">
<th>Law</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr><td>[Law name]</td><td>[Description of the law]</td></tr>
</tbody>
</table>

3. **Brief Conclusion** (2-3 sentences)

IMPORTANT: 
- DO NOT include greetings, introductions, "Dear Client", or any contextual text
- Start directly with the Brief Answer section
- Response MUST be in {output_language}
- Provide a COMPLETE, DETAILED answer with ALL sections and ALL tables
- The answer should be as detailed in {output_language} as it would be in English"""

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
                
                refinement_prompt = f"""You are DrLAW, a legal AI advisor. You previously provided this answer:

{initial_answer}

An expert critique has identified some areas for improvement. Revise your answer to address these issues.

CRITICAL: Maintain EXACTLY the same HTML table format with proper <table> tags. DO NOT include any greetings, introductions, or "Dear Client" text. Start directly with the answer:

1. **Brief Answer** section (200-300 words)

3. **Detailed Explanation** section with EXACTLY these HTML tables:

### Legal Roadmap
<table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; width: 100%;">
<thead>
<tr style="background-color: #f0f0f0;">
<th>Step</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr><td>1. [Step name]</td><td>[Description of the step]</td></tr>
</tbody>
</table>

### Required Documentation
<table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; width: 100%;">
<thead>
<tr style="background-color: #f0f0f0;">
<th>Document</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr><td>[Document name]</td><td>[Description of the document]</td></tr>
</tbody>
</table>

### Applicable Laws
<table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; width: 100%;">
<thead>
<tr style="background-color: #f0f0f0;">
<th>Law</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr><td>[Law name]</td><td>[Description of the law]</td></tr>
</tbody>
</table>

3. **Brief Conclusion** (2-3 sentences)

IMPORTANT: 
1. DO NOT include greetings, introductions, "Dear Client", or any contextual text
2. DO NOT include phrases like "Revised Answer", "Expert Critique Response", or "Final Assessment"
3. Start directly with the Brief Answer section
4. Provide the improved answer directly with proper HTML table tags
5. Provide a COMPLETE, DETAILED answer - as detailed in {output_language} as it would be in English
6. Answer MUST be in {output_language}

Provide your improved answer:"""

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
    
    pdf_files = ["constitution.pdf"]
    
    for pdf_file in pdf_files:
        print(f"Processing {pdf_file} from Supabase...")
        result = rag.download_and_process_pdf(pdf_file)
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

MAX_CONVERSATIONS = 10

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
    # Landing page for visitors; logged-in users go straight to chat
    if 'user_id' in session:
        return redirect(url_for('chat_page'))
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

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('chat_page'))
    
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        wants_json = request.accept_mimetypes.best == 'application/json' or request.headers.get('X-Requested-With') == 'fetch'
        
        def fail(message, code=401):
            if wants_json:
                return jsonify({'error': message}), code
            flash(message, 'danger')
            return render_template('login.html')
        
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
                return jsonify({'status': 'ok', 'username': session['username']})
            flash('Logged in successfully!', 'success')
            return redirect(url_for('chat_page'))
        else:
            print(f"⚠️ Login attempt failed: Invalid password for email: {email}")
            return fail('Invalid email or password')
    
    return render_template('login.html')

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
def ask():
    try:
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401
            
        data = request.json
        question = data.get('question')
        language = data.get('language', 'en')
        conversation_history = data.get('conversation_history', [])
        title = data.get('title') or data.get('conversation_id')  # title identifies the conversation

        if not question:
            return jsonify({'error': 'No question provided'}), 400
        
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
    import time
    time.sleep(1)
    print("\n" + "="*60)
    print("🔄 Pre-loading Model B (distilgpt2) at startup...")
    print("="*60)
    preload_start = time.time()
    try:
        load_critique_model()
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

print("\n🚀 Starting background initialization threads...")
model_b_thread = threading.Thread(target=preload_model_b, daemon=True)
rag_thread = threading.Thread(target=initialize_rag_background, daemon=True)
model_b_thread.start()
rag_thread.start()
print("✅ Background threads started (Model B pre-loading + RAG initialization)")

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)






