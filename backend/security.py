"""Security middleware: rate limiting, headers, input validation."""
import time
import re
from collections import defaultdict
from functools import wraps
from flask import request, jsonify

from config import RATE_LIMIT_PER_MINUTE, MAX_PROMPT_CHARS

# In-memory rate limit store (use Redis in production at scale)
_rate_buckets: dict[str, list[float]] = defaultdict(list)


def _client_ip() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


def check_rate_limit(identifier: str | None = None) -> tuple[bool, str]:
    key = identifier or _client_ip()
    now = time.time()
    window = 60.0
    bucket = _rate_buckets[key]
    _rate_buckets[key] = [t for t in bucket if now - t < window]
    if len(_rate_buckets[key]) >= RATE_LIMIT_PER_MINUTE:
        return False, "Rate limit exceeded. Please wait a minute before trying again."
    _rate_buckets[key].append(now)
    return True, ""


def rate_limit(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        user_key = None
        from flask import session
        if session.get("user_id"):
            user_key = f"user:{session['user_id']}"
        ok, msg = check_rate_limit(user_key)
        if not ok:
            return jsonify({"error": msg}), 429
        return f(*args, **kwargs)
    return decorated


def validate_question(text: str) -> tuple[bool, str]:
    if not text or not text.strip():
        return False, "Question cannot be empty."
    if len(text) > MAX_PROMPT_CHARS:
        return False, f"Question exceeds {MAX_PROMPT_CHARS} character limit."
    # Block obvious injection patterns
    if re.search(r"<\s*script|javascript:|on\w+\s*=", text, re.I):
        return False, "Invalid characters in question."
    return True, ""


def apply_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if request.is_secure or request.headers.get("X-Forwarded-Proto") == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response
