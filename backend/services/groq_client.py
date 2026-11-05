"""Groq API client with streaming, prompt size limits, 413 retry, and
connection pooling (a persistent requests.Session reuses TCP/TLS connections
across calls instead of renegotiating per request — meaningful latency win
on a small EC2 instance making several Groq calls per chat turn)."""
import json
import requests
from typing import Generator

from config import GROQ_API_URL, GROQ_MODEL, GROQ_MAX_TOKENS, GROQ_MAX_PROMPT_CHARS, GROQ_TOP_P

_session = requests.Session()
_adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
_session.mount("https://", _adapter)
_session.mount("http://", _adapter)


def truncate_prompt(prompt: str, max_chars: int | None = None) -> str:
    limit = max_chars or GROQ_MAX_PROMPT_CHARS
    if len(prompt) <= limit:
        return prompt
    # Keep question tail + trim middle context block
    marker = "Retrieved documents"
    if marker not in prompt:
        marker = "RETRIEVED LEGAL DOCUMENTS"
    if marker in prompt:
        pre, rest = prompt.split(marker, 1)
        post_marker = rest.split("\n\n", 1)
        ctx_block = post_marker[0] if post_marker else ""
        tail = post_marker[1] if len(post_marker) > 1 else ""
        budget = limit - len(pre) - len(tail) - 80
        if budget > 200:
            ctx_trim = ctx_block[:budget] + "\n...[context truncated]..."
            return pre + marker + ctx_trim + "\n\n" + tail
    head = prompt[: int(limit * 0.6)]
    tail = prompt[-int(limit * 0.3) :]
    return head + "\n\n...[truncated for API limits]...\n\n" + tail


def _post_groq(data: dict, api_key: str, stream: bool = False):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    return _session.post(
        GROQ_API_URL, json=data, headers=headers,
        timeout=120, stream=stream,
    )


def call_groq(prompt: str, api_key: str, temperature: float = 0.35, top_p: float | None = None) -> str:
    content, _ = call_groq_with_usage(prompt, api_key, temperature=temperature, top_p=top_p)
    return content


def call_groq_with_usage(prompt: str, api_key: str, temperature: float = 0.35, top_p: float | None = None) -> tuple[str, dict]:
    limits = [GROQ_MAX_PROMPT_CHARS, int(GROQ_MAX_PROMPT_CHARS * 0.65), 2400]
    last_err = None
    for limit in limits:
        trimmed = truncate_prompt(prompt, limit)
        data = {
            "model": GROQ_MODEL,
            "messages": [{"role": "user", "content": trimmed}],
            "temperature": temperature,
            "top_p": top_p if top_p is not None else GROQ_TOP_P,
            "max_tokens": GROQ_MAX_TOKENS,
        }
        response = _post_groq(data, api_key)
        if response.status_code == 200:
            payload = response.json()
            message = payload["choices"][0]["message"]
            content = (message.get("content") or "").strip()
            if not content:
                # Some Groq reasoning models return empty content and fill reasoning.
                content = (message.get("reasoning") or "").strip()
            if not content:
                raise Exception(f"Groq API returned empty content for model {GROQ_MODEL}")
            usage = payload.get("usage", {}) or {}
            return content, usage
        last_err = f"Groq API error {response.status_code}: {response.text}"
        if response.status_code not in (413, 429):
            break
    raise Exception(last_err or "Groq API request failed")


def stream_groq(prompt: str, api_key: str, temperature: float = 0.35, top_p: float | None = None) -> Generator[str, None, None]:
    limits = [GROQ_MAX_PROMPT_CHARS, int(GROQ_MAX_PROMPT_CHARS * 0.65), 2400]
    last_err = None
    for limit in limits:
        trimmed = truncate_prompt(prompt, limit)
        data = {
            "model": GROQ_MODEL,
            "messages": [{"role": "user", "content": trimmed}],
            "temperature": temperature,
            "top_p": top_p if top_p is not None else GROQ_TOP_P,
            "max_tokens": GROQ_MAX_TOKENS,
            "stream": True,
        }
        with _post_groq(data, api_key, stream=True) as resp:
            if resp.status_code == 200:
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload.strip() == "[DONE]":
                        return
                    try:
                        chunk = json.loads(payload)
                        content = chunk["choices"][0].get("delta", {}).get("content", "")
                        if content:
                            yield content
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                return
            last_err = f"Groq API error {resp.status_code}: {resp.text}"
            if resp.status_code not in (413, 429):
                break
    raise Exception(last_err or "Groq streaming request failed")
