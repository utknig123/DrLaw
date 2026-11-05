"""AI Contract Genome — parse contracts into structured DNA."""
import json
import re
from services.groq_client import call_groq
from config import GROQ_API_KEY

CONTRACT_PROMPT = """Analyze this contract and return ONLY valid JSON (no markdown):

{{
  "dna_score": <0-100 integer, 100=perfectly balanced>,
  "summary": "<2 sentence overview>",
  "obligations": [{{"party": "...", "obligation": "...", "deadline": "..."}}],
  "penalties": [{{"trigger": "...", "penalty": "...", "amount": "..."}}],
  "liabilities": [{{"type": "...", "description": "...", "cap": "..."}}],
  "payment_terms": [{{"term": "...", "amount": "...", "schedule": "..."}}],
  "deadlines": [{{"event": "...", "date": "...", "consequence": "..."}}],
  "hidden_clauses": ["..."],
  "conflicting_clauses": [{{"clause_a": "...", "clause_b": "...", "conflict": "..."}}],
  "risky_clauses": [{{"clause": "...", "risk_level": "high|medium|low", "reason": "..."}}],
  "missing_clauses": ["..."],
  "recommendations": ["..."]
}}

Contract text:
{contract_text}
"""


def analyze_contract(contract_text: str) -> dict:
    if not contract_text or len(contract_text.strip()) < 50:
        return {"error": "Contract text too short (minimum 50 characters)."}

    if not GROQ_API_KEY:
        return {"error": "GROQ_API_KEY not configured."}

    # Truncate very long contracts
    text = contract_text[:12000]
    prompt = CONTRACT_PROMPT.format(contract_text=text)

    try:
        raw = call_groq(prompt, GROQ_API_KEY, temperature=0.2)
        # Extract JSON from response
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
            result["status"] = "success"
            return result
        return {"error": "Failed to parse contract analysis.", "raw": raw[:500]}
    except json.JSONDecodeError as e:
        return {"error": "Invalid analysis format returned.", "detail": str(e)}
    except Exception as e:
        return {"error": str(e)}
