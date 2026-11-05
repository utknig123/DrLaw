"""Balance sheet & ITR analysis for citizens."""
import re
from services.groq_client import call_groq, truncate_prompt
from config import GROQ_API_KEY


def _extract_numbers(text: str) -> dict:
    """Pull common financial line items from pasted text."""
    patterns = {
        "total_assets": r"total\s*assets?\s*[:\-]?\s*(?:rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)",
        "total_liabilities": r"total\s*liabilit(?:y|ies)\s*[:\-]?\s*(?:rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)",
        "net_profit": r"net\s*profit\s*[:\-]?\s*(?:rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)",
        "gross_income": r"(?:gross|total)\s*(?:income|salary)\s*[:\-]?\s*(?:rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)",
        "tax_paid": r"(?:tax\s*paid|tds)\s*[:\-]?\s*(?:rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)",
    }
    out = {}
    lower = text.lower()
    for key, pat in patterns.items():
        m = re.search(pat, lower, re.I)
        if m:
            out[key] = m.group(1).replace(",", "")
    return out


def analyze_financial_docs(text: str, doc_type: str = "balance_sheet") -> dict:
    """Analyze balance sheet, P&L, or ITR data and return structured guidance."""
    if not text or len(text.strip()) < 30:
        return {"error": "Please paste at least 30 characters of financial data."}

    numbers = _extract_numbers(text)
    flags = []

    if doc_type == "balance_sheet" and numbers.get("total_assets") and numbers.get("total_liabilities"):
        try:
            assets = float(numbers["total_assets"])
            liabilities = float(numbers["total_liabilities"])
            diff_pct = abs(assets - liabilities) / max(assets, 1) * 100
            if diff_pct > 5:
                flags.append({
                    "level": "high",
                    "issue": "Balance sheet mismatch",
                    "detail": f"Total assets (₹{assets:,.0f}) and liabilities (₹{liabilities:,.0f}) differ by {diff_pct:.1f}%. Assets should equal liabilities plus equity.",
                })
        except ValueError:
            pass

    if doc_type == "itr" and not numbers.get("gross_income"):
        flags.append({
            "level": "medium",
            "issue": "Income not detected",
            "detail": "Could not find gross/total income line. Ensure you paste the ITR summary or Form 16 totals.",
        })

    prompt = truncate_prompt(f"""You are DrLaw Finance Assistant for Indian citizens. Analyze this {doc_type.replace('_', ' ')} data.
Provide HTML response with:
<p><strong>Overview</strong></p><p>[2-3 sentence summary]</p>
<p><strong>Key findings</strong></p><ul><li>[finding with numbers]</li></ul>
<p><strong>Errors or red flags</strong></p><ul><li>[issue or "None detected"]</li></ul>
<p><strong>ITR filing steps (if applicable)</strong></p><ol><li>[step on incometax.gov.in]</li></ol>
<p><strong>Documents needed</strong></p><ul><li>[doc]</li></ul>
Use plain language. Reference Indian tax rules (Old vs New regime if salary). No markdown.

DATA:
{text[:3000]}
""", 3500)

    summary_html = ""
    if GROQ_API_KEY:
        try:
            summary_html = call_groq(prompt, GROQ_API_KEY, temperature=0.3)
        except Exception as e:
            summary_html = f"<p>AI analysis unavailable: {str(e)[:120]}. Review the flags below.</p>"

    return {
        "doc_type": doc_type,
        "extracted": numbers,
        "flags": flags,
        "analysis_html": summary_html,
        "itr_portal": "https://www.incometax.gov.in",
        "steps": [
            "Gather Form 16, bank statements, and investment proofs",
            "Log in at incometax.gov.in → e-File → Income Tax Return",
            "Select ITR form (ITR-1 for salary up to ₹50L, ITR-2 for capital gains)",
            "Verify pre-filled data against your documents",
            "Claim deductions under Section 80C, 80D, HRA as applicable",
            "Validate and e-verify within 30 days of filing",
        ],
    }
