"""Detect and fix common legal hallucinations in model output."""
import re

# Patterns that indicate hallucination — (pattern, replacement or None to strip sentence)
HALLUCINATION_CHECKS = [
    (
        re.compile(r"Protection of Children from Domestic Violence Act", re.I),
        "Protection of Women from Domestic Violence Act, 2005 (for women; minors may seek relief through guardians and JJ Act where applicable)",
    ),
    (
        re.compile(r"BNS\s*s\.?\s*30[34].*domestic violence", re.I),
        None,  # remove — BNS 303/304 are NOT domestic violence provisions
    ),
    (
        re.compile(r"BNS\s*s\.?\s*303.*domestic violence", re.I),
        None,
    ),
    (
        re.compile(r"BNS\s*s\.?\s*304.*domestic violence", re.I),
        None,
    ),
    (
        re.compile(r"cannot lodge a complaint (?:in )?(?:the )?police", re.I),
        "may face difficulty registering a complaint initially, but you have legal remedies under BNSS to escalate",
    ),
    (
        re.compile(r"unable to lodge.*cannot", re.I),
        "should persist with written complaint and BNSS escalation if police refuse",
    ),
]

IRRELEVANT_ARTICLE = re.compile(
    r"Article\s+371[A-Z]?[^<]*?(?:Nagaland|Bodoland|Bodo|Sikkim)[^<]*",
    re.I,
)


def _question_mentions_ne_states(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in (
        "nagaland", "bodoland", "bodo", "371a", "371f", "sikkim", "mizoram",
        "arunachal", "manipur", "meghalaya",
    ))


REVISION_PREAMBLE = re.compile(
    r"^\s*(?:<h[1-6][^>]*>\s*)?(?:\*\*)?\s*(?:Revised|Corrected|Updated)\s+(?:Legal\s+)?Answer\s*:?\s*(?:\*\*)?\s*(?:</h[1-6]>)?\s*",
    re.I,
)


def validate_and_fix(html: str, question: str) -> tuple[str, list[str]]:
    """Return (fixed_html, list of issues found)."""
    issues = []
    out = html

    stripped = REVISION_PREAMBLE.sub("", out, count=1)
    if stripped != out:
        issues.append("Stripped leftover 'Revised Answer' preamble")
        out = stripped

    for pat, repl in HALLUCINATION_CHECKS:
        if pat.search(out):
            issues.append(f"Hallucination matched: {pat.pattern[:60]}")
            if repl is None:
                out = pat.sub("", out)
            else:
                out = pat.sub(repl, out)

    if not _question_mentions_ne_states(question):
        if IRRELEVANT_ARTICLE.search(out) or re.search(r"Article\s+371", out, re.I):
            issues.append("Irrelevant Article 371* provisions removed")
            out = IRRELEVANT_ARTICLE.sub("", out)
            # Remove bullet lines about Bodoland/Nagaland governance
            out = re.sub(
                r"<li[^>]*>[^<]*(?:Bodoland|371F|371A|Nagaland Governor)[^<]*</li>",
                "",
                out,
                flags=re.I,
            )

    # Clean empty list items
    out = re.sub(r"<ul>\s*</ul>", "", out)
    out = re.sub(r"<li>\s*</li>", "", out)

    return out.strip(), issues
