"""Detect legal topic from user query and inject curated law frameworks (reduces hallucination)."""
import re

TOPIC_KEYWORDS = {
    "will_succession": [
        r"\bwill\b", r"\btestament", r"\bprobate", r"\bsuccession", r"\binherit",
        r"\bbeneficiar", r"\bexecutor", r"\bgrandma", r"\bgrandmother", r"\buncle",
        r"\baunt", r"\bheir", r"\bbequeath",
    ],
    "police_fir": [
        r"\bpolice", r"\bfir\b", r"\bcomplaint", r"\bregister", r"\bstation",
        r"\brefus", r"\blodge",
    ],
    "domestic_violence": [
        r"\bdomestic violence", r"\bharass", r"\btortur", r"\babuse", r"\bthreat",
        r"\bintimidat", r"\bextort",
    ],
    "property": [
        r"\bland\b", r"\bproperty", r"\brent", r"\blandlord", r"\btenant",
        r"\bflat\b", r"\bhouse\b",
    ],
    "employment": [
        r"\bemploy", r"\bsalary", r"\bwage", r"\bterminat", r"\blabour", r"\blabor",
    ],
}

TOPIC_HINTS = {
    "will_succession": """
TOPIC-SPECIFIC LAW (prioritize these — do NOT substitute random constitutional articles):
• Indian Succession Act, 1925 — wills, executors, beneficiaries, probate, letters of administration
• If unauthorized transfer/forgery: BNS offences — cheating, criminal breach of trust, forgery, criminal intimidation (cite only if facts support)
• BNSS — right to register FIR (S.173); if police refuse → Superintendent of Police / Magistrate (S.175)
• Protection of Women from Domestic Violence Act, 2005 — civil protection, residence, monetary relief (NOT a BNS section number for "DV")
• Transfer of Property Act, 1882 — if immovable property involved
FORBIDDEN unless user asks about NE states: Article 371A, 371F, Bodoland, Nagaland special provisions.
FORBIDDEN: "Protection of Children from Domestic Violence Act, 2005" (not a standalone criminal Act with that name).
FORBIDDEN: telling user they "cannot" lodge a police complaint — explain remedies instead.
CASE LAW (if relevant): Dharma Shamrao Agalawe v. Pandurang Miragu Agalawe (will execution); H.V. Sarma v. S. Venkata Reddy (probate).
""",
    "police_fir": """
TOPIC-SPECIFIC LAW:
• BNSS S.173 — police MUST register FIR for cognizable offences; zero FIR / e-FIR where applicable
• BNSS S.175 — if refusal, complainant may approach Superintendent of Police
• Magistrate under BNSS can direct registration if police fail
• BNS — identify specific offence (cheating, theft, assault, criminal intimidation, etc.) from facts
Never say police complaint is impossible without explaining escalation steps.
""",
    "domestic_violence": """
TOPIC-SPECIFIC LAW:
• Protection of Women from Domestic Violence Act, 2005 — civil remedies, protection orders
• BNS — criminal intimidation, assault, wrongful restraint, extortion (match to facts)
• BNSS — FIR procedure as above
Do NOT map domestic violence to random BNS section numbers. Do NOT invent "BNS s.303/304 for DV".
""",
}


def detect_topics(question: str) -> list[str]:
    q = question.lower()
    found = []
    for topic, patterns in TOPIC_KEYWORDS.items():
        if any(re.search(p, q, re.I) for p in patterns):
            found.append(topic)
    return found or ["general"]


def get_topic_guidance(question: str) -> str:
    topics = detect_topics(question)
    parts = []
    for t in topics:
        if t in TOPIC_HINTS:
            parts.append(TOPIC_HINTS[t])
    if not parts:
        return """
GENERAL RULES:
• Only cite Acts/Sections directly relevant to the user's facts.
• Do NOT cite Article 371A/371F or state-specific constitutional special provisions unless the user mentions that state.
• If unsure of a section number, name the Act and offence in plain language — do NOT invent section numbers.
• Retrieved document excerpts are background only — do not copy irrelevant constitutional text into your answer.
"""
    return "\n".join(parts)
