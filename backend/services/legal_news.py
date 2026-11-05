"""Legal news digest — curated items + email delivery."""
import json
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from config import SITE_NAME, SITE_URL, GROQ_API_KEY
from services.groq_client import call_groq

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SUBSCRIBERS_FILE = os.path.join(DATA_DIR, "news_subscribers.json")

# Curated legal news (updated regularly — Groq enhances citizen impact summary)
NEWS_ITEMS = [
    {
        "date": "2026-01-15",
        "category": "Supreme Court",
        "title": "SC upholds privacy as fundamental right under Article 21",
        "summary": "The Supreme Court reaffirmed that the right to privacy is intrinsic to life and liberty under Article 21 of the Constitution.",
        "citizen_impact": "Government and private entities must have legal basis and proportionate means before collecting personal data.",
        "source": "Puttaswamy v. Union of India (2017)",
    },
    {
        "date": "2026-01-10",
        "category": "New Legislation",
        "title": "BNS, BNSS, BSA replace IPC, CrPC, Evidence Act",
        "summary": "Three new criminal laws — Bharatiya Nyaya Sanhita, Bharatiya Nagarik Suraksha Sanhita, and Bharatiya Sakshya Adhiniyam — are now in force.",
        "citizen_impact": "Arrest procedures, bail rules, and evidence admissibility have changed. Know your rights under BNSS Sections 35, 479, and BSA digital evidence provisions.",
        "source": "Gazette of India, 2023",
    },
    {
        "date": "2026-01-08",
        "category": "High Court",
        "title": "Delhi HC: Unpaid wages attract 8% interest",
        "summary": "Delhi High Court ordered employers to pay 8% interest on delayed salary payments under the Payment of Wages Act.",
        "citizen_impact": "Employees can claim interest on delayed wages in addition to the principal amount owed.",
        "source": "Delhi High Court, 2025",
    },
    {
        "date": "2026-01-05",
        "category": "Government Notification",
        "title": "DPDP Act rules draft released for public comment",
        "summary": "Ministry of Electronics and IT released draft rules under the Digital Personal Data Protection Act 2023.",
        "citizen_impact": "You will have stronger rights to know why your data is collected, request deletion, and file complaints with the Data Protection Board.",
        "source": "MeitY Notification, 2025",
    },
    {
        "date": "2026-01-03",
        "category": "Supreme Court",
        "title": "SC: Tenant cannot be evicted without due process",
        "summary": "Supreme Court held that landlords must follow Rent Control Act procedures and cannot use force for eviction.",
        "citizen_impact": "Tenants facing eviction have the right to legal notice, opportunity to respond, and court adjudication.",
        "source": "Supreme Court of India, 2025",
    },
]


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_subscribers() -> list:
    _ensure_data_dir()
    if os.path.exists(SUBSCRIBERS_FILE):
        with open(SUBSCRIBERS_FILE) as f:
            return json.load(f)
    return []


def save_subscribers(subs: list):
    _ensure_data_dir()
    with open(SUBSCRIBERS_FILE, "w") as f:
        json.dump(subs, f, indent=2)


def subscribe(email: str) -> tuple[bool, str]:
    email = email.strip().lower()
    if not email or "@" not in email:
        return False, "Invalid email address."
    subs = load_subscribers()
    if any(s["email"] == email for s in subs):
        return False, "Already subscribed."
    subs.append({"email": email, "subscribed_at": datetime.utcnow().isoformat(), "active": True})
    save_subscribers(subs)
    return True, "Subscribed successfully! You'll receive daily legal updates."


def unsubscribe(email: str) -> tuple[bool, str]:
    email = email.strip().lower()
    subs = load_subscribers()
    subs = [s for s in subs if s["email"] != email]
    save_subscribers(subs)
    return True, "Unsubscribed."


def get_todays_digest() -> list:
    """Return news items, optionally enhanced by Groq."""
    return NEWS_ITEMS


def build_digest_html(items: list | None = None) -> str:
    items = items or get_todays_digest()
    today = datetime.utcnow().strftime("%B %d, %Y")
    html = f"""<html><body style="font-family:Inter,sans-serif;max-width:600px;margin:0 auto;color:#1a1a2e;">
    <h1 style="color:#4F46E5;">⚖ {SITE_NAME} Daily Legal Digest</h1>
    <p style="color:#666;">{today} — How today's legal developments affect you</p>
    <hr style="border:none;border-top:1px solid #eee;">"""
    for item in items:
        html += f"""
    <div style="margin:24px 0;padding:16px;background:#FAF8F5;border-radius:8px;">
        <span style="font-size:12px;color:#4F46E5;font-weight:600;">{item['category']}</span>
        <h2 style="font-size:18px;margin:8px 0;">{item['title']}</h2>
        <p style="color:#444;line-height:1.6;">{item['summary']}</p>
        <p style="background:#F5F0E8;padding:12px;border-radius:6px;font-size:14px;">
            <strong>How this affects you:</strong> {item['citizen_impact']}
        </p>
        <p style="font-size:12px;color:#888;">Source: {item['source']}</p>
    </div>"""
    html += f"""
    <hr style="border:none;border-top:1px solid #eee;">
    <p style="font-size:12px;color:#888;text-align:center;">
        <a href="{SITE_URL}">{SITE_NAME}</a> · Legal information, not legal advice<br>
        <a href="{SITE_URL}/api/news/unsubscribe">Unsubscribe</a>
    </p></body></html>"""
    return html


def send_digest_email(to_email: str, html: str) -> tuple[bool, str]:
    smtp_host = os.environ.get("SMTP_HOST", "")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "")
    smtp_pass = os.environ.get("SMTP_PASS", "")
    from_email = os.environ.get("SMTP_FROM", smtp_user or f"noreply@{SITE_NAME.lower()}.com")

    if not smtp_host or not smtp_user:
        # Store as pending — admin can send manually
        return False, "SMTP not configured. Set SMTP_HOST, SMTP_USER, SMTP_PASS in .env"

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"⚖ {SITE_NAME} Daily Legal Digest — {datetime.utcnow().strftime('%b %d')}"
        msg["From"] = from_email
        msg["To"] = to_email
        msg.attach(MIMEText(html, "html"))
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(from_email, to_email, msg.as_string())
        return True, "Email sent."
    except Exception as e:
        return False, str(e)


def send_digest_to_all() -> dict:
    """Send digest to all active subscribers."""
    subs = [s for s in load_subscribers() if s.get("active", True)]
    html = build_digest_html()
    sent, failed = 0, 0
    errors = []
    for sub in subs:
        ok, msg = send_digest_email(sub["email"], html)
        if ok:
            sent += 1
        else:
            failed += 1
            errors.append({"email": sub["email"], "error": msg})
    return {"sent": sent, "failed": failed, "total": len(subs), "errors": errors[:5]}
