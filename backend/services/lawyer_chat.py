"""Secure messaging between users and lawyers (per booking)."""
import json
import os
import uuid
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CHAT_FILE = os.path.join(DATA_DIR, "lawyer_messages.json")


def _ensure():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CHAT_FILE):
        with open(CHAT_FILE, "w") as f:
            json.dump({}, f)


def _load() -> dict:
    _ensure()
    with open(CHAT_FILE) as f:
        return json.load(f)


def _save(data: dict):
    _ensure()
    with open(CHAT_FILE, "w") as f:
        json.dump(data, f, indent=2)


def get_thread(booking_id: str) -> list:
    data = _load()
    return data.get(booking_id, [])


def send_message(booking_id: str, sender_id: str, sender_role: str, text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {"error": "Message cannot be empty"}
    msg = {
        "id": str(uuid.uuid4())[:8],
        "sender_id": sender_id,
        "sender_role": sender_role,
        "text": text[:2000],
        "timestamp": datetime.utcnow().isoformat(),
    }
    data = _load()
    data.setdefault(booking_id, []).append(msg)
    _save(data)
    return msg


def can_access(booking: dict, user_id: str, lawyer_user_id: str | None) -> bool:
    if booking.get("user_id") == user_id:
        return True
    if lawyer_user_id and lawyer_user_id == user_id:
        return True
    return False
