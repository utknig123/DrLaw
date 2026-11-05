"""Lawyer dashboard, leads, and booking system."""
import json
import os
import uuid
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
LAWYERS_FILE = os.path.join(DATA_DIR, "lawyers.json")
BOOKINGS_FILE = os.path.join(DATA_DIR, "bookings.json")
LEADS_FILE = os.path.join(DATA_DIR, "leads.json")

# Seed verified lawyers
SEED_LAWYERS = [
    {"name": "Adv. Priya Sharma", "specialty": "Property & Tenancy", "city": "Mumbai", "experience": 12, "rating": 4.8, "fee": 2500, "phone": "+91-9876543210", "email": "priya.sharma@drlaw.example"},
    {"name": "Adv. Rajesh Kumar", "specialty": "Employment & Labour", "city": "Delhi", "experience": 15, "rating": 4.9, "fee": 3000, "phone": "+91-9876543211", "email": "rajesh.kumar@drlaw.example"},
    {"name": "Adv. Meera Patel", "specialty": "Family Law", "city": "Ahmedabad", "experience": 10, "rating": 4.7, "fee": 2000, "phone": "+91-9876543212", "email": "meera.patel@drlaw.example"},
    {"name": "Adv. Arjun Singh", "specialty": "Criminal & BNSS", "city": "Bangalore", "experience": 8, "rating": 4.6, "fee": 3500, "phone": "+91-9876543213", "email": "arjun.singh@drlaw.example"},
    {"name": "Adv. Kavitha Reddy", "specialty": "Consumer Rights", "city": "Hyderabad", "experience": 9, "rating": 4.8, "fee": 1800, "phone": "+91-9876543214", "email": "kavitha.reddy@drlaw.example"},
    {"name": "Adv. Sanjay Mehta", "specialty": "Corporate & Tax", "city": "Mumbai", "experience": 18, "rating": 4.9, "fee": 5000, "phone": "+91-9876543215", "email": "sanjay.mehta@drlaw.example"},
]


def _ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _init_seed():
    _ensure_dir()
    if not os.path.exists(LAWYERS_FILE):
        lawyers = []
        for seed in SEED_LAWYERS:
            lawyers.append({
                "id": str(uuid.uuid4())[:8],
                "user_id": None,
                "verified": True,
                "available": True,
                **seed,
            })
        with open(LAWYERS_FILE, "w") as f:
            json.dump(lawyers, f, indent=2)


def _load(path: str) -> list:
    _init_seed()
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def _save(path: str, data: list):
    _ensure_dir()
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def get_lawyers(specialty: str = "", city: str = "") -> list:
    lawyers = _load(LAWYERS_FILE)
    if specialty:
        lawyers = [l for l in lawyers if specialty.lower() in l.get("specialty", "").lower()]
    if city:
        lawyers = [l for l in lawyers if city.lower() in l.get("city", "").lower()]
    return lawyers


def get_lawyer(lawyer_id: str) -> dict | None:
    for l in _load(LAWYERS_FILE):
        if l["id"] == lawyer_id:
            return l
    return None


def register_lawyer(user_id: str, data: dict) -> tuple[bool, str, dict | None]:
    lawyers = _load(LAWYERS_FILE)
    if any(l.get("user_id") == user_id for l in lawyers):
        return False, "Already registered as a lawyer.", None
    lawyer = {
        "id": str(uuid.uuid4())[:8],
        "user_id": user_id,
        "verified": False,
        "available": True,
        "rating": 0,
        "name": data.get("name", ""),
        "specialty": data.get("specialty", ""),
        "city": data.get("city", ""),
        "experience": int(data.get("experience", 0)),
        "fee": int(data.get("fee", 2000)),
        "phone": data.get("phone", ""),
        "email": data.get("email", ""),
        "registered_at": datetime.utcnow().isoformat(),
    }
    lawyers.append(lawyer)
    _save(LAWYERS_FILE, lawyers)
    return True, "Registration submitted for verification.", lawyer


def create_lead(user_id: str, data: dict) -> dict:
    leads = _load(LEADS_FILE)
    lead = {
        "id": str(uuid.uuid4())[:8],
        "user_id": user_id,
        "issue": data.get("issue", ""),
        "category": data.get("category", "General"),
        "status": "pending",
        "lawyer_id": None,
        "created_at": datetime.utcnow().isoformat(),
    }
    leads.append(lead)
    _save(LEADS_FILE, leads)
    return lead


def get_leads_for_lawyer(lawyer_id: str) -> list:
    lawyer = get_lawyer(lawyer_id)
    if not lawyer:
        return []
    specialty = lawyer.get("specialty", "").lower()
    leads = _load(LEADS_FILE)
    pending = [l for l in leads if l["status"] == "pending"]
    # Match by category keywords
    matched = []
    for lead in pending:
        cat = lead.get("category", "").lower()
        if any(kw in cat or kw in lead.get("issue", "").lower()
               for kw in specialty.split("&") if kw.strip()):
            matched.append(lead)
    return matched or pending[:5]


def accept_lead(lead_id: str, lawyer_id: str) -> tuple[bool, str]:
    leads = _load(LEADS_FILE)
    for lead in leads:
        if lead["id"] == lead_id:
            if lead["status"] != "pending":
                return False, "Lead already assigned."
            lead["status"] = "accepted"
            lead["lawyer_id"] = lawyer_id
            lead["accepted_at"] = datetime.utcnow().isoformat()
            _save(LEADS_FILE, leads)
            return True, "Lead accepted."
    return False, "Lead not found."


def create_booking(user_id: str, data: dict) -> tuple[bool, str, dict | None]:
    lawyer = get_lawyer(data.get("lawyer_id", ""))
    if not lawyer:
        return False, "Lawyer not found.", None
    if not lawyer.get("available"):
        return False, "Lawyer not available.", None

    bookings = _load(BOOKINGS_FILE)
    slot = data.get("datetime", "")
    # Check double booking
    if any(b["lawyer_id"] == lawyer["id"] and b["datetime"] == slot and b["status"] != "cancelled"
           for b in bookings):
        return False, "Time slot already booked.", None

    booking = {
        "id": str(uuid.uuid4())[:8],
        "user_id": user_id,
        "lawyer_id": lawyer["id"],
        "lawyer_name": lawyer["name"],
        "datetime": slot,
        "duration_min": 30,
        "fee": lawyer.get("fee", 2000),
        "payment_status": "pending",
        "status": "confirmed",
        "notes": data.get("notes", ""),
        "rating": None,
        "created_at": datetime.utcnow().isoformat(),
    }
    bookings.append(booking)
    _save(BOOKINGS_FILE, bookings)
    return True, "Booking confirmed!", booking


def get_booking_by_id(booking_id: str) -> dict | None:
    for b in _load(BOOKINGS_FILE):
        if b["id"] == booking_id:
            return b
    return None


def get_bookings_for_user(user_id: str) -> list:
    return [b for b in _load(BOOKINGS_FILE) if b["user_id"] == user_id]


def get_bookings_for_lawyer(lawyer_id: str) -> list:
    return [b for b in _load(BOOKINGS_FILE) if b["lawyer_id"] == lawyer_id]


def get_available_slots(lawyer_id: str, days: int = 7) -> list:
    """Generate available 30-min slots for next N days."""
    booked = {b["datetime"] for b in _load(BOOKINGS_FILE)
              if b["lawyer_id"] == lawyer_id and b["status"] != "cancelled"}
    slots = []
    now = datetime.utcnow()
    for day in range(1, days + 1):
        date = now + timedelta(days=day)
        if date.weekday() >= 6:  # skip weekends
            continue
        for hour in [9, 10, 11, 14, 15, 16, 17]:
            slot_dt = date.replace(hour=hour, minute=0, second=0, microsecond=0)
            slot_str = slot_dt.strftime("%Y-%m-%dT%H:%M")
            if slot_str not in booked:
                slots.append({"datetime": slot_str, "display": slot_dt.strftime("%a %b %d, %I:%M %p")})
    return slots


def rate_booking(booking_id: str, user_id: str, rating: int, review: str = "") -> tuple[bool, str]:
    bookings = _load(BOOKINGS_FILE)
    for b in bookings:
        if b["id"] == booking_id and b["user_id"] == user_id:
            b["rating"] = max(1, min(5, rating))
            b["review"] = review
            _save(BOOKINGS_FILE, bookings)
            # Update lawyer average rating
            lawyer_id = b["lawyer_id"]
            rated = [x["rating"] for x in bookings if x["lawyer_id"] == lawyer_id and x.get("rating")]
            if rated:
                lawyers = _load(LAWYERS_FILE)
                for l in lawyers:
                    if l["id"] == lawyer_id:
                        l["rating"] = round(sum(rated) / len(rated), 1)
                _save(LAWYERS_FILE, lawyers)
            return True, "Rating submitted."
    return False, "Booking not found."


def get_lawyer_by_user(user_id: str) -> dict | None:
    for l in _load(LAWYERS_FILE):
        if l.get("user_id") == user_id:
            return l
    return None


def reject_lead(lead_id: str, lawyer_id: str) -> tuple[bool, str]:
    leads = _load(LEADS_FILE)
    for lead in leads:
        if lead["id"] == lead_id:
            rejected = lead.setdefault("rejected_by", [])
            if lawyer_id not in rejected:
                rejected.append(lawyer_id)
            _save(LEADS_FILE, leads)
            return True, "Lead dismissed."
    return False, "Lead not found."


def get_all_leads_for_lawyer(lawyer_id: str) -> list:
    """All leads visible to lawyer — pending, accepted by them, or dismissed."""
    lawyer = get_lawyer(lawyer_id)
    if not lawyer:
        return []
    specialty = lawyer.get("specialty", "").lower()
    leads = _load(LEADS_FILE)
    result = []
    for lead in leads:
        if lead.get("lawyer_id") == lawyer_id:
            result.append(lead)
        elif lead["status"] == "pending":
            cat = lead.get("category", "").lower()
            issue = lead.get("issue", "").lower()
            if any(kw.strip() in cat or kw.strip() in issue for kw in specialty.replace("&", " ").split()):
                if lawyer_id not in lead.get("rejected_by", []):
                    result.append(lead)
    return result


def update_booking_status(booking_id: str, lawyer_id: str, status: str) -> tuple[bool, str]:
    valid = {"confirmed", "completed", "cancelled", "no_show"}
    if status not in valid:
        return False, "Invalid status."
    bookings = _load(BOOKINGS_FILE)
    for b in bookings:
        if b["id"] == booking_id and b["lawyer_id"] == lawyer_id:
            b["status"] = status
            b["updated_at"] = datetime.utcnow().isoformat()
            _save(BOOKINGS_FILE, bookings)
            return True, f"Booking marked as {status}."
    return False, "Booking not found."


def cancel_booking(booking_id: str, user_id: str) -> tuple[bool, str]:
    bookings = _load(BOOKINGS_FILE)
    for b in bookings:
        if b["id"] == booking_id and b["user_id"] == user_id:
            b["status"] = "cancelled"
            b["updated_at"] = datetime.utcnow().isoformat()
            _save(BOOKINGS_FILE, bookings)
            return True, "Booking cancelled."
    return False, "Booking not found."


def update_lawyer_profile(lawyer_id: str, data: dict) -> tuple[bool, str]:
    lawyers = _load(LAWYERS_FILE)
    for l in lawyers:
        if l["id"] == lawyer_id:
            for key in ("fee", "phone", "email", "available", "specialty", "city"):
                if key in data:
                    l[key] = data[key] if key != "fee" else int(data[key])
            _save(LAWYERS_FILE, lawyers)
            return True, "Profile updated."
    return False, "Lawyer not found."


# Expanded directory — top 10 Indian cities (seed data, not scraped live)
EXPANDED_LAWYERS = [
    # Mumbai
    {"name": "Adv. Priya Sharma", "specialty": "Property & Tenancy", "city": "Mumbai", "experience": 12, "rating": 4.8, "fee": 2500, "phone": "+91-9876543210", "email": "priya.sharma@drlaw.in", "bar_council": "Maharashtra & Goa", "address": "Fort, Mumbai"},
    {"name": "Adv. Sanjay Mehta", "specialty": "Corporate & Tax", "city": "Mumbai", "experience": 18, "rating": 4.9, "fee": 5000, "phone": "+91-9876543215", "email": "sanjay.mehta@drlaw.in", "bar_council": "Maharashtra & Goa", "address": "Nariman Point"},
    {"name": "Adv. Ananya Desai", "specialty": "Family Law", "city": "Mumbai", "experience": 9, "rating": 4.7, "fee": 2200, "phone": "+91-9876500101", "email": "ananya.desai@drlaw.in", "bar_council": "Maharashtra & Goa", "address": "Bandra West"},
    # Delhi
    {"name": "Adv. Rajesh Kumar", "specialty": "Employment & Labour", "city": "Delhi", "experience": 15, "rating": 4.9, "fee": 3000, "phone": "+91-9876543211", "email": "rajesh.kumar@drlaw.in", "bar_council": "Delhi", "address": "Connaught Place"},
    {"name": "Adv. Neha Verma", "specialty": "Criminal & BNSS", "city": "Delhi", "experience": 11, "rating": 4.8, "fee": 4000, "phone": "+91-9876500102", "email": "neha.verma@drlaw.in", "bar_council": "Delhi", "address": "Saket District Courts"},
    {"name": "Adv. Vikram Singh", "specialty": "Consumer Rights", "city": "Delhi", "experience": 8, "rating": 4.6, "fee": 1800, "phone": "+91-9876500103", "email": "vikram.singh@drlaw.in", "bar_council": "Delhi", "address": "Dwarka"},
    # Bangalore
    {"name": "Adv. Arjun Singh", "specialty": "Criminal & BNSS", "city": "Bangalore", "experience": 8, "rating": 4.6, "fee": 3500, "phone": "+91-9876543213", "email": "arjun.singh@drlaw.in", "bar_council": "Karnataka", "address": "City Civil Court"},
    {"name": "Adv. Divya Rao", "specialty": "Corporate & IP", "city": "Bangalore", "experience": 10, "rating": 4.8, "fee": 3200, "phone": "+91-9876500104", "email": "divya.rao@drlaw.in", "bar_council": "Karnataka", "address": "MG Road"},
    # Hyderabad
    {"name": "Adv. Kavitha Reddy", "specialty": "Consumer Rights", "city": "Hyderabad", "experience": 9, "rating": 4.8, "fee": 1800, "phone": "+91-9876543214", "email": "kavitha.reddy@drlaw.in", "bar_council": "Telangana", "address": "Nampally"},
    {"name": "Adv. Ramesh Naidu", "specialty": "Property & Tenancy", "city": "Hyderabad", "experience": 14, "rating": 4.7, "fee": 2400, "phone": "+91-9876500105", "email": "ramesh.naidu@drlaw.in", "bar_council": "Telangana", "address": "Banjara Hills"},
    # Chennai
    {"name": "Adv. Lakshmi Iyer", "specialty": "Family Law", "city": "Chennai", "experience": 13, "rating": 4.8, "fee": 2100, "phone": "+91-9876500106", "email": "lakshmi.iyer@drlaw.in", "bar_council": "Tamil Nadu", "address": "High Court Campus"},
    {"name": "Adv. Karthik Menon", "specialty": "Employment & Labour", "city": "Chennai", "experience": 7, "rating": 4.5, "fee": 1900, "phone": "+91-9876500107", "email": "karthik.menon@drlaw.in", "bar_council": "Tamil Nadu", "address": "T Nagar"},
    # Kolkata
    {"name": "Adv. Sourav Banerjee", "specialty": "Criminal & BNSS", "city": "Kolkata", "experience": 16, "rating": 4.9, "fee": 2800, "phone": "+91-9876500108", "email": "sourav.banerjee@drlaw.in", "bar_council": "West Bengal", "address": "Esplanade"},
    {"name": "Adv. Mitali Das", "specialty": "Property & Tenancy", "city": "Kolkata", "experience": 10, "rating": 4.6, "fee": 2000, "phone": "+91-9876500109", "email": "mitali.das@drlaw.in", "bar_council": "West Bengal", "address": "Salt Lake"},
    # Pune
    {"name": "Adv. Rohit Patil", "specialty": "Corporate & Tax", "city": "Pune", "experience": 12, "rating": 4.7, "fee": 2600, "phone": "+91-9876500110", "email": "rohit.patil@drlaw.in", "bar_council": "Maharashtra & Goa", "address": "Camp"},
    {"name": "Adv. Sneha Kulkarni", "specialty": "Consumer Rights", "city": "Pune", "experience": 6, "rating": 4.5, "fee": 1500, "phone": "+91-9876500111", "email": "sneha.kulkarni@drlaw.in", "bar_council": "Maharashtra & Goa", "address": "Kothrud"},
    # Ahmedabad
    {"name": "Adv. Meera Patel", "specialty": "Family Law", "city": "Ahmedabad", "experience": 10, "rating": 4.7, "fee": 2000, "phone": "+91-9876543212", "email": "meera.patel@drlaw.in", "bar_council": "Gujarat", "address": "Navrangpura"},
    {"name": "Adv. Harsh Shah", "specialty": "Property & Tenancy", "city": "Ahmedabad", "experience": 11, "rating": 4.8, "fee": 2300, "phone": "+91-9876500112", "email": "harsh.shah@drlaw.in", "bar_council": "Gujarat", "address": "SG Highway"},
    # Jaipur
    {"name": "Adv. Pooja Rathore", "specialty": "Family Law", "city": "Jaipur", "experience": 8, "rating": 4.6, "fee": 1700, "phone": "+91-9876500113", "email": "pooja.rathore@drlaw.in", "bar_council": "Rajasthan", "address": "C-Scheme"},
    {"name": "Adv. Ajay Singh", "specialty": "Criminal & BNSS", "city": "Jaipur", "experience": 14, "rating": 4.7, "fee": 2500, "phone": "+91-9876500114", "email": "ajay.singh@drlaw.in", "bar_council": "Rajasthan", "address": "Vidhyadhar Nagar"},
    # Lucknow
    {"name": "Adv. Fatima Khan", "specialty": "Employment & Labour", "city": "Lucknow", "experience": 9, "rating": 4.7, "fee": 1800, "phone": "+91-9876500115", "email": "fatima.khan@drlaw.in", "bar_council": "Uttar Pradesh", "address": "Hazratganj"},
    {"name": "Adv. Amit Tiwari", "specialty": "Consumer Rights", "city": "Lucknow", "experience": 7, "rating": 4.5, "fee": 1600, "phone": "+91-9876500116", "email": "amit.tiwari@drlaw.in", "bar_council": "Uttar Pradesh", "address": "Gomti Nagar"},
]


def merge_expanded_directory():
    """Merge expanded lawyer directory without duplicating by email."""
    _init_seed()
    lawyers = _load(LAWYERS_FILE)
    existing_emails = {l.get("email", "").lower() for l in lawyers}
    added = 0
    for seed in EXPANDED_LAWYERS:
        if seed["email"].lower() in existing_emails:
            continue
        lawyers.append({
            "id": str(uuid.uuid4())[:8],
            "user_id": None,
            "verified": True,
            "available": True,
            **seed,
        })
        existing_emails.add(seed["email"].lower())
        added += 1
    if added:
        _save(LAWYERS_FILE, lawyers)
    return added
