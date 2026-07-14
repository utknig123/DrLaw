"""End-to-end smoke test of the revamped frontend/backend flow."""
import requests, sys, time

BASE = "http://127.0.0.1:10000"
s = requests.Session()
H = {"X-Requested-With": "fetch", "Accept": "application/json"}
EMAIL = f"e2e_{int(time.time())}@test.com"

def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ("  | " + str(extra)[:150] if extra else ""))
    if not cond:
        sys.exit(1)

# 1. Landing page for anonymous visitor
r = s.get(BASE + "/")
check("landing page", r.status_code == 200 and "Your legal questions" in r.text)

# 2. Login/signup pages render
r = s.get(BASE + "/login");  check("login page", r.status_code == 200 and "Sign In" in r.text)
r = s.get(BASE + "/signup"); check("signup page", r.status_code == 200 and "Create Account" in r.text)

# 3. /chat requires auth
r = s.get(BASE + "/chat", allow_redirects=False)
check("chat redirects anon", r.status_code == 302 and "/login" in r.headers.get("Location", ""))

# 4. Signup
r = s.post(BASE + "/signup", data={"username": "E2E Test", "email": EMAIL,
        "password": "secret123", "phone_number": "+91 9999999999"}, headers=H)
check("signup", r.status_code == 200 and r.json().get("status") == "ok", r.text[:100])

# 5. Chat page now loads
r = s.get(BASE + "/chat")
check("chat page", r.status_code == 200 and "New Chat" in r.text)

# 6. Duplicate signup rejected
r2 = requests.post(BASE + "/signup", data={"username": "x", "email": EMAIL, "password": "y"}, headers=H)
check("dup signup rejected", r2.status_code == 409, r2.text[:100])

# 7. Conversations initially empty
r = s.get(BASE + "/conversations")
data = r.json()
check("conversations empty", r.status_code == 200 and data["conversations"] == [] and data["max"] == 10, data)

# 8. Ask a question (new conversation, auto title)
r = s.post(BASE + "/ask", json={"question": "Can my landlord increase my rent without notice?",
        "language": "en", "conversation_history": [], "title": None}, timeout=300)
d = r.json()
check("ask new chat", r.status_code == 200 and d.get("answer") and d.get("title"), str(d)[:200])
title = d["title"]
print("   -> auto title:", repr(title))

# 9. Conversation now listed
r = s.get(BASE + "/conversations")
convs = r.json()["conversations"]
check("conversation listed", any(c["title"] == title for c in convs), convs)

# 10. History returns the Q/A
r = s.get(BASE + "/chat/history", params={"title": title})
hist = r.json()
check("history", r.status_code == 200 and len(hist) == 1 and hist[0]["title"] == title, str(hist)[:120])

# 11. Follow-up message in same conversation
r = s.post(BASE + "/ask", json={"question": "What if I refuse to pay?", "language": "en",
        "conversation_history": [{"role": "user", "content": "Can my landlord increase my rent?"}],
        "title": title}, timeout=300)
check("ask follow-up", r.status_code == 200 and r.json().get("title") == title)
r = s.get(BASE + "/chat/history", params={"title": title})
check("history has 2", len(r.json()) == 2)

# 12. Rename conversation (saved to chats.title)
r = s.post(BASE + "/conversations/rename", json={"old_title": title, "new_title": "My Rent Case"})
check("rename", r.status_code == 200 and r.json().get("title") == "My Rent Case", r.text[:100])
r = s.get(BASE + "/chat/history", params={"title": "My Rent Case"})
check("history under new title", len(r.json()) == 2)

# 13. Rename to duplicate is rejected
s.post(BASE + "/ask", json={"question": "hello there second chat", "language": "en",
        "conversation_history": [], "title": None}, timeout=300)
r = s.post(BASE + "/conversations/rename", json={"old_title": "My Rent Case", "new_title": "hello there second chat"})
check("dup rename rejected", r.status_code == 400, r.text[:100])

# 14. 10-conversation cap
for i in range(3, 11):
    rr = s.post(BASE + "/ask", json={"question": f"filler question number {i}", "language": "en",
            "conversation_history": [], "title": None}, timeout=300)
    if rr.status_code != 200:
        check("filler chats", False, rr.text[:150])
r = s.get(BASE + "/conversations")
check("10 conversations", len(r.json()["conversations"]) == 10, len(r.json()["conversations"]))
r = s.post(BASE + "/ask", json={"question": "one too many", "language": "en",
        "conversation_history": [], "title": None}, timeout=300)
check("11th chat blocked", r.status_code == 400 and "limit" in r.json().get("error", "").lower(), r.text[:120])

# 15. Delete a conversation frees a slot
r = s.post(BASE + "/conversations/delete", json={"title": "My Rent Case"})
check("delete", r.status_code == 200)
r = s.get(BASE + "/conversations")
check("9 conversations left", len(r.json()["conversations"]) == 9)

# 16. Logout then login again
r = s.post(BASE + "/logout")
check("logout", r.status_code == 200)
r = s.post(BASE + "/login", data={"email": EMAIL, "password": "secret123"}, headers=H)
check("login", r.status_code == 200 and r.json().get("status") == "ok", r.text[:100])
r = requests.post(BASE + "/login", data={"email": EMAIL, "password": "wrong"}, headers=H)
check("bad login rejected", r.status_code == 401)

print("\nALL TESTS PASSED")
