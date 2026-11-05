/* ================================
   DrLaw Chat Page — backend-connected
   ================================
   - Conversations, history and answers come from the Flask API
   - Conversations are identified by their title (chats.title column)
   - Rename (✎) and delete (×) sync to Supabase
   - Max 10 conversations in the sidebar
   - Lawyers Near You: real Mumbai directory with phone + email
*/

// ---------- helpers ----------
const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

function toast(msg) {
    let t = $(".toast");
    if (!t) {
        t = document.createElement("div");
        t.className = "toast";
        document.body.appendChild(t);
    }
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.remove("show"), 2200);
}

function nowTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

async function api(url, options = {}) {
    const res = await fetch(url, {
        credentials: "include",
        headers: { "Content-Type": "application/json", ...(options.headers || {}) },
        ...options
    });
    if (res.status === 401) {
        window.location.href = "/login";
        throw new Error("Not authenticated");
    }
    return res;
}

// ---------- greeting ----------
(function greeting() {
    const g = $("#greeting");
    if (!g) return;
    const h = new Date().getHours();
    g.textContent = h < 12 ? "Good Morning" : h < 17 ? "Good Afternoon" : "Good Evening";
})();

// ---------- entrance animations ----------
if (window.gsap) {
    gsap.from(".sidebar",   { x: -300, opacity: 0, duration: 0.9, ease: "power3.out" });
    gsap.from(".welcome",   { y: 60,   opacity: 0, duration: 1.2, ease: "power4.out" });
    gsap.from(".suggestions button", { y: 30, opacity: 0, stagger: 0.08, duration: 0.7, delay: 0.2 });
    gsap.from(".lawyers-widget",     { y: -30, opacity: 0, duration: 0.8, delay: 0.3 });
}

// ============================================================
// STATE
// ============================================================
const MAX_CONVERSATIONS_FALLBACK = 10;

let conversations = [];            // [{title, updated_at}]
let maxConversations = MAX_CONVERSATIONS_FALLBACK;
let currentTitle = null;           // null = fresh chat, title assigned on first message
let conversationHistory = [];      // [{role, content}] for the current conversation
let sending = false;

const welcome   = $("#welcome");
const stream    = $("#stream");
const composer  = $("#composer");
const promptEl  = $("#prompt");
const sendBtn   = $("#send");
const counter   = $("#counter");
const historyEl = $("#history");
const limitEl   = $("#historyLimit");
const langEl    = $("#language");

// ============================================================
// COMPOSER
// ============================================================
function autoGrow() {
    promptEl.style.height = "auto";
    promptEl.style.height = Math.min(promptEl.scrollHeight, 180) + "px";
    counter.textContent = `${promptEl.value.length} / 2500`;
    sendBtn.disabled = sending || promptEl.value.trim().length === 0;
}
promptEl.addEventListener("input", autoGrow);
autoGrow();

promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        composer.requestSubmit();
    }
});

// ============================================================
// MESSAGES
// ============================================================

// Answers come with light inline styles (white table headers) and stray
// markdown ("### Heading", "**bold**"). Clean both so they read well on
// the dark theme.
function formatAnswerHtml(raw) {
    let s = String(raw);
    s = s.replace(/^##\s+(.+)$/gm, "<h3>$1</h3>");
    s = s.replace(/^#\s+(.+)$/gm, "<h2>$1</h2>");
    s = s.replace(/#{2,6}\s*([^<\n#]+)/g, "<h3>$1</h3>");
    s = s.replace(/\*\*([^*<\n]+)\*\*/g, "<strong>$1</strong>");
    if (!/<table/i.test(s) && !/<p/i.test(s) && !/<h/i.test(s)) {
        s = s.split(/\n\n+/).map(p => p.trim() ? `<p>${p.replace(/\n/g, "<br>")}</p>` : "").join("");
    }
    const tmp = document.createElement("div");
    tmp.innerHTML = s;
    tmp.querySelectorAll("p").forEach(p => {
        const strong = p.querySelector(":scope > strong:only-child");
        if (strong && p.textContent.trim() === strong.textContent.trim()) {
            const h = document.createElement("h3");
            h.className = "answer-section";
            h.textContent = strong.textContent.trim();
            p.replaceWith(h);
        }
    });
    tmp.querySelectorAll("table").forEach(t => t.classList.add("legal-table"));
    tmp.querySelectorAll("[style]").forEach(el => {
        el.style.removeProperty("background");
        el.style.removeProperty("background-color");
        el.style.removeProperty("color");
    });
    tmp.querySelectorAll("[bgcolor]").forEach(el => el.removeAttribute("bgcolor"));
    return tmp.innerHTML;
}

function appendMessage(role, content, { html = false, plain = false } = {}) {
    if (!stream.classList.contains("active")) {
        welcome.classList.add("hidden");
        stream.classList.add("active");
    }

    const wrap = document.createElement("div");
    wrap.className = `msg ${role}${plain ? " plain" : ""}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (html) bubble.innerHTML = formatAnswerHtml(content);
    else bubble.textContent = content;
    wrap.appendChild(bubble);

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.innerHTML = `<span>${nowTime()}</span>`;
    if (role === "ai") {
        const copy = document.createElement("button");
        copy.className = "msg-copy";
        copy.type = "button";
        copy.textContent = "Copy";
        copy.onclick = () => {
            navigator.clipboard.writeText(bubble.innerText).then(() => toast("Copied to clipboard"));
        };
        meta.appendChild(copy);
    }
    wrap.appendChild(meta);

    stream.appendChild(wrap);
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });
    return wrap;
}

function showTyping() {
    const wrap = document.createElement("div");
    wrap.className = "msg ai typing-wrap";
    wrap.innerHTML = `
        <div class="bubble" style="padding:0;">
            <div class="typing"><span></span><span></span><span></span></div>
        </div>`;
    stream.appendChild(wrap);
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });
    return wrap;
}

function clearStream() {
    stream.innerHTML = "";
    stream.classList.remove("active");
    welcome.classList.remove("hidden");
}

// ============================================================
// SIDEBAR — conversations (load / render / switch / rename / delete)
// ============================================================
function renderConversations() {
    historyEl.innerHTML = "";
    if (limitEl) limitEl.textContent = `${conversations.length} / ${maxConversations}`;

    if (!conversations.length) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = "No chats yet — ask your first question.";
        historyEl.appendChild(empty);
        return;
    }

    conversations.forEach((conv) => {
        const item = document.createElement("div");
        item.className = "history-item" + (conv.title === currentTitle ? " active" : "");
        item.dataset.title = conv.title;

        const titleSpan = document.createElement("span");
        titleSpan.className = "hi-title";
        titleSpan.textContent = conv.title;
        titleSpan.title = conv.title;

        const actions = document.createElement("div");
        actions.className = "hi-actions";

        const editBtn = document.createElement("button");
        editBtn.className = "hi-edit";
        editBtn.title = "Rename";
        editBtn.setAttribute("aria-label", "Rename conversation");
        editBtn.textContent = "✎";

        const delBtn = document.createElement("button");
        delBtn.className = "hi-del";
        delBtn.title = "Delete";
        delBtn.setAttribute("aria-label", "Delete conversation");
        delBtn.textContent = "×";

        actions.appendChild(editBtn);
        actions.appendChild(delBtn);
        item.appendChild(titleSpan);
        item.appendChild(actions);
        historyEl.appendChild(item);
    });
}

async function loadConversations() {
    try {
        const res = await api("/conversations");
        const data = await res.json();
        conversations = data.conversations || [];
        maxConversations = data.max || MAX_CONVERSATIONS_FALLBACK;
        renderConversations();
    } catch (err) {
        console.error("Error loading conversations:", err);
    }
}

async function switchConversation(title) {
    currentTitle = title;
    conversationHistory = [];
    renderConversations();
    clearStream();
    $(".welcome p").textContent = "Loading conversation…";

    try {
        const res = await api(`/chat/history?title=${encodeURIComponent(title)}`);
        const history = await res.json();
        if (Array.isArray(history) && history.length) {
            history.forEach((item) => {
                appendMessage("user", item.question);
                appendMessage("ai", item.answer, { html: true });
                conversationHistory.push({ role: "user", content: item.question });
                conversationHistory.push({ role: "assistant", content: item.answer });
            });
        }
        $(".welcome p").textContent = "How can I help today?";
    } catch (err) {
        console.error("Error loading history:", err);
        $(".welcome p").textContent = "How can I help today?";
    }
    promptEl.focus();
}

function startNewChat() {
    if (conversations.length >= maxConversations) {
        toast(`Chat limit reached (${maxConversations}). Delete an old chat first.`);
        return;
    }
    currentTitle = null;
    conversationHistory = [];
    clearStream();
    $(".welcome p").textContent = "How can I help today?";
    renderConversations();
    promptEl.focus();
}

function beginRename(item) {
    const oldTitle = item.dataset.title;
    const titleSpan = item.querySelector(".hi-title");
    const actions = item.querySelector(".hi-actions");
    if (!titleSpan) return;

    const input = document.createElement("input");
    input.className = "hi-rename-input";
    input.type = "text";
    input.maxLength = 100;
    input.value = oldTitle;

    titleSpan.replaceWith(input);
    if (actions) actions.style.display = "none";
    input.focus();
    input.select();

    let done = false;
    const finish = async (commit) => {
        if (done) return;
        done = true;
        const newTitle = input.value.trim();

        if (!commit || !newTitle || newTitle === oldTitle) {
            renderConversations();
            return;
        }
        try {
            const res = await api("/conversations/rename", {
                method: "POST",
                body: JSON.stringify({ old_title: oldTitle, new_title: newTitle })
            });
            const data = await res.json();
            if (res.ok) {
                conversations.forEach((c) => { if (c.title === oldTitle) c.title = data.title; });
                if (currentTitle === oldTitle) currentTitle = data.title;
                toast("Chat renamed");
            } else {
                toast(data.error || "Rename failed");
            }
        } catch (err) {
            console.error("Rename error:", err);
            toast("Rename failed");
        }
        renderConversations();
    };

    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); finish(true); }
        if (e.key === "Escape") finish(false);
    });
    input.addEventListener("blur", () => finish(true));
    input.addEventListener("click", (e) => e.stopPropagation());
}

historyEl.addEventListener("click", async (e) => {
    const edit = e.target.closest(".hi-edit");
    const del  = e.target.closest(".hi-del");
    const item = e.target.closest(".history-item");
    if (!item) return;

    if (edit) {
        e.stopPropagation();
        beginRename(item);
        return;
    }

    if (del) {
        e.stopPropagation();
        const title = item.dataset.title;
        if (!confirm(`Delete "${title}"? This removes its messages permanently.`)) return;
        try {
            const res = await api("/conversations/delete", {
                method: "POST",
                body: JSON.stringify({ title })
            });
            if (res.ok) {
                conversations = conversations.filter((c) => c.title !== title);
                if (currentTitle === title) {
                    currentTitle = null;
                    conversationHistory = [];
                    clearStream();
                }
                renderConversations();
                toast("Chat deleted");
            } else {
                toast("Delete failed");
            }
        } catch (err) {
            console.error("Delete error:", err);
            toast("Delete failed");
        }
        return;
    }

    if (item.dataset.title !== currentTitle) {
        switchConversation(item.dataset.title);
    }
});

$(".new-chat").addEventListener("click", startNewChat);

// ============================================================
// SEND MESSAGE → backend /ask/stream (SSE)
// ============================================================
composer.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = promptEl.value.trim();
    if (!text || sending) return;

    if (currentTitle === null && conversations.length >= maxConversations) {
        toast(`Chat limit reached (${maxConversations}). Delete an old chat first.`);
        return;
    }

    appendMessage("user", text, { plain: text.length < 120 });
    promptEl.value = "";
    autoGrow();

    sending = true;
    sendBtn.disabled = true;

    // Streaming message bubble
    if (!stream.classList.contains("active")) {
        welcome.classList.add("hidden");
        stream.classList.add("active");
    }
    const wrap = document.createElement("div");
    wrap.className = "msg ai streaming-msg";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = '<span class="stream-cursor">▊</span>';
    wrap.appendChild(bubble);
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.innerHTML = `<span>${nowTime()}</span>`;
    wrap.appendChild(meta);
    stream.appendChild(wrap);
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });

    let fullAnswer = "";
    let sourceCount = 0;

    try {
        const res = await fetch("/ask/stream", {
            method: "POST",
            credentials: "include",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                question: text,
                language: langEl ? langEl.value : "en",
                conversation_history: conversationHistory,
                title: currentTitle
            })
        });

        if (res.status === 401) {
            window.location.href = "/login";
            return;
        }

        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            bubble.textContent = errData.error || "Something went wrong. Please try again.";
            wrap.classList.remove("streaming-msg");
            return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";

            for (const line of lines) {
                if (!line.startsWith("data: ")) continue;
                try {
                    const payload = JSON.parse(line.slice(6));
                    if (payload.meta) {
                        sourceCount = payload.meta.sources || 0;
                    }
                    if (payload.token) {
                        fullAnswer += payload.token;
                        bubble.innerHTML = formatAnswerHtml(fullAnswer) + '<span class="stream-cursor">▊</span>';
                        wrap.scrollIntoView({ behavior: "smooth", block: "end" });
                    }
                    if (payload.error) {
                        bubble.textContent = payload.error;
                        wrap.classList.remove("streaming-msg");
                        return;
                    }
                    if (payload.done) {
                        bubble.innerHTML = formatAnswerHtml(fullAnswer);
                        wrap.classList.remove("streaming-msg");
                        if (sourceCount > 0) {
                            const badge = document.createElement("span");
                            badge.className = "source-badge";
                            badge.textContent = `🔍 ${sourceCount} legal sources · hybrid search`;
                            meta.appendChild(badge);
                        }
                        conversationHistory.push({ role: "user", content: text });
                        conversationHistory.push({ role: "assistant", content: fullAnswer });
                        if (payload.title && payload.title !== currentTitle) {
                            currentTitle = payload.title;
                            await loadConversations();
                        }
                    }
                } catch (_) { /* skip malformed SSE lines */ }
            }
        }

        if (fullAnswer && !conversationHistory.some(m => m.content === fullAnswer)) {
            bubble.innerHTML = formatAnswerHtml(fullAnswer);
            wrap.classList.remove("streaming-msg");
            conversationHistory.push({ role: "user", content: text });
            conversationHistory.push({ role: "assistant", content: fullAnswer });
        }
    } catch (err) {
        if (err.message !== "Not authenticated") {
            console.error("Stream error:", err);
            bubble.textContent = "Unable to reach the server. Please try again.";
        }
        wrap.classList.remove("streaming-msg");
    } finally {
        sending = false;
        autoGrow();
        promptEl.focus();
    }
});

// ============================================================
// SUGGESTIONS — click SENDS the message
// ============================================================
$$("#suggestions button").forEach((btn) => {
    btn.addEventListener("click", () => {
        promptEl.value = btn.innerText.trim();
        autoGrow();
        composer.requestSubmit();
    });
});

// ============================================================
// LOGOUT
// ============================================================
const logout = $(".logout");
if (logout) {
    logout.onclick = async () => {
        try {
            await fetch("/logout", { method: "POST", credentials: "include" });
        } catch (_) { /* redirect regardless */ }
        window.location.href = "/";
    };
}

// ============================================================
// INITIAL LOAD — most recent conversation opens automatically
// ============================================================
window.addEventListener("DOMContentLoaded", async () => {
    await loadConversations();
    if (conversations.length) {
        switchConversation(conversations[0].title);
    } else {
        promptEl.focus();
    }
});

// ============================================================
// MOBILE SIDEBAR
// ============================================================
(function mobileNav() {
    const toggle = $("#menuToggle");
    const sidebar = $("#sidebar");
    const overlay = $("#sidebarOverlay");
    if (!toggle || !sidebar) return;
    const open = () => { sidebar.classList.add("open"); overlay?.classList.add("open"); };
    const close = () => { sidebar.classList.remove("open"); overlay?.classList.remove("open"); };
    toggle.addEventListener("click", () => sidebar.classList.contains("open") ? close() : open());
    overlay?.addEventListener("click", close);
})();

// ============================================================
// LAWYERS — loaded from /api/lawyers
// ============================================================
let lawyersData = [];
let activeFilter = "all";
let searchTerm   = "";

const listEl    = $("#lawyerList");
const trigger   = $("#lawyersTrigger");
const panel     = $("#lawyersPanel");
const closeBtn  = $("#lawyersClose");
const searchEl  = $("#lawyerSearch");
const widget    = $("#lawyersWidget");

function lawyerInitial(name) {
    return (name || "A").replace(/^Adv\.\s*/i, "").charAt(0).toUpperCase();
}

function matchFilter(l, filter) {
    if (filter === "all") return true;
    const spec = (l.specialty || "").toLowerCase();
    const map = {
        Property: ["property", "tenancy", "real estate"],
        Employment: ["employment", "labour", "labor"],
        Criminal: ["criminal", "bnss"],
        Family: ["family"],
        Consumer: ["consumer"],
    };
    return (map[filter] || [filter.toLowerCase()]).some(k => spec.includes(k));
}

function renderLawyers() {
    if (!listEl) return;
    const filtered = lawyersData.filter((l) => {
        const okFilter = matchFilter(l, activeFilter);
        const q = searchTerm.toLowerCase();
        const okSearch = !q ||
            (l.name || "").toLowerCase().includes(q) ||
            (l.specialty || "").toLowerCase().includes(q) ||
            (l.city || "").toLowerCase().includes(q);
        return okFilter && okSearch;
    });

    if (!filtered.length) {
        listEl.innerHTML = `<div class="lp-empty">No lawyers match. <a href="/book">Book a consultation →</a></div>`;
        return;
    }

    listEl.innerHTML = filtered.slice(0, 30).map((l) => `
        <div class="lawyer-card">
            <div class="lc-avatar">${escapeHtml(lawyerInitial(l.name))}</div>
            <div class="lc-body">
                <div class="lc-name">${escapeHtml(l.name)}${l.verified ? ' <span style="color:var(--success);font-size:11px">✓</span>' : ""}</div>
                <div class="lc-spec">${escapeHtml(l.specialty)} · ${escapeHtml(l.city || "")}</div>
                <div class="lc-meta">
                    <span>⭐ ${l.rating || "—"} · ₹${l.fee || "—"}/session</span>
                </div>
                <div class="lc-actions">
                    ${l.phone ? `<a class="lc-btn primary" href="tel:${l.phone}">Call</a>` : ""}
                    <a class="lc-btn" href="/book">Book</a>
                    ${l.email ? `<a class="lc-btn" href="mailto:${l.email}">Email</a>` : ""}
                </div>
            </div>
        </div>
    `).join("");
}

async function loadLawyersFromApi() {
    try {
        const res = await fetch("/api/lawyers", { credentials: "include" });
        const data = await res.json();
        lawyersData = data.lawyers || data || [];
        renderLawyers();
    } catch (_) {
        if (listEl) listEl.innerHTML = '<div class="lp-empty">Could not load lawyers.</div>';
    }
}
loadLawyersFromApi();

function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

if (trigger && panel) {
    function setPanel(open) {
        panel.classList.toggle("open", open);
        trigger.setAttribute("aria-expanded", String(open));
        if (open) { searchEl?.focus(); loadLawyersFromApi(); }
    }
    trigger.addEventListener("click", () => setPanel(!panel.classList.contains("open")));
    closeBtn?.addEventListener("click", () => setPanel(false));
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && panel.classList.contains("open")) setPanel(false);
    });
    document.addEventListener("click", (e) => {
        if (panel.classList.contains("open") && widget && !widget.contains(e.target)) setPanel(false);
    });
}

$$("#lpFilters .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        $$("#lpFilters .chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        activeFilter = chip.dataset.filter;
        renderLawyers();
    });
});

searchEl?.addEventListener("input", (e) => {
    searchTerm = e.target.value.trim().toLowerCase();
    renderLawyers();
});
