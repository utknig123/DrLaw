/** Shared lawyer ↔ client chat widget for booking & dashboard pages */
function initLawyerChat(bookingId, containerId) {
    const box = document.getElementById(containerId);
    if (!box || !bookingId) return;

    box.innerHTML = `
        <div class="lc-chat-wrap">
            <div class="lc-messages" id="lcMsgs-${bookingId}"></div>
            <form class="lc-compose" id="lcForm-${bookingId}">
                <input type="text" placeholder="Type a secure message…" maxlength="2000" required />
                <button type="submit" class="primary">Send</button>
            </form>
        </div>`;

    const msgsEl = document.getElementById(`lcMsgs-${bookingId}`);
    const form = document.getElementById(`lcForm-${bookingId}`);

    async function load() {
        try {
            const res = await fetch(`/api/chat/lawyer/${bookingId}`, { credentials: 'include' });
            const data = await res.json();
            if (!res.ok) { msgsEl.innerHTML = `<p class="lc-err">${data.error || 'Cannot load chat'}</p>`; return; }
            msgsEl.innerHTML = (data.messages || []).map(m => `
                <div class="lc-msg lc-${m.sender_role}">
                    <span class="lc-role">${m.sender_role === 'lawyer' ? '⚖ Lawyer' : 'You'}</span>
                    <p>${escapeHtml(m.text)}</p>
                    <time>${new Date(m.timestamp).toLocaleString()}</time>
                </div>`).join('') || '<p class="lc-empty">No messages yet. Start the conversation.</p>';
            msgsEl.scrollTop = msgsEl.scrollHeight;
        } catch (_) { msgsEl.innerHTML = '<p class="lc-err">Failed to load messages.</p>'; }
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const input = form.querySelector('input');
        const text = input.value.trim();
        if (!text) return;
        input.disabled = true;
        try {
            const res = await fetch(`/api/chat/lawyer/${bookingId}`, {
                method: 'POST', credentials: 'include',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text })
            });
            if (res.ok) { input.value = ''; await load(); }
        } finally { input.disabled = false; input.focus(); }
    });

    load();
    return setInterval(load, 8000);
}

function escapeHtml(s) {
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
