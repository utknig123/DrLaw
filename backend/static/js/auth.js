// ====================================
// PAGE LOAD ANIMATIONS
// ====================================

if (typeof gsap !== "undefined") {

    gsap.from(
        ".auth-left",
        {
            x: -100,
            opacity: 0,
            duration: 1.2,
            ease: "power4.out"
        }
    );

    gsap.from(
        ".auth-card",
        {
            x: 100,
            opacity: 0,
            duration: 1.2,
            ease: "power4.out"
        }
    );

}


// ====================================
// INPUT ANIMATIONS
// ====================================

document
.querySelectorAll("input")
.forEach(input => {

    input.addEventListener(
        "focus",
        () => {
            if (typeof gsap !== "undefined")
                gsap.to(input, { scale: 1.03, duration: 0.2 });
        }
    );

    input.addEventListener(
        "blur",
        () => {
            if (typeof gsap !== "undefined")
                gsap.to(input, { scale: 1, duration: 0.2 });
        }
    );

});


// ====================================
// ERROR DISPLAY
// ====================================

const formError = document.getElementById("formError");

function showError(msg) {
    if (!formError) { alert(msg); return; }
    formError.textContent = msg;
    formError.classList.add("show");
}

function clearError() {
    if (formError) {
        formError.textContent = "";
        formError.classList.remove("show");
    }
}

// Show server-side flash message (if page rendered with one)
if (formError && formError.textContent.trim()) {
    formError.classList.add("show");
}

function setBusy(form, busy) {
    const btn = form.querySelector("button[type=submit]");
    if (!btn) return;
    btn.disabled = busy;
    if (busy) {
        btn.dataset.label = btn.textContent;
        btn.textContent = "Please wait…";
    } else if (btn.dataset.label) {
        btn.textContent = btn.dataset.label;
    }
}


// =====================
// SIGNUP
// =====================

const signupForm = document.getElementById("signupForm");

if (signupForm) {

    signupForm.addEventListener("submit", async function (e) {

        e.preventDefault();
        clearError();

        const username = signupForm.querySelector("[name=username]").value.trim();
        const email    = signupForm.querySelector("[name=email]").value.trim();
        const code     = signupForm.querySelector("[name=phone_code]").value;
        const phone    = signupForm.querySelector("[name=phone]").value.trim();
        const password = signupForm.querySelector("[name=password]").value;

        if (password.length < 6) {
            showError("Password must be at least 6 characters.");
            return;
        }

        const body = new FormData();
        body.append("username", username);
        body.append("email", email);
        body.append("password", password);
        body.append("phone_number", phone ? `${code} ${phone}` : "");

        setBusy(signupForm, true);
        try {
            const res = await fetch("/signup", {
                method: "POST",
                body,
                credentials: "include",
                headers: { "X-Requested-With": "fetch", "Accept": "application/json" }
            });
            const data = await res.json().catch(() => ({}));
            if (res.ok) {
                window.location.href = "/chat";
            } else {
                showError(data.error || "Signup failed. Please try again.");
            }
        } catch (err) {
            console.error("Signup error:", err);
            showError("Could not reach the server. Please try again.");
        } finally {
            setBusy(signupForm, false);
        }
    });
}


// =====================
// LOGIN
// =====================

const loginForm = document.getElementById("loginForm");

if (loginForm) {

    loginForm.addEventListener("submit", async function (e) {

        e.preventDefault();
        clearError();

        const email    = loginForm.querySelector("[name=email]").value.trim();
        const password = loginForm.querySelector("[name=password]").value;

        const body = new FormData();
        body.append("email", email);
        body.append("password", password);

        setBusy(loginForm, true);
        try {
            const res = await fetch("/login", {
                method: "POST",
                body,
                credentials: "include",
                headers: { "X-Requested-With": "fetch", "Accept": "application/json" }
            });
            const data = await res.json().catch(() => ({}));
            if (res.ok) {
                window.location.href = "/chat";
            } else {
                showError(data.error || "Invalid email or password.");
            }
        } catch (err) {
            console.error("Login error:", err);
            showError("Could not reach the server. Please try again.");
        } finally {
            setBusy(loginForm, false);
        }
    });
}

// ====================================
// BUTTON HOVER EFFECTS
// ====================================

document
.querySelectorAll("button")
.forEach(button => {

    button.addEventListener(
        "mouseenter",
        () => {
            if (typeof gsap !== "undefined")
                gsap.to(button, { scale: 1.03, duration: 0.2 });
        }
    );

    button.addEventListener(
        "mouseleave",
        () => {
            if (typeof gsap !== "undefined")
                gsap.to(button, { scale: 1, duration: 0.2 });
        }
    );

});


// ====================================
// CARD FLOAT EFFECT
// ====================================

if (document.querySelector(".auth-card") && typeof gsap !== "undefined") {

    document.addEventListener(
        "mousemove",
        (e) => {

            const x =
                (window.innerWidth / 2 - e.clientX) / 80;

            const y =
                (window.innerHeight / 2 - e.clientY) / 80;

            gsap.to(
                ".auth-card",
                { x: -x, y: -y, duration: 1 }
            );

        }
    );

}
