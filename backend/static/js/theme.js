/** Theme toggle — persists preference in localStorage */
(function () {
    const STORAGE_KEY = "drlaw-theme";
    const root = document.documentElement;

    function getStoredTheme() {
        return localStorage.getItem(STORAGE_KEY);
    }

    function applyTheme(theme) {
        root.setAttribute("data-theme", theme);
        localStorage.setItem(STORAGE_KEY, theme);
        document.querySelectorAll(".theme-toggle").forEach((btn) => {
            const isDark = theme === "dark";
            btn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
            const icon = btn.querySelector(".theme-icon");
            if (icon) icon.textContent = isDark ? "☀️" : "🌙";
            const label = btn.querySelector(".theme-label");
            if (label) label.textContent = isDark ? "Light" : "Dark";
        });
    }

    // Default: light/beige unless user chose dark
    const stored = getStoredTheme();
    applyTheme(stored || "light");

    document.addEventListener("click", (e) => {
        const btn = e.target.closest(".theme-toggle");
        if (!btn) return;
        const current = root.getAttribute("data-theme") || "light";
        applyTheme(current === "dark" ? "light" : "dark");
    });
})();
