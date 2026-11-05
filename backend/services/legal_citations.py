"""Legal act URLs and citation linkification for answer HTML."""
import re

# India Code / official sources (best-effort public URLs)
ACT_URLS = {
    "indian succession act": "https://www.indiacode.nic.in/handle/123456789/1362",
    "succession act": "https://www.indiacode.nic.in/handle/123456789/1362",
    "bharatiya nyaya sanhita": "https://www.indiacode.nic.in/handle/123456789/2576",
    "bns": "https://www.indiacode.nic.in/handle/123456789/2576",
    "bharatiya nagarik suraksha sanhita": "https://www.indiacode.nic.in/handle/123456789/2577",
    "bnss": "https://www.indiacode.nic.in/handle/123456789/2577",
    "bharatiya sakshya adhiniyam": "https://www.indiacode.nic.in/handle/123456789/2578",
    "bsa": "https://www.indiacode.nic.in/handle/123456789/2578",
    "protection of women from domestic violence act": "https://www.indiacode.nic.in/handle/123456789/1366",
    "domestic violence act": "https://www.indiacode.nic.in/handle/123456789/1366",
    "transfer of property act": "https://www.indiacode.nic.in/handle/123456789/1375",
    "constitution of india": "https://www.indiacode.nic.in/handle/123456789/1362",
    "indian penal code": "https://www.indiacode.nic.in/handle/123456789/2263",
    "code of criminal procedure": "https://www.indiacode.nic.in/handle/123456789/1361",
}

ACT_PATTERN = re.compile(
    r"\b((?:Indian )?Succession Act,?\s*1925|"
    r"Bharatiya Nyaya Sanhita|BNS|"
    r"Bharatiya Nagarik Suraksha Sanhita|BNSS|"
    r"Bharatiya Sakshya Adhiniyam|BSA|"
    r"Protection of Women from Domestic Violence Act,?\s*2005|"
    r"Transfer of Property Act,?\s*1882|"
    r"Constitution of India)\b",
    re.I,
)

SECTION_IN_PROSE = re.compile(
    r"\b((?:Section|S\.|s\.)\s*(\d+[A-Za-z]?))\b(?:\s*of\s+)?((?:BNS|BNSS|BSA|IPC|CrPC)[^\.,;]*)?",
    re.I,
)


def _url_for_act(act_name: str) -> str | None:
    key = act_name.lower().strip()
    for k, url in ACT_URLS.items():
        if k in key or key in k:
            return url
    return None


def linkify_acts_in_html(html: str) -> str:
    """Wrap known Act names in clickable links when not already linked."""
    def repl(m):
        act = m.group(0)
        if f'href=' in html[max(0, m.start() - 30):m.end() + 30]:
            return act
        url = _url_for_act(act)
        if url:
            return f'<a href="{url}" class="legal-cite-link" target="_blank" rel="noopener">{act}</a>'
        return act
    return ACT_PATTERN.sub(repl, html)


def linkify_citations(html: str) -> str:
    return linkify_acts_in_html(html)
