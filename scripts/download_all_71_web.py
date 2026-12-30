"""Download all remaining web/HTML/MD sources from the 71-source catalog into research/papers/web/."""
from pathlib import Path
import re
import ssl
import urllib.request

CATALOG = Path(__file__).resolve().parents[1] / "research" / "papers" / "ALL_71_SOURCES_CATALOG.md"
WEB_DIR = Path(__file__).resolve().parents[1] / "research" / "papers" / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)


def main():
    text = CATALOG.read_text(encoding="utf-8")
    urls = re.findall(r"https?://[^\s\)]+", text)
    # Deduplicate while preserving order, skip already-downloaded arxiv PDFs
    seen = set()
    targets = []
    for u in urls:
        u = u.rstrip(".,;")
        if u in seen or "arxiv.org/pdf/" in u or "arxiv.org/html/" in u or "arxiv.org/abs/" in u or "pure.tue.nl" in u:
            continue
        seen.add(u)
        targets.append(u)

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    ok, fail = 0, 0
    for idx, url in enumerate(targets, 1):
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", url.split("://", 1)[-1])[:70].strip("_")
        ext = ".pdf" if url.lower().endswith(".pdf") else ".html"
        dest = WEB_DIR / f"{idx:02d}_{slug}{ext}"
        if dest.exists() and dest.stat().st_size > 500:
            ok += 1
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=12, context=ctx) as resp:
                data = resp.read()
            dest.write_bytes(data)
            ok += 1
        except Exception:
            fail += 1
    print(f"Web sources: {ok} downloaded/verified, {fail} blocked/failed (of {len(targets)} unique URLs).")


if __name__ == "__main__":
    main()
