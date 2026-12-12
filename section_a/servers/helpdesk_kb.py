"""helpdesk_kb MCP server (stdio): BM25 search over the help articles in DOCS_DIR.

Hinglish support: a small lexicon maps common Roman-Hindi complaint words onto the English
terms used in most articles (kharab -> damaged, nahi mila -> missing, ...), applied to both
documents and queries, so "pura order nahi mila" finds the missing-items article.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from servers.common import docs_dir

app = MCPServer("helpdesk_kb", instructions="Saathi Mart help-desk articles (English and Hinglish).")

STOP = set("""a an the and or of to in on for is are was were be been it this that with as at by from you your we our
i me my mine he she they them his her their its do does did can could will would should not no but if so than then
there here what which who whom how when where why all any some more most other such only own same too very just
hai hain ho tha thi the ka ki ke ko me mein se par pe bhi to toh kya aap aapka aapki mera meri mere hum ham tum yeh
ye woh wo ek kar karo karna kare kiya hua hui please pls plz hi hello sir madam ji bhai bhaiya""".split())

LEXICON = {
    "kharab": "damaged", "toota": "damaged broken", "tuta": "damaged broken", "tooti": "damaged broken",
    "phata": "damaged torn", "sada": "spoiled rotten", "sadi": "spoiled rotten", "gal": "spoiled rotten",
    "khatta": "sour spoiled", "badboo": "smell spoiled", "leak": "leaking damaged", "rotten": "spoiled damaged",
    "spoiled": "damaged", "broken": "damaged", "crushed": "damaged", "squashed": "damaged", "torn": "damaged",
    "dent": "damaged", "peeling": "damaged",
    "missing": "missing", "gayab": "missing", "mila": "received", "nahi": "not", "aaya": "arrived received",
    "galat": "wrong", "dusra": "wrong different", "instead": "wrong different",
    "late": "late delay", "der": "late delay", "deri": "late delay", "delay": "late", "slot": "slot delivery",
    "paisa": "refund money", "paise": "refund money", "wapas": "refund back", "refund": "refund",
    "status": "status", "kab": "when status", "abhi": "status",
    "doodh": "milk", "dahi": "dahi curd", "sabzi": "vegetables", "ande": "eggs", "anda": "eggs",
    "machli": "fish", "chawal": "rice", "bartan": "kitchenware",
    "coupon": "coupon discount", "discount": "coupon", "fee": "fee delivery", "wallet": "wallet",
    "gold": "gold membership", "membership": "gold membership", "cancel": "cancel", "radd": "cancel",
    "ghante": "hours", "din": "days", "escalate": "escalate senior",
}


def tokenize(text: str) -> list[str]:
    out = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in STOP or len(tok) < 2:
            continue
        out.append(tok)
        if tok in LEXICON:
            out.extend(LEXICON[tok].split())
        elif tok.endswith("s") and tok[:-1] in LEXICON:
            out.extend(LEXICON[tok[:-1]].split())
    return out


class Index:
    def __init__(self, folder: Path):
        self.folder = folder
        self.docs: dict[str, dict] = {}
        for p in sorted(folder.glob("*")):
            if p.suffix.lower() not in (".md", ".txt") or not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            first = next((ln for ln in text.splitlines() if ln.strip()), p.stem)
            title = first.lstrip("#").strip()
            toks = tokenize(title + " " + title + " " + text)   # title counted twice
            self.docs[p.stem] = {"id": p.stem, "title": title, "text": text, "tf": Counter(toks), "len": len(toks)}
        n = max(len(self.docs), 1)
        self.avg = sum(d["len"] for d in self.docs.values()) / n if self.docs else 1.0
        df = Counter(t for d in self.docs.values() for t in d["tf"])
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = list(dict.fromkeys(tokenize(query)))
        if not q:
            return []
        scored = []
        for d in self.docs.values():
            s, hit = 0.0, []
            for t in q:
                f = d["tf"].get(t, 0)
                if not f:
                    continue
                hit.append(t)
                s += self.idf.get(t, 0) * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * d["len"] / self.avg))
            if hit:
                scored.append((s, len(hit) / len(q), d, hit))
        scored.sort(key=lambda x: -x[0])
        top = scored[0][0] if scored else 1.0
        out = []
        for s, cov, d, hit in scored[:k]:
            body = " ".join(ln.strip() for ln in d["text"].splitlines()[1:] if ln.strip())
            rel = "high" if (cov >= 0.45 and s >= 0.6 * top) else "medium" if cov >= 0.25 else "low"
            out.append({"id": d["id"], "title": d["title"], "score": round(s, 3), "query_coverage": round(cov, 2),
                        "relevance": rel, "matched_terms": hit[:12], "snippet": body[:280]})
        return out


_INDEX: Index | None = None


def index() -> Index:
    global _INDEX
    if _INDEX is None or _INDEX.folder != docs_dir():
        _INDEX = Index(docs_dir())
    return _INDEX


@app.tool()
def kb_search(query: str, top_k: int = 3) -> dict:
    """Search help-desk articles (English or Hinglish query). Returns article ids, titles, snippets and a
    relevance label. Low relevance usually means no article answers the question."""
    hits = index().search(query, max(1, min(int(top_k or 3), 8)))
    return {"query": query, "results": hits, "total_articles": len(index().docs)}


@app.tool()
def kb_get_article(article_id: str) -> dict:
    """Get the full text of one help article by id, e.g. KB-007."""
    idx = index()
    key = str(article_id).strip().upper().replace(".MD", "")
    m = re.fullmatch(r"KB-?(\d+)", key)
    if m:
        key = f"KB-{int(m.group(1)):03d}"
    doc = idx.docs.get(key) or idx.docs.get(str(article_id).strip())
    if not doc:
        return {"found": False, "error": f"article {article_id} not found"}
    return {"found": True, "id": doc["id"], "title": doc["title"], "text": doc["text"]}


if __name__ == "__main__":
    app.run()
