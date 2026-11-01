"""
indexer.py — generischer Knowledge Base Indexer
================================================
Kombiniert zwei Quellen:
  SwaggerIndexer   — OpenAPI/Swagger JSON → Felder, Typen, Validierungen, Enums
  PlaywrightCrawler — Live-App crawlen   → Selektoren, Buttons, Headings, Flows

Verwendung:
  python indexer.py                          # Default: the-internet crawlen
  python indexer.py --url https://myapp.com --pages /login /register --reset
  python indexer.py --swagger swagger.json --url https://myapp.com --pages /login

Ergebnis: ./chroma_db/ wird befüllt, main.py greift darauf zu.
"""

import argparse
import json
import shutil
from pathlib import Path

import requests
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from playwright.sync_api import sync_playwright

CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ─── Swagger / OpenAPI Indexer ─────────────────────────────────────────────────

class SwaggerIndexer:
    """Liest eine OpenAPI-Spec (URL oder Dateipfad) und erzeugt LangChain-Dokumente."""

    def __init__(self, spec_source: str):
        if spec_source.startswith("http"):
            resp = requests.get(spec_source, timeout=15)
            resp.raise_for_status()
            self.spec = resp.json()
        else:
            self.spec = json.loads(Path(spec_source).read_text(encoding="utf-8"))
        self.base_url = self._base_url()

    def _base_url(self) -> str:
        servers = self.spec.get("servers", [{}])
        return servers[0].get("url", "").rstrip("/")

    def to_documents(self) -> list[Document]:
        docs = []
        for path, methods in self.spec.get("paths", {}).items():
            for method, op in methods.items():
                if method.lower() in ("get", "post", "put", "patch", "delete"):
                    docs.extend(self._endpoint_docs(path, method.lower(), op))
        return docs

    def _endpoint_docs(self, path: str, method: str, op: dict) -> list[Document]:
        docs = []
        full_path = f"{self.base_url}{path}"

        # Endpoint-Übersicht
        responses = op.get("responses", {})
        response_lines = [
            f"  {code}: {resp.get('description', '?')}"
            for code, resp in responses.items()
        ]
        docs.append(Document(
            page_content=(
                f"Endpoint: {method.upper()} {full_path}\n"
                f"Beschreibung: {op.get('summary', op.get('description', 'keine'))}\n"
                f"Responses:\n" + "\n".join(response_lines)
            ),
            metadata={"type": "endpoint", "method": method, "path": path},
        ))

        # Request-Body Felder
        body = op.get("requestBody", {})
        schema = (
            body.get("content", {})
                .get("application/json", {})
                .get("schema", {})
        )
        # Inline schema oder $ref auflösen (flach, keine Rekursion)
        if "$ref" in schema:
            ref_name = schema["$ref"].split("/")[-1]
            schema = self.spec.get("components", {}).get("schemas", {}).get(ref_name, {})

        props = schema.get("properties", {})
        required = schema.get("required", [])

        if props:
            field_lines = []
            for field, meta in props.items():
                # $ref in Feld-Schema auflösen
                if "$ref" in meta:
                    ref_name = meta["$ref"].split("/")[-1]
                    meta = self.spec.get("components", {}).get("schemas", {}).get(ref_name, meta)

                line = f"  {field}: {meta.get('type', meta.get('$ref', '?'))}"
                if field in required:
                    line += " [PFLICHT]"
                if "enum" in meta:
                    line += f" — erlaubte Werte: {meta['enum']}"
                if "minLength" in meta:
                    line += f" — min {meta['minLength']} Zeichen"
                if "maxLength" in meta:
                    line += f" — max {meta['maxLength']} Zeichen"
                if "minimum" in meta:
                    line += f" — min Wert: {meta['minimum']}"
                if "maximum" in meta:
                    line += f" — max Wert: {meta['maximum']}"
                if "pattern" in meta:
                    line += f" — Pattern: {meta['pattern']}"
                if "example" in meta:
                    line += f" — Beispiel: {meta['example']}"
                field_lines.append(line)

            docs.append(Document(
                page_content=(
                    f"Request-Felder für {method.upper()} {path}:\n"
                    + "\n".join(field_lines)
                ),
                metadata={"type": "fields", "method": method, "path": path},
            ))

        return docs


# ─── Playwright Crawler ────────────────────────────────────────────────────────

class PlaywrightCrawler:
    """Crawlt Live-Seiten mit Playwright und extrahiert Selektoren + UI-Struktur."""

    def __init__(self, base_url: str, pages: list[str] | None = None):
        self.base_url = base_url.rstrip("/")
        self.pages = pages or ["/"]

    def to_documents(self) -> list[Document]:
        docs = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            for path in self.pages:
                print(f"  Crawle: {self.base_url}{path}")
                page_docs = self._crawl_page(page, path)
                docs.extend(page_docs)
                print(f"    → {len(page_docs)} Dokumente")
            browser.close()
        return docs

    def _crawl_page(self, page, path: str) -> list[Document]:
        url = f"{self.base_url}{path}"
        docs = []

        try:
            page.goto(url, wait_until="networkidle", timeout=15000)
        except Exception as e:
            print(f"    [WARN] {url} nicht erreichbar: {e}")
            return []

        # ── Inputs + Selektoren ──────────────────────────────────────────────
        inputs = page.evaluate("""() => {
            const results = [];
            document.querySelectorAll('input, select, textarea').forEach(el => {
                const label = el.id
                    ? document.querySelector('label[for="' + el.id + '"]')
                    : el.closest('label');
                const ariaLabel = el.getAttribute('aria-label');
                results.push({
                    tag:         el.tagName.toLowerCase(),
                    type:        el.type || null,
                    id:          el.id || null,
                    name:        el.name || null,
                    placeholder: el.placeholder || null,
                    label:       label ? label.innerText.trim() : ariaLabel || null,
                    required:    el.required,
                    options:     el.tagName === 'SELECT'
                                   ? Array.from(el.options).map(o => o.text.trim())
                                   : null,
                });
            });
            return results;
        }""")

        if inputs:
            input_lines = []
            for inp in inputs:
                if inp["label"]:
                    selector = f"page.get_by_label('{inp['label']}')"
                elif inp["placeholder"]:
                    selector = f"page.get_by_placeholder('{inp['placeholder']}')"
                elif inp["id"]:
                    selector = f"page.locator('#{inp['id']}')"
                elif inp["name"]:
                    selector = f"page.locator('[name=\"{inp['name']}\"]')"
                else:
                    selector = "unbekannt"

                line = f"  {inp['label'] or inp['id'] or inp['name'] or '?'}: {selector}"
                if inp["required"]:
                    line += " [PFLICHT]"
                if inp["type"]:
                    line += f" (type={inp['type']})"
                if inp["options"]:
                    line += f" — Optionen: {inp['options'][:10]}"  # max 10 Optionen
                input_lines.append(line)

            docs.append(Document(
                page_content=(
                    f"Playwright-Selektoren auf {url}:\n"
                    + "\n".join(input_lines)
                ),
                metadata={"type": "selectors", "url": url, "path": path},
            ))

        # ── Buttons ──────────────────────────────────────────────────────────
        buttons = page.evaluate("""() => {
            return Array.from(document.querySelectorAll(
                'button, input[type="submit"], input[type="button"], [role="button"]'
            )).map(b => ({
                text: (b.innerText || b.value || b.getAttribute('aria-label') || '').trim(),
                type: b.type || null,
            })).filter(b => b.text);
        }""")

        if buttons:
            btn_lines = [
                f"  page.get_by_role('button', name='{b['text']}')"
                for b in buttons
            ]
            docs.append(Document(
                page_content=f"Buttons auf {url}:\n" + "\n".join(btn_lines),
                metadata={"type": "buttons", "url": url, "path": path},
            ))

        # ── Headings ─────────────────────────────────────────────────────────
        headings = page.evaluate("""() => {
            return Array.from(document.querySelectorAll('h1, h2, h3, h4'))
                        .map(h => ({ level: h.tagName.toLowerCase(), text: h.innerText.trim() }))
                        .filter(h => h.text);
        }""")

        if headings:
            h_lines = [
                f"  {h['level']}: '{h['text']}' → "
                f"page.get_by_role('heading', name='{h['text']}', exact=True)"
                for h in headings
            ]
            docs.append(Document(
                page_content=f"Headings auf {url}:\n" + "\n".join(h_lines),
                metadata={"type": "headings", "url": url, "path": path},
            ))

        # ── Flash-/Status-Meldungen (falls vorhanden) ─────────────────────────
        flash_elements = page.evaluate("""() => {
            const selectors = ['#flash', '.flash', '.alert', '.notification',
                               '[role="alert"]', '.error', '.success', '.message'];
            const results = [];
            for (const sel of selectors) {
                document.querySelectorAll(sel).forEach(el => {
                    const text = el.innerText.trim();
                    if (text) results.push({ selector: sel, text });
                });
            }
            return results;
        }""")

        if flash_elements:
            flash_lines = [
                f"  '{f['text']}' → page.locator('{f['selector']}')"
                for f in flash_elements
            ]
            docs.append(Document(
                page_content=f"Flash-/Status-Meldungen auf {url}:\n" + "\n".join(flash_lines),
                metadata={"type": "flash_messages", "url": url, "path": path},
            ))

        # ── Links (Navigation) ────────────────────────────────────────────────
        links = page.evaluate("""() => {
            return Array.from(document.querySelectorAll('a[href]'))
                        .map(a => ({ text: a.innerText.trim(), href: a.href }))
                        .filter(a => a.text && !a.href.startsWith('javascript'));
        }""")

        if links:
            link_lines = [
                f"  '{l['text']}' ({l['href']}) → page.get_by_role('link', name='{l['text']}')"
                for l in links[:20]  # max 20 Links
            ]
            docs.append(Document(
                page_content=f"Links/Navigation auf {url}:\n" + "\n".join(link_lines),
                metadata={"type": "navigation", "url": url, "path": path},
            ))

        return docs


# ─── Build-Funktion ───────────────────────────────────────────────────────────

def build_index(
    chroma_path: str = CHROMA_PATH,
    swagger_source: str | None = None,
    base_url: str | None = None,
    pages: list[str] | None = None,
    reset: bool = False,
) -> int:
    """
    Indexiert Swagger + Crawler-Ergebnisse in ChromaDB.
    Gibt Anzahl indexierter Dokumente zurück.
    """
    if reset and Path(chroma_path).exists():
        shutil.rmtree(chroma_path)
        print(f"Alter Index gelöscht: {chroma_path}")

    docs: list[Document] = []

    if swagger_source:
        print(f"\nSwagger indexieren: {swagger_source}")
        try:
            swagger_docs = SwaggerIndexer(swagger_source).to_documents()
            # URL-Metadatum ergänzen — main.py / agent_nodes.py filtern Retrieval nach Host der Ziel-App
            app_url = base_url or (swagger_source if swagger_source.startswith("http") else None)
            if app_url:
                for doc in swagger_docs:
                    doc.metadata.setdefault("url", app_url)
            docs.extend(swagger_docs)
            print(f"  ✓ {len(swagger_docs)} Dokumente aus Swagger")
        except Exception as e:
            print(f"  ✗ Swagger-Fehler: {e}")

    if base_url:
        print(f"\nPlaywright crawlen: {base_url}")
        try:
            crawler_docs = PlaywrightCrawler(base_url, pages or ["/"]).to_documents()
            docs.extend(crawler_docs)
            print(f"  ✓ {len(crawler_docs)} Dokumente gecrawlt")
        except Exception as e:
            print(f"  ✗ Crawler-Fehler: {e}")

    if not docs:
        print("\nKeine Dokumente — nichts zu indexieren.")
        return 0

    print(f"\nEmbedding-Modell laden: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print(f"Indexiere {len(docs)} Dokumente → {chroma_path}")
    Chroma.from_documents(docs, embeddings, persist_directory=chroma_path)

    print(f"\n✓ Index fertig: {len(docs)} Dokumente in {chroma_path}")

    # Smoke-Test
    vs = Chroma(persist_directory=chroma_path, embedding_function=embeddings)
    results = vs.similarity_search("Login Selektoren Felder", k=3)
    print("\nSmoke-Test (Top 3 für 'Login Selektoren Felder'):")
    for r in results:
        meta = r.metadata
        print(f"  [{meta.get('type')}/{meta.get('path', meta.get('url', '?'))}] "
              f"{r.page_content[:80]}...")

    return len(docs)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChromaDB Knowledge Base aufbauen")
    parser.add_argument("--swagger",  help="Swagger-Spec URL oder Dateipfad (optional)")
    parser.add_argument("--url",      help="App-Basis-URL zum Crawlen (optional)")
    parser.add_argument("--pages",    nargs="+", default=["/login"],
                        help="Pfade zum Crawlen, z.B. /login /register (default: /login)")
    parser.add_argument("--chroma",   default=CHROMA_PATH, help="ChromaDB-Pfad")
    parser.add_argument("--reset",    action="store_true", help="Alten Index löschen")
    args = parser.parse_args()

    # Default: the-internet.herokuapp.com
    target_url = args.url or "https://the-internet.herokuapp.com"
    target_pages = args.pages

    print("=" * 55)
    print("indexer.py — Knowledge Base aufbauen")
    print("=" * 55)
    print(f"URL:     {target_url}")
    print(f"Pages:   {target_pages}")
    print(f"Swagger: {args.swagger or '—'}")
    print(f"Chroma:  {args.chroma}")
    print(f"Reset:   {args.reset}")
    print()

    count = build_index(
        chroma_path=args.chroma,
        swagger_source=args.swagger,
        base_url=target_url,
        pages=target_pages,
        reset=args.reset,
    )
    print(f"\nFertig — {count} Dokumente indexiert.")