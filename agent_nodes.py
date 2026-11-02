"""
agent_nodes.py — Alle 7 Agent-Funktionen (pure Anthropic SDK)
=============================================================
Ersetzt LangGraph-Nodes aus main.py.

Was NICHT verändert wurde (1:1 aus main.py übernommen):
  - Alle Helper-Funktionen (_strip_markdown_fences, _validate_python, etc.)
  - Alle Prompts (CODEGEN_PROMPT, REPAIR_PROMPT_*, STRATEGY_PROMPTS, etc.)
  - ChromaDB-Zugriff (_get_vectorstore)
  - Subprocess/File-I/O-Logik in executor_node

Was sich geändert hat:
  - ChatAnthropic-Chains → _llm_call() mit anthropic.Anthropic()
  - Nodes geben keinen Partial-Dict zurück, sondern mutieren state in-place
  - HumanMessage/SystemMessage → plain dicts {"role": ..., "content": ...}
  - langchain_core.documents.Document bleibt (ChromaDB-Interface unverändert)
"""

import ast
import re
import os
import sys
import json
import glob
import subprocess
from datetime import date
from urllib.parse import urlparse

import anthropic
from dotenv import load_dotenv

# Langfuse ist optional — API-Pfad je nach Version unterschiedlich
try:
    from langfuse import observe, get_client as _lf_get_client
    _LANGFUSE_OK = True

    class _LangfuseContext:
        """Wrapper um get_client().update_current_generation() — ersetzt Langfuse-2.x langfuse_context."""
        def update_current_observation(self, **kwargs):
            try:
                _lf_get_client().update_current_generation(**kwargs)
            except Exception:
                pass

except Exception:
    _LANGFUSE_OK = False

    def observe(*args, **kwargs):
        """No-op Fallback: gibt Funktion unverändert zurück."""
        def decorator(fn):
            return fn
        return decorator(args[0]) if (args and callable(args[0]) and not kwargs) else decorator

    class _LangfuseContext:
        def update_current_observation(self, **kwargs):
            pass

langfuse_context = _LangfuseContext()

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from agent_state import (
    TeamState, MAX_REPAIRS, EXECUTOR_TIMEOUT, MODEL_OPUS, MODEL_SONNET, MODEL_HAIKU,
    FALLBACK_BETA, MODELLE_MIT_FALLBACK,
)

load_dotenv()

# ─── Konfiguration ────────────────────────────────────────────────────────────

CHROMA_PATH      = "./chroma_db"
EMBEDDING_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
# MAX_REPAIRS, MODEL_SONNET, MODEL_HAIKU — aus agent_state importiert

# Einmaliger SDK-Client — ersetzt ChatAnthropic-Instanzen aus main.py
_client = anthropic.Anthropic()

# ─── ChromaDB — unverändert aus main.py ───────────────────────────────────────

_vectorstore = None


def _get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        print("[RAG] Lade ChromaDB + Embedding-Modell (einmalig)...")
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        _vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
        )
        try:
            count = _vectorstore._collection.count()
        except AttributeError:
            count = "?"
        print(f"[RAG] ChromaDB geladen — {count} Dokumente")
    return _vectorstore


# ─── LLM-Helper — ersetzt ChatAnthropic | ChatPromptTemplate | StrOutputParser ──

def _sende(params: dict, stream: bool = False):
    """
    Schickt einen Messages-Request. Für Opus/Sonnet mit server-seitigem Fallback:
    lehnt das Modell ab (stop_reason "refusal"), läuft derselbe Request auf einem
    Fallback-Modell weiter. Das SDK kennt 'fallbacks' noch nicht → extra_body.
    stream=True für große max_tokens (sonst HTTP-Timeout-Gefahr), Ergebnis ist
    in beiden Fällen die fertige Message.
    """
    api = _client.messages
    if params["model"] in MODELLE_MIT_FALLBACK:
        api = _client.beta.messages
        params = {**params, "betas": [FALLBACK_BETA], "extra_body": {"fallbacks": "default"}}
    if stream:
        with api.stream(**params) as s:
            return s.get_final_message()
    return api.create(**params)


@observe(as_type="generation")
def _llm_call(
    system: str,
    user: str,
    model: str = MODEL_SONNET,
    max_tokens: int = 16000,
    effort: str = "medium",
    stream: bool = False,
) -> str:
    """
    Zentraler LLM-Aufruf. Ersetzt jedes:
        chain = ChatPromptTemplate.from_template(PROMPT) | llm | StrOutputParser()
        result = chain.invoke({...})

    Die 5.5-Modelle denken immer (adaptiv) — effort steuert wie viel, und das
    Denken zählt gegen max_tokens. Antwort-Blöcke deshalb nach type lesen.

    Langfuse trackt automatisch: Model, Token-Verbrauch, Input, Output.
    """
    langfuse_context.update_current_observation(
        model=model,
        input=[{"role": "user", "content": user}],
        metadata={"system_preview": system[:300] if system else "", "effort": effort},
    )

    params = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user}],
        "output_config": {"effort": effort},
    }
    if system:
        params["system"] = system
    response = _sende(params, stream=stream)

    if response.stop_reason == "refusal":
        # SDK 0.85 kennt stop_details noch nicht → kommt als dict statt als Objekt
        details = getattr(response, "stop_details", None)
        kategorie = details.get("category") if isinstance(details, dict) else getattr(details, "category", None)
        raise RuntimeError(f"Anfrage von {response.model} abgelehnt (Kategorie: {kategorie})")
    if response.stop_reason == "max_tokens":
        print(f"[LLM] WARN: {model} hat max_tokens={max_tokens} erreicht — Antwort evtl. abgeschnitten")

    text_block = next(
        (block for block in response.content if block.type == "text"),
        None,
    )
    if text_block is None:
        raise RuntimeError(
            f"Kein text-Block in API-Antwort: stop_reason={response.stop_reason}"
        )
    text = text_block.text

    langfuse_context.update_current_observation(
        output=text,
        usage={
            "input": response.usage.input_tokens,
            "output": response.usage.output_tokens,
        },
    )

    return text


# ─── Code-Qualität Hilfsfunktionen — 1:1 aus main.py ─────────────────────────

def _strip_markdown_fences(text: str) -> str:
    """Entfernt ```python ... ``` Fences die LLMs manchmal trotz Anweisung generieren."""
    text = text.strip()
    text = re.sub(r"^```(?:python)?\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    return text.strip()


def _validate_python(code: str, label: str = "") -> bool:
    """Prüft ob Code syntaktisch valides Python ist."""
    try:
        ast.parse(code)
        return True
    except SyntaxError as e:
        print(f"[WARN] SyntaxError in {label}: Zeile {e.lineno} — {e.msg}")
        return False


def _clean_code(code: str, label: str = "") -> str:
    """Strip + Validierung in einem Schritt. Gibt bereinigten Code zurück."""
    if _validate_python(code, label):
        return code
    stripped = _strip_markdown_fences(code)
    if _validate_python(stripped, f"{label} (nach Strip)"):
        print(f"[{label}] Markdown-Fences entfernt ✓")
        return stripped
    lines = stripped.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("import ", "from ", "def ", "class ")):
            trimmed = "\n".join(lines[i:])
            if _validate_python(trimmed, f"{label} (getrimmt)"):
                print(f"[{label}] Präambel ab Zeile {i+1} entfernt ✓")
                return trimmed
    print(f"[WARN] {label}: Code bleibt syntaktisch ungültig")
    return stripped


# ─── Diff-Repair Hilfsfunktionen — 1:1 aus main.py ───────────────────────────

def _extract_failed_test_names(pytest_output: str) -> list[str]:
    """Extrahiert Testnamen aus pytest FAILED/ERROR-Zeilen."""
    failed = []
    output = pytest_output.replace("\r\n", "\n").replace("\r", "\n")
    for line in output.splitlines():
        line = line.strip()
        if line.startswith(("FAILED ", "ERROR ")):
            parts = line.split("::")
            if len(parts) >= 2:
                raw = parts[-1].split("[")[0].split(" - ")[0].strip()
                if raw.startswith("test_"):
                    failed.append(raw)
        elif " FAILED" in line:
            parts = line.split("::")
            if len(parts) >= 2:
                raw = parts[-1].split("[")[0].split(" - ")[0].strip()
                if raw.startswith("test_"):
                    failed.append(raw)
    return list(set(failed))


def _funktions_start(node: ast.FunctionDef) -> int:
    """Erste Zeile der Funktion inkl. Decorators — node.lineno zeigt nur auf die def-Zeile."""
    return min([node.lineno] + [d.lineno for d in node.decorator_list])


def _extract_function_source(script: str, func_name: str) -> str | None:
    """Extrahiert den Quellcode einer einzelnen Funktion per AST — inkl. Decorators."""
    try:
        tree = ast.parse(script)
        lines = script.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return "\n".join(lines[_funktions_start(node) - 1:node.end_lineno])
    except Exception:
        pass
    return None


def _replace_function_in_script(script: str, func_name: str, new_func: str) -> str:
    """
    Ersetzt eine einzelne Funktion im Skript per AST.
    Lässt das LLM die Decorators weg (z.B. @pytest.mark.parametrize), bleiben die originalen erhalten.
    """
    try:
        tree = ast.parse(script)
        lines = script.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                start = _funktions_start(node) - 1
                new_lines = new_func.splitlines()
                if node.decorator_list and not new_func.lstrip().startswith("@"):
                    new_lines = lines[start:node.lineno - 1] + new_lines
                return "\n".join(lines[:start] + new_lines + lines[node.end_lineno:])
    except Exception:
        pass
    return script


def _test_namen(script: str) -> set[str]:
    """Namen aller Testfunktionen im Skript — leer bei Syntaxfehler."""
    try:
        return {n.name for n in ast.walk(ast.parse(script))
                if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}
    except SyntaxError:
        return set()


def _fallback_repair_ok(original: str, repariert: str) -> bool:
    """Komplett-Repair nur übernehmen, wenn er valide ist und keine Testfunktion verliert
    (z.B. weil die LLM-Antwort am Token-Limit abgeschnitten wurde)."""
    if not _validate_python(repariert, "REPAIR-Fallback-gesamt"):
        print("[REPAIR] ✗ Fallback-Skript ungültig — Original bleibt")
        return False
    fehlend = _test_namen(original) - _test_namen(repariert)
    if fehlend:
        print(f"[REPAIR] ✗ Fallback hat {len(fehlend)} Testfunktion(en) verloren "
              f"(z.B. {sorted(fehlend)[:3]}) — Original bleibt")
        return False
    return True


def _build_dom_context(dom_snapshots: list[dict], failed_names: list[str]) -> str:
    """Baut DOM-Kontext nur für relevante fehlgeschlagene Tests auf."""
    if not dom_snapshots:
        return "Keine DOM-Snapshots verfügbar."
    parts = []
    for snap in dom_snapshots:
        test_id = snap.get("test", "")
        if failed_names and not any(name in test_id for name in failed_names):
            continue
        parts.append(
            f"Test: {test_id}\n"
            f"URL: {snap.get('url', '?')}\n"
            f"Titel: {snap.get('title', '?')}\n"
            f"HTML:\n{snap.get('html_excerpt', '')[:1200]}"
        )
    return "\n\n---\n\n".join(parts) if parts else "Keine relevanten Snapshots."


def _relevant_pytest_output(pytest_output: str, func_name: str) -> str:
    """Filtert pytest-Output auf Zeilen die zum Testnamen gehören."""
    lines = pytest_output.replace("\r\n", "\n").splitlines()
    relevant = []
    in_block = False
    for line in lines:
        if func_name in line:
            in_block = True
        if in_block:
            relevant.append(line)
        # "=====" markiert den Beginn der pytest-Zusammenfassung — Block endet hier
        if in_block and line.startswith("====="):
            in_block = False
    return "\n".join(relevant[:60])


# ─── Retrieval Hilfsfunktionen — identisch zu main.py ────────────────────────

def _host(url: str) -> str:
    """Hostname aus voller URL oder nacktem Host ('the-internet.herokuapp.com')."""
    if not url:
        return ""
    if "://" not in url:
        url = "//" + url
    return (urlparse(url).hostname or "").lower()


def _lade_docs(query: str, target_url: str, k: int = 8, k_llm: int = 0) -> list:
    """
    Similarity-Search mit zwei Schutzmechanismen:
    - Nur Docs der Ziel-App (Host-Vergleich). Docs ohne URL-Metadatum (Swagger-Endpoints aus
      Indizes vor dem Indexer-Fix) sind keiner App zuordenbar und werden übersprungen.
    - LLM-generierte Docs (Strategie) auf k_llm begrenzt — sie dürfen die Fakten nicht verdrängen.
    """
    ziel_host = _host(target_url)
    kandidaten = _get_vectorstore().similarity_search(query, k=k * 5)
    passend = [d for d in kandidaten if _host(d.metadata.get("url", "")) == ziel_host]
    ohne_url = sum(1 for d in kandidaten if not d.metadata.get("url"))
    if ohne_url:
        print(f"[RAG] {ohne_url} Docs ohne URL übersprungen — ggf. mit Indexer.py neu indexieren")
    llm_docs = [d for d in passend if d.metadata.get("generated") == "llm"][:k_llm]
    fakten = [d for d in passend if d.metadata.get("generated") != "llm"]
    return fakten[:k - len(llm_docs)] + llm_docs


def _loesche_llm_docs(url: str) -> int:
    """Entfernt LLM-generierte Docs früherer Läufe für diese URL — verhindert Duplikate in ChromaDB."""
    vs = _get_vectorstore()
    ids = vs.get(where={"$and": [{"generated": "llm"}, {"url": url}]})["ids"]
    if ids:
        vs.delete(ids=ids)
    return len(ids)


# ─── Prompts — 1:1 aus main.py ────────────────────────────────────────────────

STRATEGY_PROMPT = """Du bist ein erfahrener Test-Manager (ISTQB).
Analysiere diese App-Dokumentation und erstelle eine kompakte Teststrategie.

Dokumentation:
{context}

Antworte in genau diesen 4 Abschnitten (jeweils max. 5 Stichpunkte):

## Teststrategie
- Risikobasierter Ansatz, Äquivalenzklassen, Grenzwerte, Negativtests

## Testkonzept
- Pro Komponente: Testziel, konkrete Testfälle, relevante Playwright-Selektoren

## Risikoanalyse
- Risikobereiche, typische Fehlermuster, Testlücken

## Akzeptanzkriterien
- Messbare Kriterien pro Hauptfunktion, Definition of Done, Qualitätsschwellen

Sei präzise und applikationsspezifisch. Keine Selbstverständlichkeiten."""

TESTDATA_PROMPT = """Erstelle strukturierte Testdaten als JSON basierend NUR auf diesem Wissen.

App-Kontext (Selektoren, Endpoints, Strategie, Testkonzepte):
{context}

URL: {url}
Datum: {heute}

Ausgabe als JSON:
{
  "meta": {"target": "{url}", "dsgvo_konform": true, "erstellt_am": "{heute}"},
  "valid_user": {"username": "...", "password": "..."},
  "selectors": {
    "username": "page.get_by_label('Username')",
    "password": "page.get_by_label('Password')",
    "submit":   "page.get_by_role('button', name='Login')",
    "flash":    "page.locator('#flash')"
  },
  "invalid_cases": [...],
  "edge_cases": [...],
  "expected_messages": {
    "success": "...",
    "invalid_password": "...",
    "invalid_username": "..."
  },
  "test_strategy_summary": "...",
  "risk_areas": [...]
}

Verwende NUR Informationen aus dem Wissen oben. Nichts erfinden."""

CODEGEN_PROMPT = """Du bist ein Playwright-Experte. Generiere ein vollständiges, lauffähiges pytest-Skript.

Ziel-URL: {url}
Testaufgabe: {task}
Testdaten (JSON): {test_data}

Pflichtregeln:
- pytest + playwright sync API (from playwright.sync_api import Page, expect)
- pytest-playwright Fixture: def test_...(page: Page)
- Selektoren: get_by_role() → get_by_label() → get_by_placeholder() → CSS nur als Fallback
- Bei get_by_role("heading", ...) IMMER exact=True setzen
- KEIN sleep() — immer expect(...).to_be_visible() o.ä.
- Jeder Test unabhängig
- AAA-Pattern mit Kommentaren (# Arrange / # Act / # Assert)
- KEIN try/except in Testfunktionen — Screenshots und DOM-Snapshots werden automatisch
  von conftest.py bei Fehlern gemacht, kein manuelles Error-Handling nötig
- Testfunktionen bleiben dadurch kurz: nur Arrange / Act / Assert, sonst nichts
- Testmethoden-Namen auf Deutsch
- Für "nicht auf geschützter Seite" → expect(page).not_to_have_url(...) statt Heading-Check
- Mindestens: Happy Path, falsches Passwort, Sonderzeichen, nicht existenter User

WICHTIG: Gib NUR reinen Python-Code aus.
Keine Markdown-Codeblöcke, keine ```python Fences, keine Erklärungen."""

REPAIR_PROMPT_FUNC = """Du bist ein Playwright-Experte. Repariere NUR diese eine fehlerhafte Testfunktion.

Relevanter pytest Fehler-Output:
{pytest_output}

DOM-Snapshot der Seite zum Fehlerzeitpunkt:
{dom_context}

Fehlerhafte Funktion:
{failed_function}

Analysiere den DOM-Snapshot um zu verstehen was die Seite tatsächlich zeigt.
Typische Fixes:
- "strict mode violation" → get_by_role(..., exact=True)
- "not to be visible" bei Heading → expect(page).not_to_have_url(...)
- "Locator expected to be visible" → echten Selektor im HTML-Snapshot suchen
- Text-Assertions → tatsächlichen Text im HTML prüfen, to_contain_text() anpassen

WICHTIG: Gib NUR die korrigierte Funktion zurück (inkl. ihrer Decorators wie @pytest.mark.parametrize).
Keine Imports, keine anderen Funktionen, keine Markdown-Fences, keine Erklärungen."""

REPAIR_PROMPT_FULL = """Du bist ein Playwright-Experte. Repariere dieses fehlerhafte pytest-Skript.

pytest Fehler-Output:
{pytest_output}

Aktuelles Skript:
{current_script}

WICHTIG: Gib NUR reinen Python-Code zurück.
Keine Markdown-Fences, keine ```python Fences, keine Erklärungen."""

REPORT_PROMPT = """Erstelle einen strukturierten Testreport.

URL: {url}
Skript: {script_path}
Gesamtstatus: {status}
Reparaturversuche: {repair_attempts}
Repair-Historie: {repair_history}
pytest Output:
{pytest_output}

Format:
# Testreport — {url}
## Zusammenfassung
## Testfälle (Tabelle: Name | Status | Anmerkung)
## Fehlgeschlagene Tests (mit Ursache)
## Reparatur-Historie
## Empfehlungen"""


# ─── App Context Agent — kein LLM ────────────────────────────────────────────

@observe(name="app_context_agent")
def app_context_node(state: TeamState) -> None:
    print("[APP_CONTEXT] Query an ChromaDB (kein LLM)...")

    # Nur Fakten der Ziel-App — keine LLM-Strategien früherer Läufe als Basis für die neue Strategie
    query = f"Selektoren Endpoints Felder Schema Struktur für {state.target_url}"
    docs = _lade_docs(query, state.target_url, k=8, k_llm=0)

    context = "\n\n".join([
        f"[{doc.metadata.get('type','?')}]\n{doc.page_content[:2000]}"
        for doc in docs
    ])

    print(f"[APP_CONTEXT] {len(docs)} Dokumente gefunden:")
    for doc in docs:
        print(f"  → {doc.metadata.get('type','?')}")

    langfuse_context.update_current_observation(
        input=query,
        output=f"{len(docs)} Dokumente geladen",
        metadata={"doc_types": [doc.metadata.get("type", "?") for doc in docs]},
    )

    state.app_context = context
    state.test_results.append({
        "agent": "app_context_agent", "result": context, "doc_count": len(docs),
    })
    state.messages.append({
        "role": "user",
        "content": f"app_context_agent: {len(docs)} App-Docs geladen",
    })
    state.last_agent = "app_context_agent"


# ─── Strategy Agent ───────────────────────────────────────────────────────────

@observe(name="strategy_agent")
def strategy_node(state: TeamState) -> None:
    print("[STRATEGY] Generiere Teststrategie via Haiku (1 Call)...")

    context = state.app_context[:3000]
    if not context:
        ctx_data = next(
            (r for r in reversed(state.test_results) if r["agent"] == "app_context_agent"),
            {"result": ""},
        )
        context = ctx_data["result"][:3000]
    url = state.target_url

    # 1 kombinierter Call statt 4 — spart 3 API-Calls und ~75% Token
    text = _llm_call(
        system="",
        user=STRATEGY_PROMPT.replace("{context}", context),
        model=MODEL_HAIKU,
        max_tokens=8000,  # Platz für Denken + Antwort
        effort="medium",
    )

    # 1 Dokument in ChromaDB (statt 4) — vorher alte Strategie-Docs dieser URL entfernen
    geloescht = _loesche_llm_docs(url)
    if geloescht:
        print(f"[STRATEGY] {geloescht} alte Strategie-Docs für {url} aus ChromaDB entfernt")
    vs = _get_vectorstore()
    vs.add_documents([Document(
        page_content=text,
        metadata={"type": "test_strategy", "url": url, "generated": "llm"},
    )])

    # 1 MD-Datei (statt 4)
    strategy_dir = f"generated_tests/strategy_{state.thread_id}"
    os.makedirs(strategy_dir, exist_ok=True)
    filepath = os.path.join(strategy_dir, "teststrategie.md")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"# Teststrategie\n")
        f.write(f"_Generiert am {date.today().isoformat()} für {url}_\n\n")
        f.write(text)

    print(f"[STRATEGY] ✓ → {filepath}")

    langfuse_context.update_current_observation(
        output=f"Teststrategie generiert ({len(text)} Zeichen)",
        metadata={"strategy_dir": strategy_dir, "filepath": filepath},
    )

    state.test_results.append({
        "agent": "strategy_agent",
        "result": text,
        "doc_types": ["test_strategy"],
        "strategy_dir": strategy_dir,
        "md_files": [filepath],
    })
    state.messages.append({
        "role": "user",
        "content": f"strategy_agent: Teststrategie generiert → {filepath}",
    })
    state.last_agent = "strategy_agent"
    state.strategy_done = True


# ─── Testdata Agent ───────────────────────────────────────────────────────────

@observe(name="testdata_agent")
def testdata_node(state: TeamState) -> None:
    print("[TESTDATA] Generiere Testdaten-JSON aus ChromaDB...")
    heute = date.today().isoformat()

    # Strategie-Doc (max. 1 — Variante B erzeugt nur eins), Rest Fakten
    query = f"Testdaten Selektoren Strategie Testfälle Fehlermeldungen für {state.target_url}"
    docs = _lade_docs(query, state.target_url, k=8, k_llm=1)

    context = "\n\n".join([
        f"[{doc.metadata.get('type','?')}]\n{doc.page_content[:2000]}"
        for doc in docs
    ])

    print(f"[TESTDATA] {len(docs)} Dokumente (inkl. Strategie-Docs):")
    for doc in docs:
        print(f"  → {doc.metadata.get('type','?')}")

    result = _llm_call(
        system="",
        user=(TESTDATA_PROMPT
              .replace("{context}", context)
              .replace("{url}", state.target_url)
              .replace("{heute}", heute)),
        model=MODEL_SONNET,
        max_tokens=16000,
        effort="medium",
    )

    print(f"[TESTDATA] ✓ Testdaten-JSON generiert (Datum: {heute})")

    langfuse_context.update_current_observation(
        metadata={"doc_count": len(docs), "date": heute},
    )

    state.test_data = result
    state.test_results.append({
        "agent": "testdata_agent", "result": result,
    })
    state.messages.append({
        "role": "user",
        "content": "testdata_agent: Testdaten-JSON generiert",
    })
    state.last_agent = "testdata_agent"


# ─── Codegen Agent ────────────────────────────────────────────────────────────

@observe(name="codegen_agent")
def codegen_node(state: TeamState) -> None:
    print("[CODEGEN] Generiere Skript...")

    test_data = state.test_data
    if not test_data:
        td = next(
            (r for r in reversed(state.test_results) if r["agent"] == "testdata_agent"),
            {"result": "keine Testdaten"},
        )
        test_data = td["result"]

    task = state.messages[0]["content"] if state.messages else state.target_url
    raw = _llm_call(
        system="",
        user=(CODEGEN_PROMPT
              .replace("{url}", state.target_url)
              .replace("{task}", task)
              .replace("{test_data}", test_data)),
        model=MODEL_OPUS,
        max_tokens=64000,  # Skript (~6k Tokens) + Denken; nur per Streaming ohne Timeout-Risiko
        effort="high",
        stream=True,
    )

    script = _clean_code(raw, "CODEGEN")

    os.makedirs("generated_tests", exist_ok=True)
    os.makedirs("screenshots", exist_ok=True)
    script_path = f"generated_tests/test_{state.thread_id}.py"
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script)

    print(f"[CODEGEN] → {script_path} ✓")

    langfuse_context.update_current_observation(
        output=f"Skript gespeichert: {script_path}",
        metadata={"script_path": script_path, "script_lines": len(script.splitlines())},
    )

    state.test_results.append({
        "agent": "codegen_agent",
        "result": script,
        "script_path": script_path,
    })
    state.messages.append({
        "role": "user",
        "content": f"codegen_agent: Skript generiert → {script_path}",
    })
    state.last_agent = "codegen_agent"


# ─── Executor Node — kein LLM ────────────────────────────────────────────────

def _collect_dom_snapshots() -> list[dict]:
    snapshots = []
    for json_path in glob.glob("test_snapshots/*.json"):
        try:
            with open(json_path, encoding="utf-8") as f:
                snapshots.append(json.load(f))
        except Exception as e:
            print(f"[EXECUTOR] Snapshot lesen fehlgeschlagen: {json_path}: {e}")
    return snapshots


def _als_text(daten: bytes | str | None) -> str:
    """TimeoutExpired.stdout ist je nach Plattform bytes, str oder None."""
    if daten is None:
        return ""
    if isinstance(daten, bytes):
        return daten.decode("utf-8", errors="replace")
    return daten


def _clear_snapshots() -> None:
    for path in glob.glob("test_snapshots/*"):
        try:
            os.remove(path)
        except Exception:
            pass


@observe(name="executor_agent")
def executor_node(state: TeamState) -> None:
    script_entries = [r for r in state.test_results
                      if r["agent"] in ("codegen_agent", "repair_agent")]
    if not script_entries:
        state.test_results.append({
            "agent": "executor_agent", "result": "kein Skript",
            "passed": False, "returncode": -1,
        })
        state.messages.append({
            "role": "user", "content": "executor_agent: Kein Skript gefunden",
        })
        state.last_agent = "executor_agent"
        return

    script_path = script_entries[-1]["script_path"]
    _clear_snapshots()
    os.makedirs("test_snapshots", exist_ok=True)

    print(f"[EXECUTOR] pytest {script_path}")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", script_path, "-v", "--tb=short", "--no-header"],
            capture_output=True, text=True, timeout=EXECUTOR_TIMEOUT,
            # pytest-Ausgabe einheitlich als UTF-8 — Testnamen/Meldungen mit Sonderzeichen
            encoding="utf-8", errors="replace",
            # ungepuffert, damit beim Timeout die bis dahin geschriebene Ausgabe nicht im Puffer verloren geht
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
        )
        output = proc.stdout + ("\n" + proc.stderr if proc.stderr.strip() else "")
        passed = proc.returncode == 0
        returncode = proc.returncode
    except subprocess.TimeoutExpired as e:
        # Bisherige Ausgabe behalten — die "-v"-Zeilen der bis dahin fehlgeschlagenen Tests braucht
        # der Repair-Agent, sonst bleibt ihm nur die teure Komplett-Reparatur
        output = _als_text(e.stdout) + f"\nTimeout nach {EXECUTOR_TIMEOUT}s — pytest abgebrochen"
        passed, returncode = False, -1
        print(f"[EXECUTOR] ✗ Timeout nach {EXECUTOR_TIMEOUT}s")
    except FileNotFoundError:
        output, passed, returncode = "pytest nicht gefunden", False, -1

    dom_snapshots = _collect_dom_snapshots() if not passed else []
    if dom_snapshots:
        print(f"[EXECUTOR] {len(dom_snapshots)} DOM-Snapshot(s) gesammelt")
    print(f"[EXECUTOR] {'✓ PASSED' if passed else '✗ FAILED'}")

    failed_names = _extract_failed_test_names(output) if not passed else []
    if failed_names:
        print(f"[EXECUTOR] Fehlgeschlagen: {failed_names}")

    langfuse_context.update_current_observation(
        input=script_path,
        output="PASSED" if passed else "FAILED",
        metadata={
            "returncode": returncode,
            "dom_snapshots": len(dom_snapshots),
            "failed_tests": failed_names,
        },
    )

    state.test_results.append({
        "agent": "executor_agent",
        "result": output,
        "passed": passed,
        "returncode": returncode,
        "dom_snapshots": dom_snapshots,
    })
    state.messages.append({
        "role": "user",
        "content": f"executor_agent: {'PASSED' if passed else 'FAILED'}",
    })
    state.last_agent = "executor_agent"


# ─── Repair Agent ─────────────────────────────────────────────────────────────

@observe(name="repair_agent")
def repair_node(state: TeamState) -> None:
    repair_attempts = state.repair_attempts + 1
    print(f"[REPAIR] Versuch {repair_attempts}/{MAX_REPAIRS} — diff-basiert")

    executor_results = [r for r in state.test_results if r["agent"] == "executor_agent"]
    last_executor = executor_results[-1] if executor_results else {}
    pytest_output = last_executor.get("result", "")
    dom_snapshots = last_executor.get("dom_snapshots", [])

    script_entries = [r for r in state.test_results
                      if r["agent"] in ("codegen_agent", "repair_agent")]
    if not script_entries:
        print("[REPAIR] Kein Skript vorhanden — übersprungen")
        state.last_agent = "repair_agent"
        return
    current = script_entries[-1]
    current_script = current["result"]
    script_path = current["script_path"]

    failed_names = _extract_failed_test_names(pytest_output)
    print(f"[REPAIR] Fehlgeschlagen: {failed_names}")

    # ── Fallback: kein Diff möglich ──────────────────────────────────────────
    if not failed_names:
        print("[REPAIR] Keine Testnamen extrahierbar — Fallback auf komplettes Skript")
        # Komplettes Skript senden (früher [:4000] → LLM gab gekürztes Skript zurück, Tests gingen verloren)
        # 64000 Output-Tokens (gestreamt), damit das reparierte Skript samt Denken vollständig zurückkommt
        raw = _llm_call(
            system="",
            user=(REPAIR_PROMPT_FULL
                  .replace("{pytest_output}", pytest_output[:2000])
                  .replace("{current_script}", current_script)),
            model=MODEL_OPUS,
            max_tokens=64000,
            effort="high",
            stream=True,
        )
        fixed_script = _clean_code(raw, "REPAIR-Fallback")
        if not _fallback_repair_ok(current_script, fixed_script):
            fixed_script = current_script
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(fixed_script)

        langfuse_context.update_current_observation(
            metadata={"repair_attempt": repair_attempts, "mode": "fallback"},
        )

        state.test_results.append({
            "agent": "repair_agent", "result": fixed_script,
            "script_path": script_path, "attempt": repair_attempts,
            "repaired_functions": [],
        })
        state.messages.append({
            "role": "user",
            "content": f"repair_agent: Fallback-Repair (Versuch {repair_attempts})",
        })
        state.repair_attempts = repair_attempts
        state.last_agent = "repair_agent"
        return

    # ── Diff-Repair: nur fehlgeschlagene Funktionen einzeln fixen ────────────
    dom_context = _build_dom_context(dom_snapshots, failed_names)
    fixed_script = current_script
    repaired = []
    source_chars_total = 0  # Summe Zeichen der extrahierten Original-Funktionen — für Token-Schätzung

    for func_name in failed_names:
        # Extraktion aus current_script (Original) — Zeilennummern sind stabil.
        # _replace_function_in_script arbeitet auf fixed_script (akkumuliert),
        # was bei nested functions Offsets verschieben kann. Für top-level
        # pytest-Funktionen ist das kein Problem.
        func_source = _extract_function_source(current_script, func_name)
        if not func_source:
            print(f"[REPAIR] {func_name} nicht im AST gefunden — übersprungen")
            continue

        source_chars_total += len(func_source)
        relevant_output = _relevant_pytest_output(pytest_output, func_name)
        raw_func = _llm_call(
            system="",
            user=(REPAIR_PROMPT_FUNC
                  .replace("{pytest_output}", relevant_output[:1000])
                  .replace("{dom_context}", dom_context[:1500])
                  .replace("{failed_function}", func_source)),
            model=MODEL_OPUS,
            effort="high",
        )
        fixed_func = _clean_code(raw_func, f"REPAIR-{func_name}")
        candidate = _replace_function_in_script(fixed_script, func_name, fixed_func)
        if _validate_python(candidate, f"REPAIR-{func_name}-gesamt"):
            fixed_script = candidate
            repaired.append(func_name)
            print(f"[REPAIR] {func_name} ✓")
        else:
            # Nur diese eine Funktion überspringen — vorherige valide Fixes bleiben erhalten
            print(f"[REPAIR] {func_name} ✗ ungültig nach Substitution — übersprungen")

    if not repaired:
        # Versuch trotzdem zählen — sonst pendelt das unveränderte Skript zwischen
        # repair und executor, bis das Iterationslimit greift
        print("[REPAIR] Keine Funktion reparierbar — Skript unverändert, Versuch wird trotzdem gezählt")

    with open(script_path, "w", encoding="utf-8") as f:
        f.write(fixed_script)

    tokens_saved = (len(current_script) - source_chars_total) // 4
    print(f"[REPAIR] {len(repaired)} Funktion(en) repariert — ca. {tokens_saved} Tokens gespart")

    langfuse_context.update_current_observation(
        metadata={
            "repair_attempt": repair_attempts,
            "mode": "diff",
            "repaired_functions": repaired,
            "tokens_saved_approx": tokens_saved,
        },
    )

    state.test_results.append({
        "agent": "repair_agent",
        "result": fixed_script,
        "script_path": script_path,
        "attempt": repair_attempts,
        "repaired_functions": repaired,
    })
    state.messages.append({
        "role": "user",
        "content": f"repair_agent: {len(repaired)} Funktion(en) repariert (Versuch {repair_attempts})",
    })
    state.repair_attempts = repair_attempts
    state.last_agent = "repair_agent"


# ─── Report Agent ─────────────────────────────────────────────────────────────

@observe(name="report_agent")
def report_node(state: TeamState) -> None:
    print("[REPORT] Erstelle Report...")

    executor_results = [r for r in state.test_results if r["agent"] == "executor_agent"]
    last_executor = executor_results[-1] if executor_results else {
        "result": "keine Ergebnisse", "passed": False,
    }
    codegen_data = next(
        (r for r in state.test_results if r["agent"] == "codegen_agent"),
        {"script_path": "?"},
    )
    repair_history = [
        f"Versuch {r['attempt']}: {r.get('repaired_functions', ['Fallback'])}"
        for r in state.test_results if r["agent"] == "repair_agent"
    ]

    report = _llm_call(
        system="",
        user=(REPORT_PROMPT
              .replace("{url}", state.target_url)
              .replace("{script_path}", codegen_data.get("script_path", "?"))
              .replace("{status}", "PASSED ✓" if last_executor.get("passed") else "FAILED ✗")
              .replace("{repair_attempts}", str(state.repair_attempts))
              .replace("{repair_history}", str(repair_history))
              .replace("{pytest_output}", last_executor["result"][:3000])),
        model=MODEL_SONNET,
        effort="medium",
    )

    report_path = f"generated_tests/report_{state.thread_id}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[REPORT] → {report_path} ✓")

    langfuse_context.update_current_observation(
        output=f"Report gespeichert: {report_path}",
        metadata={
            "report_path": report_path,
            "final_status": "PASSED" if last_executor.get("passed") else "FAILED",
            "repair_attempts": state.repair_attempts,
        },
    )

    state.test_results.append({
        "agent": "report_agent", "result": report, "report_path": report_path,
    })
    state.messages.append({
        "role": "user",
        "content": f"report_agent: Report fertig → {report_path}",
    })
    state.last_agent = "report_agent"
