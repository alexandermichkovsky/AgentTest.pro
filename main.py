"""
Testing-Agent Phase 4 — Codegen + Executor + Diff-Repair
=========================================================
Token-Optimierung: repair_agent schickt nur fehlgeschlagene Funktionen.
Robustheit: Markdown-Fences werden nach jedem LLM-Aufruf gestrippt,
            Syntax-Validierung vor jedem Schreiben auf Disk.

Architektur:
  app_context_agent → rohe App-Docs aus ChromaDB holen  (kein LLM)
  strategy_agent    → Teststrategie, Testkonzepte, Risiken, Akzeptanzkriterien (Haiku, 1×)
  testdata_agent    → Testdaten-JSON aus ChromaDB + App-Kontext generieren (Sonnet)
  codegen_agent     → Playwright pytest-Skript generieren  (Opus, 1×)
  executor_node  → Skript ausführen via subprocess      (kein LLM!)
  repair_agent   → nur fehlgeschlagene Funktionen fixen (Opus, max 3×)
  report_agent   → stdout/stderr → strukturierter Report
"""

import ast
import re
import os
import sys
import json
import glob
import subprocess
from datetime import date
from typing import TypedDict, Annotated, Literal
from urllib.parse import urlparse
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel

load_dotenv()

# Ausgabe auf UTF-8 — sonst UnicodeEncodeError bei ✓/✗/→, wenn stdout unter Windows
# in Datei oder Pipe umgeleitet wird (dann gilt die ANSI-Codepage cp1252)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ─── ChromaDB ─────────────────────────────────────────────────────────────────

CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_vectorstore = None  # lazy init — wird beim ersten rag_node Aufruf geladen

def _get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        print("[RAG] Lade ChromaDB + Embedding-Modell (einmalig)...")
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        _vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
        )
        count = _vectorstore._collection.count()
        print(f"[RAG] ChromaDB geladen — {count} Dokumente")
    return _vectorstore

# ─── Konfiguration ────────────────────────────────────────────────────────────

MEMBERS = ["app_context_agent", "strategy_agent", "testdata_agent", "codegen_agent", "executor_agent", "repair_agent", "report_agent"]
MAX_REPAIRS = 3
MAX_ITERATIONS = 16  # Supervisor-Limit — danach wird nur noch der Report erzwungen
# pytest-Timeout in Sekunden. 120 s war zu knapp: eine grüne Suite mit 36 Tests braucht schon
# ~75 s, und jede fehlschlagende Playwright-Aktion wartet bis zu 30 s
EXECUTOR_TIMEOUT = 600

MODEL_OPUS = "claude-opus-5-5"      # Codegen + Repair
MODEL_SONNET = "claude-sonnet-5-5"  # Supervisor, Testdaten, Report
MODEL_HAIKU = "claude-haiku-5-5"    # Strategie

# Server-seitiger Fallback bei Ablehnung (stop_reason "refusal") — nur Opus/Sonnet,
# Haiku 5.5 hat keinen Fallback. Das SDK kennt 'fallbacks' noch nicht → extra_body.
_FALLBACK = {
    "betas": ["server-side-fallback-2026-07-01"],
    "model_kwargs": {"extra_body": {"fallbacks": "default"}},
}

# Die 5.5-Modelle denken immer (adaptiv) — effort steuert wie viel, Denken zählt gegen max_tokens
llm = ChatAnthropic(model=MODEL_SONNET, max_tokens=16000, effort="medium", **_FALLBACK)  # Testdaten + Report
llm_supervisor = ChatAnthropic(model=MODEL_SONNET, max_tokens=4096, effort="low", **_FALLBACK)  # Routing ist einfach
# Codegen + Repair: Skript (~6k Tokens) + Denken → 64000, nur per Streaming ohne Timeout-Risiko
llm_codegen = ChatAnthropic(model=MODEL_OPUS, max_tokens=64000, effort="high", streaming=True, **_FALLBACK)
llm_haiku = ChatAnthropic(model=MODEL_HAIKU, max_tokens=8000, effort="medium")  # Strategy: günstig

# ─── State ────────────────────────────────────────────────────────────────────

class TeamState(TypedDict):
    messages: Annotated[list, add_messages]
    next: str
    test_results: list
    iterations: int
    repair_attempts: int
    target_url: str
    thread_id: str
    last_agent: str          # letzter ausgeführter Agent — zuverlässiger als test_results[-1]
    strategy_done: bool      # True sobald strategy_agent einmal gelaufen ist
    app_context: str         # rohe App-Docs aus ChromaDB — für strategy_agent
    test_data: str           # generiertes Testdaten-JSON — für codegen_agent

# ─── Code-Qualität Hilfsfunktionen ────────────────────────────────────────────

def _strip_markdown_fences(text: str) -> str:
    """Entfernt ```python ... ``` Fences die LLMs manchmal trotz Anweisung generieren."""
    text = text.strip()
    # Fence am Anfang: ```python oder ```
    text = re.sub(r"^```(?:python)?\s*\n", "", text)
    # Fence am Ende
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
    # Erster Versuch: direkt validieren
    if _validate_python(code, label):
        return code
    # Zweiter Versuch: Markdown-Fences entfernen
    stripped = _strip_markdown_fences(code)
    if _validate_python(stripped, f"{label} (nach Strip)"):
        print(f"[{label}] Markdown-Fences entfernt ✓")
        return stripped
    # Dritter Versuch: Zeilen vor erstem 'import' oder 'from' abschneiden
    lines = stripped.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("import ", "from ", "def ", "class ", "#")):
            trimmed = "\n".join(lines[i:])
            if _validate_python(trimmed, f"{label} (getrimmt)"):
                print(f"[{label}] Präambel ab Zeile {i+1} entfernt ✓")
                return trimmed
    # Fallback: zurückgeben wie es ist, Fehler wird später sichtbar
    print(f"[WARN] {label}: Code bleibt syntaktisch ungültig")
    return stripped

# ─── Diff-Repair Hilfsfunktionen ──────────────────────────────────────────────

def _extract_failed_test_names(pytest_output: str) -> list[str]:
    """Extrahiert Testnamen aus pytest FAILED/ERROR-Zeilen — robust gegen Windows-Zeilenenden."""
    failed = []
    # Normalisiere Zeilenenden
    output = pytest_output.replace("\r\n", "\n").replace("\r", "\n")
    for line in output.splitlines():
        line = line.strip()
        # Format 1: "FAILED path::test_name[param] - ..."
        # Format 2: "ERROR path::test_name"
        if line.startswith(("FAILED ", "ERROR ")):
            parts = line.split("::")
            if len(parts) >= 2:
                # Letztes Segment: test_name[param] oder test_name - message
                raw = parts[-1].split("[")[0].split(" - ")[0].strip()
                if raw.startswith("test_"):
                    failed.append(raw)
        # Format 3: "  FAILED test_name" (in der Zusammenfassung)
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
    Ersetzt eine einzelne Funktion im Skript per AST — Rest bleibt unverändert.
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
        if in_block and line.startswith("_____"):
            in_block = False
    return "\n".join(relevant[:60])

# ─── Retrieval Hilfsfunktionen ────────────────────────────────────────────────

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

# ─── Routing-Regeln ───────────────────────────────────────────────────────────

def _erzwungene_route(last_agent: str, limit_erreicht: bool, report_fertig: bool) -> str | None:
    """Harte Routing-Regeln, die vor jeder LLM-Entscheidung greifen. None = LLM entscheidet."""
    if last_agent == "report_agent":
        return "FINISH"
    if limit_erreicht:
        return "FINISH" if report_fertig else "report_agent"
    if last_agent == "repair_agent":
        return "executor_agent"
    return None


def _korrigiere_route(next_agent: str, repair_attempts: int, report_fertig: bool) -> str:
    """Korrigiert LLM-Entscheidungen, die Code-Invarianten verletzen."""
    if next_agent == "repair_agent" and repair_attempts >= MAX_REPAIRS:
        return "report_agent"
    if next_agent == "FINISH" and not report_fertig:
        return "report_agent"
    return next_agent

# ─── Supervisor ───────────────────────────────────────────────────────────────

class RouteDecision(BaseModel):
    next: Literal["app_context_agent", "strategy_agent", "testdata_agent", "codegen_agent", "executor_agent", "repair_agent", "report_agent", "FINISH"]
    reasoning: str

# json_schema = Structured Output (output_config.format). Die Default-Methode erzwingt einen
# Tool-Aufruf (tool_choice) — das lehnen die 5.5-Modelle mit 400 ab.
supervisor_llm = llm_supervisor.with_structured_output(RouteDecision, method="json_schema")

SUPERVISOR_PROMPT = """Du bist ein erfahrener Test-Manager.
Dein Ziel: eine Web-Applikation vollständig und zuverlässig testen.

Dir stehen folgende Agents zur Verfügung:
- app_context_agent — holt rohe App-Docs aus ChromaDB (Selektoren, Endpoints, Schema) — kein LLM
- strategy_agent    — liest App-Kontext und generiert Teststrategie, Testkonzepte, Risikoanalyse
                      und Akzeptanzkriterien in ChromaDB. Sinnvoll: einmalig wenn strategy_done=False.
- testdata_agent    — generiert strukturiertes Testdaten-JSON aus ChromaDB inkl. Strategie-Docs
- codegen_agent     — generiert ein ausführbares Playwright pytest-Skript aus den Testdaten
- executor_agent    — führt das Skript aus und liefert Pass/Fail + Fehlermeldungen
- repair_agent      — analysiert Fehler und repariert das Skript (max {max_repairs}x sinnvoll)
- report_agent      — erstellt einen strukturierten Abschlussbericht

Aktueller Stand:
- Ziel-URL: {url}
- Letzter Agent: {last_agent}
- Executor-Status: {executor_status}
- Repair-Versuche: {repair_attempts} / {max_repairs}
- Teststrategie bereits generiert: {strategy_done}

Empfohlener erster Lauf: app_context → strategy → testdata → codegen → executor → ...
Entscheide welcher Agent als nächstes den größten Fortschritt bringt.
Nach {max_repairs} Repair-Versuchen ohne Erfolg ist ein Report sinnvoller als weiteres Reparieren.
FINISH nur wenn der Report erstellt wurde."""


def supervisor_node(state: TeamState) -> dict:
    iterations = state.get("iterations", 0)
    repair_attempts = state.get("repair_attempts", 0)
    last_agent = state.get("last_agent", "keiner")
    report_fertig = any(r["agent"] == "report_agent" for r in state.get("test_results", []))

    # ── Guardrails: Iterationslimit, repair → executor, nach Report FINISH ───
    # LLMs rationalisieren hier zuverlässig falsch — Code-Invariante schlägt Prompt
    erzwungen = _erzwungene_route(last_agent, iterations >= MAX_ITERATIONS, report_fertig)
    if erzwungen:
        print(f"[SUPERVISOR] iter={iterations} → {erzwungen} (Guardrail)")
        return {"next": erzwungen, "iterations": iterations + 1}

    # ── Alle anderen Übergänge: LLM entscheidet ───────────────────────────
    executor_results = [r for r in state.get("test_results", []) if r["agent"] == "executor_agent"]
    executor_status = (
        "PASSED" if executor_results[-1].get("passed") else "FAILED"
    ) if executor_results else "noch nicht gelaufen"

    messages = [
        SystemMessage(content=SUPERVISOR_PROMPT.format(
            url=state.get("target_url", "unknown"),
            last_agent=last_agent,
            executor_status=executor_status,
            repair_attempts=repair_attempts,
            max_repairs=MAX_REPAIRS,
            strategy_done=state.get("strategy_done", False),
        )),
        *state["messages"],
    ]
    decision = supervisor_llm.invoke(messages)
    next_agent = _korrigiere_route(decision.next, repair_attempts, report_fertig)
    print(f"[SUPERVISOR] iter={iterations} repair={repair_attempts} last={last_agent} → {decision.next}: {decision.reasoning[:70]}")
    if next_agent != decision.next:
        print(f"[SUPERVISOR] Guardrail: {decision.next} → {next_agent}")
    return {"next": next_agent, "iterations": iterations + 1}

# ─── App Context Agent — kein LLM ────────────────────────────────────────────

def app_context_node(state: TeamState) -> dict:
    print("[APP_CONTEXT] Query an ChromaDB (kein LLM)...")

    # Nur Fakten der Ziel-App — keine LLM-Strategien früherer Läufe als Basis für die neue Strategie
    query = f"Selektoren Endpoints Felder Schema Struktur für {state['target_url']}"
    docs = _lade_docs(query, state["target_url"], k=8, k_llm=0)

    context = "\n\n".join([
        f"[{doc.metadata.get('type','?')}]\n{doc.page_content}"
        for doc in docs
    ])

    print(f"[APP_CONTEXT] {len(docs)} Dokumente gefunden:")
    for doc in docs:
        print(f"  → {doc.metadata.get('type','?')}")

    return {
        "messages": [HumanMessage(content=f"app_context_agent: {len(docs)} App-Docs geladen")],
        "test_results": state.get("test_results", []) + [{
            "agent": "app_context_agent", "result": context, "doc_count": len(docs),
        }],
        "app_context": context,
        "last_agent": "app_context_agent",
    }


# ─── Testdata Agent ───────────────────────────────────────────────────────────

TESTDATA_PROMPT = """Erstelle strukturierte Testdaten als JSON basierend NUR auf diesem Wissen.

App-Kontext (Selektoren, Endpoints, Strategie, Testkonzepte):
{context}

URL: {url}
Datum: {heute}

Ausgabe als JSON:
{{
  "meta": {{"target": "{url}", "dsgvo_konform": true, "erstellt_am": "{heute}"}},
  "valid_user": {{"username": "...", "password": "..."}},
  "selectors": {{
    "username": "page.get_by_label('Username')",
    "password": "page.get_by_label('Password')",
    "submit":   "page.get_by_role('button', name='Login')",
    "flash":    "page.locator('#flash')"
  }},
  "invalid_cases": [...],
  "edge_cases": [...],
  "expected_messages": {{
    "success": "...",
    "invalid_password": "...",
    "invalid_username": "..."
  }},
  "test_strategy_summary": "...",
  "risk_areas": [...]
}}

Verwende NUR Informationen aus dem Wissen oben. Nichts erfinden."""


def testdata_node(state: TeamState) -> dict:
    print("[TESTDATA] Generiere Testdaten-JSON aus ChromaDB...")
    heute = date.today().isoformat()

    # ChromaDB nochmal abfragen — jetzt inkl. Strategie-Docs (max. 4, Rest Fakten)
    query = f"Testdaten Selektoren Strategie Testfälle Fehlermeldungen für {state['target_url']}"
    docs = _lade_docs(query, state["target_url"], k=8, k_llm=4)

    context = "\n\n".join([
        f"[{doc.metadata.get('type','?')}]\n{doc.page_content}"
        for doc in docs
    ])

    print(f"[TESTDATA] {len(docs)} Dokumente (inkl. Strategie-Docs):")
    for doc in docs:
        print(f"  → {doc.metadata.get('type','?')}")

    chain = ChatPromptTemplate.from_template(TESTDATA_PROMPT) | llm | StrOutputParser()
    result = chain.invoke({
        "context": context,
        "url": state["target_url"],
        "heute": heute,
    })

    print(f"[TESTDATA] ✓ Testdaten-JSON generiert (Datum: {heute})")
    return {
        "messages": [HumanMessage(content="testdata_agent: Testdaten-JSON generiert")],
        "test_results": state.get("test_results", []) + [{
            "agent": "testdata_agent", "result": result,
        }],
        "test_data": result,
        "last_agent": "testdata_agent",
    }



# ─── Strategy Agent ───────────────────────────────────────────────────────────

STRATEGY_PROMPTS = {
    "strategy": """Du bist ein erfahrener Test-Manager (ISTQB).
Analysiere diese App-Dokumentation und erstelle eine Teststrategie.

Dokumentation:
{context}

Erstelle eine Teststrategie mit:
1. Risikobasierter Ansatz — welche Bereiche haben höchstes Fehlerrisiko?
2. Äquivalenzklassen — welche Eingabe-Partitionen gibt es pro Feld?
3. Grenzwertanalyse — welche Grenzwerte sind zu testen?
4. Negative Tests — welche Fehlerfälle müssen abgedeckt sein?

Schreibe klar und präzise, keine Aufzählungen von Selbstverständlichkeiten.""",

    "concept": """Du bist ein erfahrener Test-Manager (ISTQB).
Erstelle Testkonzepte pro Komponente basierend auf dieser Dokumentation.

Dokumentation:
{context}

Erstelle für jede identifizierte Komponente ein Testkonzept:
- Komponente: Name
- Testziel: Was soll verifiziert werden?
- Testfälle: Happy Path, Negativfälle, Edge Cases
- Playwright-Ansatz: Welche Selektoren/Assertions sind sinnvoll?

Fokus auf umsetzbare, konkrete Testfälle.""",

    "risks": """Du bist ein erfahrener Test-Manager mit Fokus auf Risikoanalyse.
Analysiere diese Dokumentation auf typische Bug-Muster und Risiken.

Dokumentation:
{context}

Identifiziere:
1. Bekannte Risikobereiche — wo entstehen typischerweise Bugs?
2. Typische Fehlermuster — fehlende Validierung, Auth-Bypässe, Race Conditions
3. Regressionsrisiken — was könnte bestehende Tests brechen?
4. Testlücken — was lässt sich mit Playwright NICHT testen?

Sei konkret und applikationsspezifisch.""",

    "acceptance": """Du bist ein erfahrener Test-Manager.
Erstelle Akzeptanzkriterien und Definition of Done.

Dokumentation:
{context}

Erstelle:
1. Akzeptanzkriterien pro Hauptfunktion — wann gilt ein Feature als korrekt implementiert?
2. Definition of Done für den Testprozess — wann ist eine Testrunde abgeschlossen?
3. Qualitätsschwellen — z.B. mind. X% Tests grün, keine kritischen Fehler offen

Formuliere messbar und überprüfbar.""",
}


def strategy_node(state: TeamState) -> dict:
    print("[STRATEGY] Generiere Teststrategien via Haiku...")

    # App-Kontext direkt aus State — sauber getrennt von Testdaten
    context = state.get("app_context", "")[:4000]
    if not context:
        # Fallback: letzten app_context_agent Eintrag suchen
        ctx_data = next(
            (r for r in reversed(state.get("test_results", [])) if r["agent"] == "app_context_agent"),
            {"result": ""}
        )
        context = ctx_data["result"][:4000]
    url = state.get("target_url", "unbekannt")

    vs = _get_vectorstore()
    from langchain_core.documents import Document
    generated = []

    geloescht = _loesche_llm_docs(url)
    if geloescht:
        print(f"[STRATEGY] {geloescht} alte Strategie-Docs für {url} aus ChromaDB entfernt")

    type_map = {
        "strategy":   "test_strategy",
        "concept":    "test_concept",
        "risks":      "risk_analysis",
        "acceptance": "acceptance_criteria",
    }

    chain = ChatPromptTemplate.from_template("{prompt}") | llm_haiku | StrOutputParser()

    generated_texts = []
    for key, doc_type in type_map.items():
        print(f"[STRATEGY] Generiere {doc_type}...")
        text = chain.invoke({"prompt": STRATEGY_PROMPTS[key].format(context=context)})
        doc = Document(
            page_content=text,
            metadata={"type": doc_type, "url": url, "generated": "llm"},
        )
        vs.add_documents([doc])
        generated.append(doc_type)
        generated_texts.append(text)

    print(f"[STRATEGY] ✓ {len(generated)} Dokumente in ChromaDB: {generated}")

    # ── MD-Dateien schreiben ──────────────────────────────────────────────────
    import re as _re
    strategy_dir = f"generated_tests/strategy_{state['thread_id']}"
    os.makedirs(strategy_dir, exist_ok=True)

    file_map = {
        "test_strategy":      "01_teststrategie.md",
        "test_concept":       "02_testkonzept.md",
        "risk_analysis":      "03_risikoanalyse.md",
        "acceptance_criteria":"04_akzeptanzkriterien.md",
    }
    written = []
    for doc_type, texts_item in zip(type_map.values(), generated_texts):
        filename = file_map.get(doc_type, f"{doc_type}.md")
        filepath = f"{strategy_dir}/{filename}"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {doc_type.replace('_', ' ').title()}\n")
            f.write(f"_Generiert am {date.today().isoformat()} für {url}_\n\n")
            f.write(texts_item)
        written.append(filepath)
        print(f"[STRATEGY] → {filepath} ✓")

    return {
        "messages": [HumanMessage(content=f"strategy_agent: {len(generated)} Strategie-Dokumente generiert → {strategy_dir}/")],
        "test_results": state.get("test_results", []) + [{
            "agent": "strategy_agent",
            "result": f"Generiert: {generated}",
            "doc_types": generated,
            "strategy_dir": strategy_dir,
            "md_files": written,
        }],
        "last_agent": "strategy_agent",
        "strategy_done": True,
    }

# ─── Codegen Agent ────────────────────────────────────────────────────────────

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


def codegen_node(state: TeamState) -> dict:
    print("[CODEGEN] Generiere Skript...")
    # Testdaten aus State — von testdata_agent generiert
    test_data = state.get("test_data", "")
    if not test_data:
        # Fallback: letzten testdata_agent Eintrag suchen
        td = next(
            (r for r in reversed(state.get("test_results", [])) if r["agent"] == "testdata_agent"),
            {"result": "keine Testdaten"}
        )
        test_data = td["result"]
    chain = ChatPromptTemplate.from_template(CODEGEN_PROMPT) | llm_codegen | StrOutputParser()
    raw = chain.invoke({
        "url": state["target_url"],
        "task": state["messages"][0].content,
        "test_data": test_data,
    })

    # Bereinigen + validieren
    script = _clean_code(raw, "CODEGEN")

    os.makedirs("generated_tests", exist_ok=True)
    os.makedirs("screenshots", exist_ok=True)
    script_path = f"generated_tests/test_{state['thread_id']}.py"
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script)

    print(f"[CODEGEN] → {script_path} ✓")
    return {
        "messages": [HumanMessage(content=f"codegen_agent: Skript generiert → {script_path}")],
        "test_results": state.get("test_results", []) + [{
            "agent": "codegen_agent",
            "result": script,
            "script_path": script_path,
        }],
        "last_agent": "codegen_agent",
    }

# ─── Executor Node — kein LLM! ────────────────────────────────────────────────

def _collect_dom_snapshots() -> list[dict]:
    snapshots = []
    for json_path in glob.glob("test_snapshots/*.json"):
        try:
            with open(json_path, encoding="utf-8") as f:
                snapshots.append(json.load(f))
        except Exception:
            pass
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


def executor_node(state: TeamState) -> dict:
    script_entries = [r for r in state.get("test_results", [])
                      if r["agent"] in ("codegen_agent", "repair_agent")]
    if not script_entries:
        return {
            "messages": [HumanMessage(content="executor_agent: Kein Skript gefunden")],
            "test_results": state.get("test_results", []) + [{
                "agent": "executor_agent", "result": "kein Skript", "passed": False, "returncode": -1,
            }],
            "last_agent": "executor_agent",
        }

    script_path = script_entries[-1]["script_path"]
    _clear_snapshots()
    os.makedirs("test_snapshots", exist_ok=True)

    print(f"[EXECUTOR] pytest {script_path}")
    try:
        proc = subprocess.run(
            # sys.executable statt "python" — sonst landet pytest unter Windows im System-Python ohne playwright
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
    if not passed:
        # Fehlgeschlagene Tests direkt anzeigen für schnelles Debugging
        failed = _extract_failed_test_names(output)
        if failed:
            print(f"[EXECUTOR] Fehlgeschlagen: {failed}")

    return {
        "messages": [HumanMessage(content=f"executor_agent: {'PASSED' if passed else 'FAILED'}")],
        "test_results": state.get("test_results", []) + [{
            "agent": "executor_agent",
            "result": output,
            "passed": passed,
            "returncode": returncode,
            "dom_snapshots": dom_snapshots,
        }],
        "last_agent": "executor_agent",
    }

# ─── Repair Agent — Diff-basiert, Token-optimiert ─────────────────────────────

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


def repair_node(state: TeamState) -> dict:
    repair_attempts = state.get("repair_attempts", 0) + 1
    print(f"[REPAIR] Versuch {repair_attempts}/{MAX_REPAIRS} — diff-basiert")

    executor_results = [r for r in state["test_results"] if r["agent"] == "executor_agent"]
    last_executor = executor_results[-1] if executor_results else {}
    pytest_output = last_executor.get("result", "")
    dom_snapshots = last_executor.get("dom_snapshots", [])

    script_entries = [r for r in state["test_results"]
                      if r["agent"] in ("codegen_agent", "repair_agent")]
    current = script_entries[-1]
    current_script = current["result"]
    script_path = current["script_path"]

    failed_names = _extract_failed_test_names(pytest_output)
    print(f"[REPAIR] Fehlgeschlagen: {failed_names}")

    # ── Fallback: kein Diff möglich ──────────────────────────────────────────
    if not failed_names:
        print("[REPAIR] Keine Testnamen extrahierbar — Fallback auf komplettes Skript")
        # Komplettes Skript senden (früher [:4000] → LLM gab gekürztes Skript zurück, Tests gingen verloren)
        # llm_codegen (Opus, 64000 Tokens gestreamt), damit das reparierte Skript vollständig zurückkommt
        chain = ChatPromptTemplate.from_template(REPAIR_PROMPT_FULL) | llm_codegen | StrOutputParser()
        raw = chain.invoke({
            "pytest_output": pytest_output[:2000],
            "current_script": current_script,
        })
        fixed_script = _clean_code(raw, "REPAIR-Fallback")
        if not _fallback_repair_ok(current_script, fixed_script):
            fixed_script = current_script
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(fixed_script)
        return {
            "messages": [HumanMessage(content=f"repair_agent: Fallback-Repair (Versuch {repair_attempts})")],
            "test_results": state.get("test_results", []) + [{
                "agent": "repair_agent", "result": fixed_script,
                "script_path": script_path, "attempt": repair_attempts,
                "repaired_functions": [],
            }],
            "repair_attempts": repair_attempts,
            "last_agent": "repair_agent",
        }

    # ── Diff-Repair: nur fehlgeschlagene Funktionen einzeln fixen ────────────
    dom_context = _build_dom_context(dom_snapshots, failed_names)
    fixed_script = current_script
    repaired = []

    chain = ChatPromptTemplate.from_template(REPAIR_PROMPT_FUNC) | llm_codegen | StrOutputParser()

    for func_name in failed_names:
        func_source = _extract_function_source(current_script, func_name)
        if not func_source:
            print(f"[REPAIR] {func_name} nicht im AST gefunden — übersprungen")
            continue

        relevant_output = _relevant_pytest_output(pytest_output, func_name)
        raw_func = chain.invoke({
            "pytest_output": relevant_output[:1000],
            "dom_context": dom_context[:1500],
            "failed_function": func_source,
        })

        fixed_func = _clean_code(raw_func, f"REPAIR-{func_name}")
        fixed_script = _replace_function_in_script(fixed_script, func_name, fixed_func)
        repaired.append(func_name)
        print(f"[REPAIR] {func_name} ✓")

    # Gesamtes Skript nach Diff-Repair nochmal validieren
    if not _validate_python(fixed_script, "REPAIR-gesamt"):
        print("[REPAIR] ✗ Skript nach Diff-Repair ungültig — Fallback auf Original")
        fixed_script = current_script

    with open(script_path, "w", encoding="utf-8") as f:
        f.write(fixed_script)

    tokens_saved = (len(current_script) - sum(
        len(_extract_function_source(current_script, n) or "") for n in repaired
    )) // 4
    print(f"[REPAIR] {len(repaired)} Funktion(en) repariert — ca. {tokens_saved} Tokens gespart")

    return {
        "messages": [HumanMessage(content=f"repair_agent: {len(repaired)} Funktion(en) repariert (Versuch {repair_attempts})")],
        "test_results": state.get("test_results", []) + [{
            "agent": "repair_agent",
            "result": fixed_script,
            "script_path": script_path,
            "attempt": repair_attempts,
            "repaired_functions": repaired,
        }],
        "repair_attempts": repair_attempts,
        "last_agent": "repair_agent",
    }

# ─── Report Agent ─────────────────────────────────────────────────────────────

def report_node(state: TeamState) -> dict:
    print("[REPORT] Erstelle Report...")

    executor_results = [r for r in state["test_results"] if r["agent"] == "executor_agent"]
    last_executor = executor_results[-1] if executor_results else {"result": "keine Ergebnisse", "passed": False}
    codegen_data = next((r for r in state["test_results"] if r["agent"] == "codegen_agent"), {"script_path": "?"})

    repair_history = [
        f"Versuch {r['attempt']}: {r.get('repaired_functions', ['Fallback'])}"
        for r in state["test_results"] if r["agent"] == "repair_agent"
    ]

    chain = (
        ChatPromptTemplate.from_template(
            """Erstelle einen strukturierten Testreport.

URL: {url}
Skript: {script_path}
Gesamtstatus: {status}
Reparaturversuche: {repair_attempts}
Repair-Historie: {repair_history}
pytest Output:
{output}

Format:
# Testreport — {url}
## Zusammenfassung
## Testfälle (Tabelle: Name | Status | Anmerkung)
## Fehlgeschlagene Tests (mit Ursache)
## Reparatur-Historie
## Empfehlungen"""
        )
        | llm | StrOutputParser()
    )

    report = chain.invoke({
        "url": state["target_url"],
        "script_path": codegen_data.get("script_path", "?"),
        "status": "PASSED ✓" if last_executor.get("passed") else "FAILED ✗",
        "repair_attempts": state.get("repair_attempts", 0),
        "repair_history": repair_history,
        "output": last_executor["result"][:3000],
    })

    report_path = f"generated_tests/report_{state['thread_id']}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[REPORT] → {report_path} ✓")
    return {
        "messages": [HumanMessage(content=f"report_agent: Report fertig → {report_path}")],
        "test_results": state.get("test_results", []) + [{
            "agent": "report_agent", "result": report, "report_path": report_path,
        }],
        "last_agent": "report_agent",
    }

# ─── Graph ────────────────────────────────────────────────────────────────────

graph = StateGraph(TeamState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("app_context_agent", app_context_node)
graph.add_node("strategy_agent", strategy_node)
graph.add_node("testdata_agent", testdata_node)
graph.add_node("codegen_agent", codegen_node)
graph.add_node("executor_agent", executor_node)
graph.add_node("repair_agent", repair_node)
graph.add_node("report_agent", report_node)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],
    {
        "app_context_agent": "app_context_agent",
        "strategy_agent":    "strategy_agent",
        "testdata_agent":    "testdata_agent",
        "codegen_agent":     "codegen_agent",
        "executor_agent": "executor_agent",
        "repair_agent":   "repair_agent",
        "report_agent":   "report_agent",
        "FINISH":         END,
    },
)
for member in MEMBERS:
    graph.add_edge(member, "supervisor")

memory = MemorySaver()
app = graph.compile(checkpointer=memory)

# ─── Start ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    TARGET_URL = "https://the-internet.herokuapp.com/login"
    THREAD_ID = "run_001"

   # TARGET_URL = "https://fakerestapi.azurewebsites.net"
   # THREAD_ID  = "run_fakeapi_001"

    print(f"\n{'='*60}")
    print(f"Testing-Agent startet — {TARGET_URL}")
    print(f"{'='*60}\n")

    try:
        result = app.invoke(
            {
           "messages": [HumanMessage(content=(
                "Teste den Login-Bereich vollständig: Happy Path, Fehlerfälle, Sonderzeichen. "
                "Bekannte Test-Credentials: username='tomsmith', password='SuperSecretPassword!'"
                ))],
                "test_results": [],
                "iterations": 0,
                "repair_attempts": 0,
                "target_url": TARGET_URL,
                "thread_id": THREAD_ID,
                "last_agent": "keiner",
                "strategy_done": False,
                "app_context": "",
                "test_data": "",
            },
            config={
                "recursion_limit": 40,
                "configurable": {"thread_id": THREAD_ID},
            },
        )

        print(f"\n{'='*60}\nTESTREPORT\n{'='*60}")
        report_data = next((r for r in result["test_results"] if r["agent"] == "report_agent"), None)
        if report_data:
            print(report_data["result"])
            print(f"\n→ Report: {report_data.get('report_path')}")

        executor_results = [r for r in result["test_results"] if r["agent"] == "executor_agent"]
        if executor_results:
            last = executor_results[-1]
            print(f"\nGesamtstatus:       {'✓ PASSED' if last['passed'] else '✗ FAILED'}")
            print(f"Executor-Läufe:     {len(executor_results)}")

        repair_entries = [r for r in result["test_results"] if r["agent"] == "repair_agent"]
        for r in repair_entries:
            fns = r.get("repaired_functions") or ["Fallback"]
            print(f"Repair {r['attempt']}:          {fns}")

        print(f"Repair-Versuche:    {result.get('repair_attempts', 0)}")
        print(f"Supervisor-Iter.:   {result['iterations']}")

    except GraphRecursionError:
        print("\n[FEHLER] recursion_limit erreicht")
        snapshot = app.get_state({"configurable": {"thread_id": THREAD_ID}})
        done = [r["agent"] for r in snapshot.values.get("test_results", [])]
        print(f"Abgeschlossene Agents: {done}")