"""
agent_main.py — Orchestrierungs-Loop + Supervisor (pure Anthropic SDK)
======================================================================
Ersetzt LangGraph's StateGraph, graph.compile(), app.invoke().

Architektur:
  run_pipeline()  →  while-Loop  →  supervisor()  →  AGENT_MAP[name](state)
                                                   ↗
  Ersetzt:  graph.add_edge(START, "supervisor")
            graph.add_conditional_edges("supervisor", ...)
            for member in MEMBERS: graph.add_edge(member, "supervisor")

Supervisor:
  Ersetzt with_structured_output(RouteDecision) durch SDK
  Structured Output (output_config.format, JSON-Schema) — erzwungene Tool-Aufrufe
  (tool_choice "any") lehnen die 5.5-Modelle ab.

Checkpointing:
  save_checkpoint(state) nach jedem Agent-Aufruf ersetzt MemorySaver.
  load_checkpoint(thread_id) ermöglicht Resume nach Absturz.
"""

import os
import sys
import json
import argparse
from dotenv import load_dotenv

# Ausgabe auf UTF-8 — sonst UnicodeEncodeError bei ✓/✗/→, wenn stdout unter Windows
# in Datei oder Pipe umgeleitet wird (dann gilt die ANSI-Codepage cp1252)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Langfuse ist optional — API-Pfad je nach Version unterschiedlich
try:
    from langfuse import observe, Langfuse, get_client as _lf_get_client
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
        def decorator(fn):
            return fn
        return decorator(args[0]) if (args and callable(args[0]) and not kwargs) else decorator

    class Langfuse:
        def flush(self):
            pass

    class _LangfuseContext:
        def update_current_observation(self, **kwargs):
            pass

langfuse_context = _LangfuseContext()

from agent_state import TeamState, save_checkpoint, load_checkpoint, MAX_REPAIRS, MAX_ITERATIONS, MODEL_SONNET
from agent_nodes import (
    _sende,    # gemeinsamer Request-Helper (einmaliger SDK-Client + Fallback)
    app_context_node,
    strategy_node,
    testdata_node,
    codegen_node,
    executor_node,
    repair_node,
    report_node,
)

load_dotenv()

# ─── Konfiguration ────────────────────────────────────────────────────────────

# MAX_ITERATIONS, MAX_REPAIRS, MODEL_SONNET — aus agent_state importiert

try:
    _langfuse = Langfuse()  # liest LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY aus .env
except Exception as e:
    print(f"[WARN] Langfuse nicht initialisiert ({e}) — Tracing deaktiviert")
    _langfuse = Langfuse()  # No-op Fallback aus obigem except-Block

AGENT_MAP = {
    "app_context_agent": app_context_node,
    "strategy_agent":    strategy_node,
    "testdata_agent":    testdata_node,
    "codegen_agent":     codegen_node,
    "executor_agent":    executor_node,
    "repair_agent":      repair_node,
    "report_agent":      report_node,
}

# ─── Supervisor — ersetzt with_structured_output(RouteDecision) ───────────────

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

# JSON-Schema für Structured Output — ersetzt Pydantic RouteDecision + with_structured_output.
# Früher ein Tool mit tool_choice "any"; erzwungene Tool-Aufrufe lehnen die 5.5-Modelle mit 400 ab.
ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "next": {
            "type": "string",
            "enum": [
                "app_context_agent", "strategy_agent", "testdata_agent",
                "codegen_agent", "executor_agent", "repair_agent",
                "report_agent", "FINISH",
            ],
            "description": "Name des nächsten Agents oder FINISH.",
        },
        "reasoning": {
            "type": "string",
            "description": "Begründung für die Entscheidung (1-2 Sätze).",
        },
    },
    "required": ["next", "reasoning"],
    "additionalProperties": False,
}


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


@observe(name="supervisor")
def supervisor(state: TeamState) -> str:
    """
    Ersetzt: supervisor_node() aus main.py + LangGraph-Routing.
    Gibt den Namen des nächsten Agents zurück, oder 'FINISH'.

    Hardcoded Guardrails bleiben identisch zu main.py:
      Iterationslimit → Report erzwingen, repair_agent → executor_agent,
      nach report_agent → FINISH, max. MAX_REPAIRS Reparaturen.
    """
    report_fertig = any(r["agent"] == "report_agent" for r in state.test_results)

    # ── Guardrails — Code-Invariante schlägt LLM-Entscheidung ────────────────
    erzwungen = _erzwungene_route(state.last_agent, state.iterations > MAX_ITERATIONS, report_fertig)
    if erzwungen:
        print(f"[SUPERVISOR] iter={state.iterations} → {erzwungen} (Guardrail)")
        langfuse_context.update_current_observation(
            output=erzwungen,
            metadata={"reason": f"guardrail: last_agent={state.last_agent}"},
        )
        return erzwungen

    # ── Kontext für LLM aufbauen ──────────────────────────────────────────────
    executor_results = [r for r in state.test_results if r["agent"] == "executor_agent"]
    executor_status = (
        "PASSED" if executor_results[-1].get("passed") else "FAILED"
    ) if executor_results else "noch nicht gelaufen"

    system_prompt = (SUPERVISOR_PROMPT
        .replace("{url}", state.target_url)
        .replace("{last_agent}", state.last_agent or "")
        .replace("{executor_status}", executor_status)
        .replace("{repair_attempts}", str(state.repair_attempts))
        .replace("{max_repairs}", str(MAX_REPAIRS))
        .replace("{strategy_done}", str(state.strategy_done)))

    # Konversationshistorie aus State — SDK-Format [{"role": ..., "content": ...}]
    # Supervisor liest nur, schreibt nicht zurück in state.messages
    messages_for_api = list(state.messages)

    # SDK erfordert: messages müssen mit "user" enden
    if not messages_for_api or messages_for_api[-1]["role"] != "user":
        messages_for_api.append({
            "role": "user",
            "content": "Welcher Agent soll als nächstes ausgeführt werden?",
        })

    # ── LLM-Aufruf mit Structured Output — garantiert JSON nach ROUTE_SCHEMA ──
    # Äquivalent zu: supervisor_llm = llm.with_structured_output(RouteDecision, method="json_schema")
    # effort "low": Routing ist einfach; das Denken zählt gegen max_tokens
    response = _sende({
        "model": MODEL_SONNET,
        "max_tokens": 4096,
        "system": system_prompt,
        "messages": messages_for_api,
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": ROUTE_SCHEMA},
        },
    })

    # Antwort kann mit (leeren) thinking-Blöcken beginnen — Text-Block nach type suchen
    text_block = next(
        (block for block in response.content if block.type == "text"),
        None,
    )

    if text_block is None:
        # z.B. stop_reason "refusal" oder "max_tokens" — defensiver Fallback
        fallback = _korrigiere_route("FINISH", state.repair_attempts, report_fertig)
        print(f"[SUPERVISOR] WARN: keine Antwort (stop_reason={response.stop_reason}) — Fallback {fallback}")
        langfuse_context.update_current_observation(
            output=fallback,
            metadata={"reason": f"fallback: stop_reason={response.stop_reason}"},
        )
        return fallback

    decision = json.loads(text_block.text)
    reasoning  = decision.get("reasoning", "")
    next_agent = _korrigiere_route(decision["next"], state.repair_attempts, report_fertig)

    print(
        f"[SUPERVISOR] iter={state.iterations} repair={state.repair_attempts} "
        f"last={state.last_agent} → {decision['next']}: {reasoning[:70]}"
    )
    if next_agent != decision["next"]:
        print(f"[SUPERVISOR] Guardrail: {decision['next']} → {next_agent}")

    langfuse_context.update_current_observation(
        input=f"last_agent={state.last_agent}, executor_status={executor_status}",
        output=next_agent,
        metadata={
            "reasoning": reasoning,
            "repair_attempts": state.repair_attempts,
            "strategy_done": state.strategy_done,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
    )

    return next_agent


# ─── Orchestrierungs-Loop — ersetzt StateGraph + app.invoke() ─────────────────

@observe(name="run_pipeline")
def run_pipeline(state: TeamState) -> TeamState:
    """
    Ersetzt: app.invoke({...}, config={...})

    LangGraph-Graph war: START → supervisor → agent → supervisor → agent → ... → END
    Hier: while-Loop mit supervisor() als Routing-Funktion.
    """
    print(f"\n{'='*60}")
    print(f"Testing-Agent startet — {state.target_url}")
    print(f"{'='*60}\n")

    langfuse_context.update_current_observation(
        input=state.target_url,
        metadata={"thread_id": state.thread_id},
    )

    # Kein Schleifen-Limit hier: der Supervisor erzwingt nach MAX_ITERATIONS
    # report_agent und danach FINISH — so endet jeder Lauf mit einem Report
    while True:
        state.iterations += 1

        # Supervisor entscheidet (inkl. Guardrail)
        next_agent_name = supervisor(state)
        state.next_agent = next_agent_name

        if next_agent_name == "FINISH":
            print(f"[ORCHESTRATOR] FINISH nach {state.iterations} Iterationen")
            break

        agent_fn = AGENT_MAP.get(next_agent_name)
        if agent_fn is None:
            print(f"[ORCHESTRATOR] WARN: unbekannter Agent '{next_agent_name}' — Fallback zu report_agent")
            agent_fn = AGENT_MAP["report_agent"]

        print(f"\n[ORCHESTRATOR] Iteration {state.iterations}: {next_agent_name}")
        agent_fn(state)

        # Checkpoint nach jedem Schritt — ersetzt MemorySaver
        save_checkpoint(state)

    langfuse_context.update_current_observation(
        output=f"last_agent={state.last_agent}, iterations={state.iterations}",
        metadata={
            "total_iterations": state.iterations,
            "repair_attempts": state.repair_attempts,
            "final_agent": state.last_agent,
        },
    )

    # Langfuse-Daten flushen bevor Prozess endet
    _langfuse.flush()

    return state


# ─── Ausgabe — identisch zu main.py ───────────────────────────────────────────

def print_summary(state: TeamState) -> None:
    """Ersetzt den result-Ausgabeblock am Ende von main.py."""
    print(f"\n{'='*60}\nTESTREPORT\n{'='*60}")

    report_data = next(
        (r for r in state.test_results if r["agent"] == "report_agent"), None
    )
    if report_data:
        print(report_data["result"])
        print(f"\n→ Report: {report_data.get('report_path')}")

    executor_results = [r for r in state.test_results if r["agent"] == "executor_agent"]
    if executor_results:
        last = executor_results[-1]
        print(f"\nGesamtstatus:    {'✓ PASSED' if last['passed'] else '✗ FAILED'}")
        print(f"Executor-Läufe:  {len(executor_results)}")

    repair_entries = [r for r in state.test_results if r["agent"] == "repair_agent"]
    for r in repair_entries:
        fns = r.get("repaired_functions") or ["Fallback"]
        print(f"Repair {r['attempt']}:       {fns}")

    print(f"Repair-Versuche: {state.repair_attempts}")
    print(f"Iterationen:     {state.iterations}")


# ─── Start ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Testing-Agent")
    parser.add_argument("--url",    default="https://the-internet.herokuapp.com/login", help="Ziel-URL")
    parser.add_argument("--thread", default="run_001", help="Thread-ID (eindeutiger Run-Name)")
    parser.add_argument("--reset",  action="store_true", help="Checkpoint löschen und neu starten")
    args = parser.parse_args()

    TARGET_URL = args.url
    THREAD_ID  = args.thread

    if args.reset:
        checkpoint_path = os.path.join("checkpoints", f"{THREAD_ID}.json")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print(f"[ORCHESTRATOR] Checkpoint gelöscht — starte neu")

    state = load_checkpoint(THREAD_ID)
    if state is None:
        state = TeamState(
            messages=[{
                "role": "user",
                "content": (
                    "Teste den Login-Bereich vollständig: Happy Path, Fehlerfälle, Sonderzeichen. "
                    "Bekannte Test-Credentials: username='tomsmith', password='SuperSecretPassword!'"
                ),
            }],
            target_url=TARGET_URL,
            thread_id=THREAD_ID,
        )
    else:
        print(f"[ORCHESTRATOR] Checkpoint geladen — fortsetze ab Iteration {state.iterations}")

    try:
        final_state = run_pipeline(state)
        print_summary(final_state)
    except KeyboardInterrupt:
        print("\n[ORCHESTRATOR] Abgebrochen — Checkpoint gespeichert.")
        # state und final_state sind dasselbe Objekt (Nodes mutieren in-place) —
        # save_checkpoint(state) sichert den aktuellen Stand korrekt.
        save_checkpoint(state)
