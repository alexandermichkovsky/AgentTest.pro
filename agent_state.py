"""
agent_state.py — State-Dataclass + JSON-Checkpointing
======================================================
Ersetzt LangGraph's TypedDict + add_messages + MemorySaver.
"""

import json
import os
import re
import tempfile
from dataclasses import dataclass, field, fields, asdict
from typing import Optional

CHECKPOINT_DIR = "checkpoints"

# ─── Zentrale Konfiguration — in agent_nodes.py + agent_main.py importiert ───
MAX_REPAIRS     = 3
MAX_ITERATIONS  = 16
# pytest-Timeout in Sekunden. 120 s war zu knapp: eine grüne Suite mit 36 Tests braucht schon
# ~75 s, und jede fehlschlagende Playwright-Aktion wartet bis zu 30 s
EXECUTOR_TIMEOUT = 600
MODEL_OPUS      = "claude-opus-5-5"    # Codegen + Repair
MODEL_SONNET    = "claude-sonnet-5-5"  # Supervisor, Testdaten, Report
MODEL_HAIKU     = "claude-haiku-5-5"   # Strategie

# Server-seitiger Fallback bei Ablehnung (stop_reason "refusal") — nur Opus/Sonnet,
# Haiku 5.5 hat keinen Fallback (fallbacks-Parameter wäre dort ein 400)
FALLBACK_BETA          = "server-side-fallback-2026-07-01"
MODELLE_MIT_FALLBACK   = (MODEL_OPUS, MODEL_SONNET)


def _safe_thread_id(thread_id: str) -> str:
    """Verhindert Path-Traversal — erlaubt nur [a-zA-Z0-9_-]."""
    sanitized = re.sub(r"[^\w\-]", "_", thread_id)
    if not sanitized:
        raise ValueError(f"Ungültige thread_id: {thread_id!r}")
    return sanitized


@dataclass
class TeamState:
    """
    Ersetzt: class TeamState(TypedDict) mit Annotated[list, add_messages].

    messages:    SDK-Format [{"role": "user"/"assistant", "content": "..."}]
                 Nodes appenden direkt — kein LangGraph-Reducer nötig.
    next_agent:  Ersetzt state["next"] — vom Supervisor gesetzt.
    """
    messages:        list  = field(default_factory=list)
    test_results:    list  = field(default_factory=list)
    iterations:      int   = 0
    repair_attempts: int   = 0
    target_url:      str   = ""
    thread_id:       str   = ""
    last_agent:      str   = ""   # leer = noch kein Agent gelaufen
    strategy_done:   bool  = False
    app_context:     str   = ""
    test_data:       str   = ""
    next_agent:      str   = ""

    def __post_init__(self) -> None:
        # thread_id einmal bei Erstellung sanitisieren — alle Pfadkonstruktionen downstream sind damit sicher
        if self.thread_id:
            self.thread_id = _safe_thread_id(self.thread_id)


def save_checkpoint(state: TeamState) -> None:
    """
    Ersetzt: MemorySaver — serialisiert State nach checkpoints/<thread_id>.json.
    Atomares Schreiben via temp-Datei + os.replace — kein korruptes JSON bei Absturz.
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, f"{_safe_thread_id(state.thread_id)}.json")
    tmp_fd, tmp_path = tempfile.mkstemp(dir=CHECKPOINT_DIR, suffix=".tmp")
    committed = False
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(asdict(state), f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
        committed = True
    finally:
        if not committed:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def load_checkpoint(thread_id: str) -> Optional[TeamState]:
    """
    Ersetzt: app.get_state({"configurable": {"thread_id": ...}}).
    Filtert unbekannte Felder — robust gegen Schema-Änderungen im TeamState.
    """
    path = os.path.join(CHECKPOINT_DIR, f"{_safe_thread_id(thread_id)}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"[CHECKPOINT] WARN: Checkpoint {path} korrupt ({e}) — neuer Start")
        return None
    known_fields = {f.name for f in fields(TeamState)}
    filtered = {k: v for k, v in data.items() if k in known_fields}
    return TeamState(**filtered)
