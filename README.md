# Testing Agent Phase 4

Ein KI-gestütztes System zur automatischen Generierung, Ausführung und Selbstreparatur von Playwright-Tests gegen Web-Applikationen — angetrieben durch ein **7-Agenten LangGraph-Pipeline**.

## Funktionsweise

```
app_context_agent → strategy_agent → testdata_agent → codegen_agent
    → executor_agent → [repair_agent → executor_agent]* → report_agent
```

| Agent | Modell | Aufgabe |
|---|---|---|
| `app_context_agent` | — (kein LLM) | Holt rohe App-Dokumentation aus ChromaDB |
| `strategy_agent` | Claude Haiku 5.5 | Erstellt Teststrategie, Testkonzepte und Akzeptanzkriterien |
| `testdata_agent` | Claude Sonnet 5.5 | Generiert Testdaten-JSON aus App-Kontext |
| `codegen_agent` | Claude Opus 5.5 | Generiert vollständiges pytest+Playwright-Skript (AAA-Muster) |
| `executor_agent` | — (kein LLM) | Führt pytest als Subprocess aus, `conftest.py` erfasst Fehler-Snapshots |
| `repair_agent` | Claude Opus 5.5 | Repariert nur fehlgeschlagene Testfunktionen (max. 3 Zyklen) |
| `report_agent` | Claude Sonnet 5.5 | Erstellt strukturierten Markdown-Bericht |

## Setup

### Voraussetzungen

- Python 3.11+
- Playwright-Browser-Binaries

### Installation

```bash
# Virtuelle Umgebung erstellen und aktivieren
python -m venv .venv311
.venv311\Scripts\activate  # Windows
# oder: source .venv311/bin/activate  # Linux/macOS

# Abhängigkeiten installieren
pip install langchain langchain-anthropic langgraph langchain-chroma
pip install langchain-huggingface sentence-transformers
pip install playwright pytest chromadb python-dotenv requests

# Playwright-Browser installieren
playwright install chromium
```

### Umgebungsvariablen

Erstelle eine `.env`-Datei im Projektverzeichnis:

```env
ANTHROPIC_API_KEY=sk-ant-...
LANGSMITH_API_KEY=ls__...        # optional, für Tracing
LANGCHAIN_TRACING_V2=true        # optional
LANGCHAIN_PROJECT="testing-agent-phase4"
```

## Verwendung

### 1. Knowledge Base aufbauen

**Option A — Vordefinierte Testdaten (the-internet.herokuapp.com):**

```bash
python knowledge_base.py
```

**Option B — Eigene App indexieren:**

```bash
# Nur Web-Crawling
python Indexer.py --url https://meine-app.com --pages /login /dashboard

# Mit OpenAPI/Swagger-Spec
python Indexer.py --url https://meine-app.com --swagger https://meine-app.com/api/swagger.json --pages /login

# Knowledge Base zurücksetzen und neu aufbauen
python Indexer.py --url https://meine-app.com --pages /login --reset
```

### 2. Ziel-App konfigurieren

In `main.py` am Ende der Datei `TARGET_URL` und `THREAD_ID` anpassen:

```python
TARGET_URL = "https://meine-app.com"
THREAD_ID  = "meine-app-001"
```

### 3. Pipeline starten

```bash
python main.py
```

### 4. Generierte Tests manuell ausführen

```bash
# Alle generierten Tests
python -m pytest generated_tests/test_*.py -v --tb=short

# Einzelne Test-Datei
python -m pytest generated_tests/test_run_001.py -v --tb=short
```

## Projektstruktur

```
testing-agent-phase4/
├── main.py              # Alle Agenten, Supervisor, LangGraph-Graph
├── Indexer.py           # Web-Crawler + OpenAPI-Parser für Knowledge Base
├── knowledge_base.py    # Vordefinierte Testdaten für the-internet.herokuapp.com
├── conftest.py          # pytest-Hooks: DOM-Snapshots + Screenshots bei Fehlern
├── agent_state.py       # Zustandsdefinitionen
├── mcp_tools.py         # Optionale MCP-Protokoll-Tool-Definitionen
├── playwright_subgraph.py
├── generated_tests/     # Generierte test_run_*.py Skripte + report_run_*.md
├── test_snapshots/      # DOM-HTML und JSON-Metadaten bei Testfehlern
├── screenshots/         # PNG-Screenshots bei Testfehlern (fehler_*.png)
└── chroma_db/           # Persistenter ChromaDB Vektorspeicher
```

## Konfiguration

Alle Parameter befinden sich im oberen Bereich von `main.py`:

```python
MAX_REPAIRS      = 3     # maximale Reparaturzyklen pro Test-Run
MAX_ITERATIONS   = 16    # Supervisor-Loop-Limit
EXECUTOR_TIMEOUT = 600   # pytest-Subprocess-Timeout (Sekunden)
CHROMA_PATH      = "./chroma_db"
EMBEDDING_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
```

## Design-Entscheidungen

- **Token-Effizienz:** Der Repair-Agent sendet nur fehlgeschlagene Testfunktionen an das LLM (via AST-Extraktion), nicht das gesamte Skript.
- **Robuste Code-Generierung:** Markdown-Fences werden nach jedem LLM-Aufruf entfernt; Python-Syntax wird via AST validiert bevor Dateien geschrieben werden.
- **Deterministische Steuerung:** Der Supervisor erzwingt die Reihenfolge `repair_agent → executor_agent` im Code — LLM-Routing-Entscheidungen können dies nicht überschreiben.
- **Automatische Fehlerdiagnose:** Generierte Tests haben kein try/except — `conftest.py` erfasst bei Fehlern automatisch DOM-Snapshots und Screenshots als Kontext für den Repair-Agent.
- **Kommentare auf Deutsch:** Variablennamen und Kommentare im gesamten Codebase sind auf Deutsch.
