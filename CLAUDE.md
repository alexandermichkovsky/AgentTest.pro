# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run the main agent pipeline (generates, executes, and repairs tests)
python main.py

# Build the ChromaDB knowledge base with hardcoded test data
python knowledge_base.py

# Index a target app (crawl live pages + parse OpenAPI/Swagger specs)
python Indexer.py --url https://target-url.com --pages /login --reset

# Run generated tests manually
python -m pytest generated_tests/test_*.py -v --tb=short

# Run a single generated test file
python -m pytest generated_tests/test_run_001.py -v --tb=short
```

Dependencies are managed via pip (no pyproject.toml or requirements.txt in repo). Key packages: `langchain`, `langchain-anthropic`, `langgraph`, `playwright`, `chromadb`, `sentence-transformers`, `pytest`.

## Architecture

This is a **5-agent LangGraph pipeline** that auto-generates, executes, and self-repairs Playwright pytest tests against a target web application.

### Agent Flow

```
RAG Agent → Codegen Agent → Executor Agent → [Repair Agent → Executor Agent]* → Report Agent
```

- **RAG Agent** (`main.py`): Queries ChromaDB vector store for selectors, test data, and UI patterns relevant to the target URL.
- **Codegen Agent** (`main.py`): LLM generates a full pytest+Playwright test script using AAA (Arrange-Act-Assert) pattern based on RAG context.
- **Executor Agent** (`main.py`): Runs `pytest` as a subprocess (no LLM). On failure, `conftest.py` auto-captures DOM snapshots and screenshots.
- **Repair Agent** (`main.py`): Uses diff-based repair — extracts only failed test functions and sends them to the LLM with DOM snapshot context. Max 3 repair cycles.
- **Report Agent** (`main.py`): Generates a markdown report in `generated_tests/`.

The **Supervisor** (`main.py`) routes between agents and enforces sequencing via hardcoded guardrails (not just LLM routing).

### Key Files

| File | Purpose |
|------|---------|
| `main.py` | All agent nodes, supervisor, LangGraph state/graph definition |
| `Indexer.py` | Playwright web crawler + OpenAPI parser to build the knowledge base |
| `knowledge_base.py` | Hardcoded test data/selectors loader for the-internet.herokuapp.com |
| `conftest.py` | pytest hooks: captures DOM + screenshots on test failure as JSON/HTML for repair context |
| `mcp_tools.py` | Optional MCP protocol tool definitions |

### Configuration (main.py)

```python
llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=4096)       # supervisor/repair/report
llm_codegen = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=8192) # codegen
MAX_REPAIRS = 3
MAX_ITERATIONS = 16       # supervisor loop limit
EXECUTOR_TIMEOUT = 120    # pytest subprocess timeout (seconds)
CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

### Output Directories

- `generated_tests/` — Generated `test_run_*.py` scripts and `report_run_*.md` reports
- `test_snapshots/` — DOM HTML and JSON metadata captured by conftest on failures
- `screenshots/` — PNG screenshots captured on test failure (`fehler_*.png`)
- `chroma_db/` — Persistent ChromaDB vector store

### Environment Variables (`.env`)

```
ANTHROPIC_API_KEY=...
LANGSMITH_API_KEY=...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT="testing-agent-phase4"
```

## Key Design Decisions

- **Comments and variable names are in German** throughout the codebase.
- Generated tests intentionally have no try/except — `conftest.py` handles all failure diagnostics automatically.
- Repair is token-efficient: only failed functions are sent to the LLM, not the full script. AST manipulation extracts and replaces individual functions.
- The supervisor enforces `repair_agent → executor_agent` ordering in code, overriding LLM routing decisions.
- Code generation strips markdown fences and validates Python syntax via AST before saving.
- To change the target app, update `TARGET_URL` and `THREAD_ID` at the bottom of `main.py` and rebuild the knowledge base with `Indexer.py`.
