# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Variant A — LangGraph pipeline (target configured at the bottom of main.py)
python main.py

# Variant B — pure Anthropic SDK pipeline with JSON checkpoints + resume
python agent_main.py --url https://the-internet.herokuapp.com/login --thread run_005
python agent_main.py --thread run_005 --reset   # delete checkpoint, start fresh

# Build the ChromaDB knowledge base with hardcoded test data (the-internet.herokuapp.com)
python knowledge_base.py

# Index a target app (crawl live pages + optionally parse an OpenAPI/Swagger spec)
python Indexer.py --url https://target-url.com --pages /login --reset
python Indexer.py --url https://target-url.com --swagger https://target-url.com/swagger.json --pages /login

# Run generated tests manually
python -m pytest generated_tests/test_*.py -v --tb=short
python -m pytest generated_tests/test_run_001.py -v --tb=short
```

Dependencies are managed via pip in the `.venv311` virtualenv (no pyproject.toml or requirements.txt in repo). Key packages: `langchain`, `langchain-anthropic`, `langchain-chroma`, `langchain-huggingface`, `langgraph`, `anthropic`, `langfuse` (optional), `playwright`, `chromadb`, `sentence-transformers`, `pytest`, `python-dotenv`, `requests`.

## Architecture

A **7-agent pipeline** that derives a test strategy from a knowledge base, then auto-generates, executes and self-repairs Playwright pytest tests against a target web application.

### Agent Flow

```
app_context → strategy → testdata → codegen → executor → [repair → executor]* → report
```

| Agent | LLM | Purpose |
|---|---|---|
| `app_context_agent` | none | `_lade_docs` (k=8, facts only, no LLM docs) for selectors, endpoints, schema |
| `strategy_agent` | Haiku 5.5 (effort medium) | Generates ISTQB-style strategy docs, replacing earlier LLM docs for the same URL in ChromaDB. Variant A: 4 calls → 4 docs + `strategy_<thread>/01–04_*.md`. Variant B: 1 combined call → 1 doc + `strategy_<thread>/teststrategie.md`. Runs once (`strategy_done`) |
| `testdata_agent` | Sonnet 5.5 (effort medium) | `_lade_docs` again, now allowing strategy docs (max 4 in A, 1 in B), and produces test-data JSON (valid user, selectors, invalid/edge cases, expected messages) |
| `codegen_agent` | Opus 5.5 (effort high, 64000 tokens, streamed) | Generates the full pytest+Playwright script `generated_tests/test_<thread>.py` (AAA pattern, German test names) |
| `executor_agent` | none | Runs `pytest` as subprocess (`EXECUTOR_TIMEOUT` = 600 s, unbuffered); on timeout keeps the partial output so failed test names stay extractable; collects conftest DOM snapshots on failure |
| `repair_agent` | Opus 5.5 (effort high) | Diff-based repair of only the failed test functions, with DOM context. Max 3 attempts |
| `report_agent` | Sonnet 5.5 (effort medium) | Writes `generated_tests/report_<thread>.md` |

The **Supervisor** lets an LLM pick the next agent via structured output, but enforces invariants in code (`_erzwungene_route` before the LLM, `_korrigiere_route` after it):
- after `repair_agent` always `executor_agent`; after `report_agent` always `FINISH`
- `repair_agent` is replaced by `report_agent` once `MAX_REPAIRS` is reached
- `FINISH` without a report becomes `report_agent`
- after `MAX_ITERATIONS` (16) only the report is forced, then `FINISH` — every run ends with a report

### Two Implementations of the Same Pipeline

Helper functions (AST repair, retrieval, routing rules) and most prompts are kept identical across both variants — when changing one, change the other too. Known intentional differences: Variant B's single combined strategy call, per-function syntax validation in B's repair.

The executor must start pytest via `sys.executable`, never `"python"`: on Windows a bare `"python"` spawned from the venv resolves to an interpreter without `playwright`, so `conftest.py` fails to import and no test runs.

| | Variant A — LangGraph | Variant B — Anthropic SDK |
|---|---|---|
| Files | `main.py` (everything in one file) | `agent_main.py` (orchestrator + supervisor), `agent_nodes.py` (7 nodes + helpers), `agent_state.py` (state + checkpointing + central config) |
| Orchestration | `StateGraph` + conditional edges | plain `while` loop over `AGENT_MAP` |
| State | `TypedDict`, nodes return partial dicts | `@dataclass TeamState`, nodes mutate in place |
| Supervisor routing | `with_structured_output(RouteDecision, method="json_schema")` | `output_config.format` JSON schema (`ROUTE_SCHEMA`) |
| Checkpointing | in-memory `MemorySaver` | atomic JSON in `checkpoints/<thread>.json`, auto-resume, `--reset` |
| Tracing | LangSmith | Langfuse (optional, no-op fallback if not installed/configured) |
| Target config | edit `TARGET_URL` / `THREAD_ID` at bottom of `main.py` | `--url` / `--thread` CLI args |

### Key Files

| File | Purpose |
|------|---------|
| `main.py` | Variant A: all agent nodes, supervisor, LangGraph graph |
| `agent_main.py` / `agent_nodes.py` / `agent_state.py` | Variant B (see above) |
| `Indexer.py` | `PlaywrightCrawler` (live selectors/buttons/headings) + `SwaggerIndexer` (OpenAPI fields/types/validations) → ChromaDB |
| `knowledge_base.py` | Hardcoded schema/selectors/test data for the-internet.herokuapp.com login |
| `conftest.py` | Autouse fixture + `pytest_runtest_makereport` hook: on failure saves DOM HTML, JSON metadata and screenshot |
| `mcp_tools.py` / `playwright_subgraph.py` | Experimental ReAct subgraph driving a browser via an MCP server on `localhost:3001`. **Not wired into either pipeline** |

### Configuration

- Variant A: constants at the top of `main.py` (`MAX_REPAIRS`, `MAX_ITERATIONS`, `EXECUTOR_TIMEOUT`, `CHROMA_PATH`, `EMBEDDING_MODEL`, LLM instances).
- Variant B: `MAX_REPAIRS`, `MAX_ITERATIONS`, `EXECUTOR_TIMEOUT`, `MODEL_OPUS`, `MODEL_SONNET`, `MODEL_HAIKU` centralized in `agent_state.py`.
- Models: `claude-opus-5-5` (codegen, repair), `claude-sonnet-5-5` (supervisor at effort low, testdata, report), `claude-haiku-5-5` (strategy). Variant A: `MODEL_*` + LLM instances at the top of `main.py`; Variant B: `MODEL_*` in `agent_state.py`, effort per call in `agent_nodes.py`.
- 5.5-model rules: thinking is always on and counts toward `max_tokens` (set effort, don't disable thinking); forced `tool_choice` (`any`/`tool`) returns a 400 — use structured outputs; responses may start with `thinking` blocks, so read blocks by `type`; no `temperature`/`top_p`/`top_k`. Opus/Sonnet requests send `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`, via `extra_body` because the pinned SDK lacks the parameter) so a refusal reruns on a fallback model; Haiku 5.5 has no fallback.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`. Vector store: `./chroma_db`.

### Output Directories (all git-ignored)

- `generated_tests/` — `test_<thread>.py`, `report_<thread>.md`, `strategy_<thread>/` docs
- `test_snapshots/` — DOM HTML + JSON metadata from conftest (cleared before each executor run)
- `screenshots/` — failure screenshots (`fehler_*.png`)
- `checkpoints/` — Variant B JSON state per thread
- `chroma_db/` — persistent ChromaDB vector store

### Environment Variables (`.env`)

```
ANTHROPIC_API_KEY=...
# LangSmith — Variant A only
LANGSMITH_API_KEY=...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT="testing-agent-phase4"
LANGCHAIN_ENDPOINT=...
# Langfuse — Variant B only (optional)
LANGFUSE_SECRET_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_BASE_URL=...
```

## Key Design Decisions

- **Comments and variable names are in German** throughout the codebase.
- Generated tests intentionally have no try/except — `conftest.py` handles all failure diagnostics automatically.
- Repair is token-efficient: failed test names are parsed from pytest output, only those functions are extracted via AST (including decorators such as `@pytest.mark.parametrize`) and sent to the LLM with filtered pytest output + DOM snapshot, then spliced back in. If the LLM drops the decorators, the originals are kept. Falls back to full-script repair (whole script, 8192 output tokens) if no names are found; that result is only accepted if it is valid Python and keeps every `test_*` function — otherwise the original script stays. A repair attempt always counts, even if nothing could be repaired.
- Retrieval (`_lade_docs`) only returns docs whose `url` metadata matches the target host; docs without `url` (Swagger endpoints indexed before `Indexer.py` started setting it) are skipped with a hint to reindex. LLM-generated docs are capped so they cannot crowd out facts.
- The supervisor enforces `repair_agent → executor_agent` ordering in code, overriding LLM routing decisions.
- `_clean_code` validates syntax via AST, strips markdown fences, and trims preamble before saving any LLM-generated code.
- Strategy docs are fed back into ChromaDB so the testdata agent's retrieval includes them (RAG feedback loop).
- Variant B sanitizes `thread_id` (only `[A-Za-z0-9_-]`) before it is used in any file path.
- To change the target app: rebuild the knowledge base with `Indexer.py`, then set `TARGET_URL`/`THREAD_ID` in `main.py` or pass `--url`/`--thread` to `agent_main.py`. Note the initial task prompt (login-focused, with test credentials) is hardcoded in both entry points.
