from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from mcp_tools import playwright_tools

from dotenv import load_dotenv
load_dotenv() 

class PlaywrightState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str
    iterations: int
    result: Optional[str]

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=2048)
llm_with_tools = llm.bind_tools(playwright_tools)

SYSTEM_PROMPT = """Du bist ein Playwright-Test-Agent.
Führe den folgenden Test Schritt für Schritt aus.
Nutze die verfügbaren Tools: navigate, fill, click, get_text, screenshot.
Dokumentiere jeden Schritt und sein Ergebnis.
Wenn der Test abgeschlossen ist, gib eine strukturierte Zusammenfassung."""

def call_model(state: PlaywrightState) -> dict:
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {
        "messages": [response],
        "iterations": state.get("iterations", 0) + 1,
    }

def should_continue(state: PlaywrightState) -> str:
    if state.get("iterations", 0) >= 10:
        return "end"
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "end"

def extract_result(state: PlaywrightState) -> dict:
    # Letzte Nachricht als Ergebnis für den Haupt-Graph
    return {"result": state["messages"][-1].content}

pw_graph = StateGraph(PlaywrightState)
pw_graph.add_node("agent", call_model)
pw_graph.add_node("tools", ToolNode(playwright_tools))
pw_graph.add_node("extract", extract_result)
pw_graph.add_edge(START, "agent")
pw_graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": "extract"})
pw_graph.add_edge("tools", "agent")
pw_graph.add_edge("extract", END)

playwright_app = pw_graph.compile()