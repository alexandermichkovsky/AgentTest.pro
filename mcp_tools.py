from langchain_core.tools import tool
import httpx

MCP_URL = "http://localhost:3001"


def _mcp_call(method: str, params: dict) -> dict:
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    response = httpx.post(f"{MCP_URL}/mcp", json=payload, timeout=30)
    return response.json().get("result", {})


@tool
def pw_navigate(url: str) -> str:
    """Navigiert den Browser zu einer URL."""
    result = _mcp_call("browser_navigate", {"url": url})
    return f"Navigiert zu {url}: {result}"


@tool
def pw_fill(selector: str, value: str) -> str:
    """Füllt ein Eingabefeld mit einem Wert."""
    result = _mcp_call("browser_fill", {"selector": selector, "value": value})
    return f"Feld {selector} befüllt: {result}"


@tool
def pw_click(selector: str) -> str:
    """Klickt auf ein Element."""
    result = _mcp_call("browser_click", {"selector": selector})
    return f"Geklickt auf {selector}: {result}"


@tool
def pw_get_text(selector: str) -> str:
    """Liest den Text eines Elements."""
    result = _mcp_call("browser_get_text", {"selector": selector})
    return f"Text von {selector}: {result}"


@tool
def pw_screenshot(filename: str = "screenshot.png") -> str:
    """Macht einen Screenshot."""
    result = _mcp_call("browser_screenshot", {"path": filename})
    return f"Screenshot gespeichert: {filename}"


playwright_tools = [pw_navigate, pw_fill, pw_click, pw_get_text, pw_screenshot]