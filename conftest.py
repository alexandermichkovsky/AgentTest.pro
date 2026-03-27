"""
conftest.py — automatischer DOM-Snapshot + Screenshot bei fehlgeschlagenen Tests
Wird von pytest automatisch geladen — kein Import nötig.
"""

import json
import os
import pytest
from playwright.sync_api import Page


SNAPSHOT_DIR = "test_snapshots"


@pytest.fixture(autouse=True)
def capture_on_failure(page: Page, request):
    """
    Nach jedem Test: bei Fehler DOM-Snapshot + Screenshot speichern.
    Dateiname basiert auf dem Testnamen.
    """
    yield  # Test läuft

    if request.node.rep_call.failed if hasattr(request.node, "rep_call") else False:
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        os.makedirs("screenshots", exist_ok=True)

        # Sicherer Dateiname aus Testnamen
        safe_name = request.node.nodeid.replace("/", "_").replace("::", "_").replace(" ", "_")

        # DOM-Snapshot
        try:
            html_content = page.content()
            snapshot_path = f"{SNAPSHOT_DIR}/{safe_name}.html"
            with open(snapshot_path, "w", encoding="utf-8") as f:
                f.write(html_content)
        except Exception as e:
            html_content = f"DOM-Snapshot fehlgeschlagen: {e}"
            snapshot_path = None

        # Screenshot
        try:
            screenshot_path = f"screenshots/fehler_{safe_name}.png"
            page.screenshot(path=screenshot_path)
        except Exception:
            screenshot_path = None

        # Strukturierte Fehler-Metadaten als JSON
        meta = {
            "test": request.node.nodeid,
            "url": page.url,
            "title": page.title(),
            "snapshot_path": snapshot_path,
            "screenshot_path": screenshot_path,
            "html_excerpt": html_content[:3000] if html_content else None,
        }
        meta_path = f"{SNAPSHOT_DIR}/{safe_name}.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Macht das Testergebnis in der Fixture über request.node.rep_call verfügbar."""
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)