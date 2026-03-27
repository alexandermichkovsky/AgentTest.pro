"""
knowledge_base.py — ChromaDB Knowledge Base aufbauen
=====================================================
Einmalig ausführen: python knowledge_base.py

Indexiert:
  - App-Schema (Felder, URLs, Flash-Meldungen)
  - DSGVO-konforme Testdaten-Templates (Happy Path, Negativ, Edge Cases)
  - Playwright-Selektoren für the-internet.herokuapp.com/login

Erweiterung: einfach weitere Document()-Einträge hinzufügen und
knowledge_base.py erneut ausführen — Chroma mergt automatisch.
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_knowledge_base() -> None:
    print(f"Lade Embedding-Modell: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    documents = [

        # ── App-Schema ─────────────────────────────────────────────────────────
        Document(
            page_content=(
                "Login-Formular auf the-internet.herokuapp.com/login: "
                "Felder: username (text input, label='Username'), "
                "password (password input, label='Password'). "
                "Submit-Button: role=button, name='Login'. "
                "Bekannte gültige Credentials: username='tomsmith', password='SuperSecretPassword!'. "
                "Flash-Meldungen: Element '#flash', Klasse 'flash success' oder 'flash error'."
            ),
            metadata={
                "type": "app_schema",
                "component": "login_form",
                "url": "the-internet.herokuapp.com",
            },
        ),
        Document(
            page_content=(
                "Login Fehlermeldungen und Weiterleitungen: "
                "Ungültiger Username: Flash enthält 'Your username is invalid!'. "
                "Ungültiges Passwort: Flash enthält 'Your password is invalid!'. "
                "Erfolgreicher Login: Redirect zu /secure, "
                "Flash enthält 'You logged into a secure area!'. "
                "Nach Logout: Redirect zu /login, "
                "Flash enthält 'You logged out of the secure area!'."
            ),
            metadata={
                "type": "app_schema",
                "component": "login_messages",
                "url": "the-internet.herokuapp.com",
            },
        ),
        Document(
            page_content=(
                "Secure Area Seite auf /secure: "
                "Heading: 'Secure Area' (role=heading, exact=True). "
                "Logout-Link: role=link, name='Logout'. "
                "Subheading: 'Welcome to the Secure Area. When you are done click logout below.'"
            ),
            metadata={
                "type": "app_schema",
                "component": "secure_area",
                "url": "the-internet.herokuapp.com",
            },
        ),

        # ── Playwright-Selektoren ──────────────────────────────────────────────
        Document(
            page_content=(
                "Playwright-Selektoren für the-internet.herokuapp.com/login: "
                "Username-Feld: page.get_by_label('Username') "
                "Password-Feld: page.get_by_label('Password') "
                "Login-Button: page.get_by_role('button', name='Login') "
                "Flash-Meldung: page.locator('#flash') "
                "Heading Login-Seite: page.get_by_role('heading', name='Login Page', exact=True) "
                "Heading Secure Area: page.get_by_role('heading', name='Secure Area', exact=True) "
                "Logout-Link: page.get_by_role('link', name='Logout') "
                "Wichtig: IMMER exact=True bei get_by_role('heading', ...) setzen."
            ),
            metadata={
                "type": "selectors",
                "component": "login",
                "url": "the-internet.herokuapp.com",
            },
        ),
        Document(
            page_content=(
                "Playwright Assertions für Login-Tests: "
                "Login erfolgreich: expect(page).to_have_url(re.compile('/secure')) "
                "Login fehlgeschlagen (nicht auf /secure): expect(page).not_to_have_url(re.compile('/secure')) "
                "Flash sichtbar: expect(page.locator('#flash')).to_be_visible() "
                "Flash-Text prüfen: expect(page.locator('#flash')).to_contain_text('...') "
                "Niemals: expect(heading).not_to_be_visible() für Redirect-Check verwenden, "
                "stattdessen immer not_to_have_url()."
            ),
            metadata={
                "type": "selectors",
                "component": "assertions",
                "url": "the-internet.herokuapp.com",
            },
        ),

        # ── Testdaten: Happy Path ──────────────────────────────────────────────
        Document(
            page_content=(
                "Login Testdaten Happy Path: "
                "username='tomsmith' password='SuperSecretPassword!' "
                "Erwartung: Login erfolgreich, URL wird /secure, "
                "Flash enthält 'You logged into a secure area!', "
                "Heading 'Secure Area' sichtbar."
            ),
            metadata={
                "type": "test_data",
                "category": "happy_path",
                "component": "login",
            },
        ),
        Document(
            page_content=(
                "Login Testdaten Logout-Flow: "
                "Voraussetzung: eingeloggt als tomsmith. "
                "Aktion: Logout-Link klicken. "
                "Erwartung: Redirect zu /login, "
                "Flash enthält 'You logged out of the secure area!', "
                "URL ist /login."
            ),
            metadata={
                "type": "test_data",
                "category": "happy_path",
                "component": "logout",
            },
        ),

        # ── Testdaten: Negativfälle ────────────────────────────────────────────
        Document(
            page_content=(
                "Login Testdaten Negativfälle — ungültige Credentials: "
                "Fall 1 — Falsches Passwort: username='tomsmith' password='WrongPassword123!' "
                "  Erwartung: Flash enthält 'Your password is invalid!', kein Redirect zu /secure. "
                "Fall 2 — Nicht existenter User: username='nonexistent_user_42' password='SomePass456!' "
                "  Erwartung: Flash enthält 'Your username is invalid!', kein Redirect zu /secure. "
                "Fall 3 — Beide leer: username='' password='' "
                "  Erwartung: Flash 'invalid' sichtbar, kein Redirect."
            ),
            metadata={
                "type": "test_data",
                "category": "negative",
                "component": "login",
            },
        ),

        # ── Testdaten: Edge Cases ──────────────────────────────────────────────
        Document(
            page_content=(
                "Login Testdaten Edge Cases — Sonderzeichen und Injection: "
                "Sonderzeichen im Passwort: username='test_special_chars' password='P@$$w0rd!#%&*()' "
                "SQL Injection: username='test_sqli' password=\"' OR '1'='1\" "
                "XSS Versuch: username='test_xss' password='<script>alert(1)</script>' "
                "Erwartung bei allen: Flash 'invalid' sichtbar, kein Redirect zu /secure, "
                "keine Fehlermeldung der Applikation (kein 500-Fehler)."
            ),
            metadata={
                "type": "test_data",
                "category": "edge_cases_injection",
                "component": "login",
            },
        ),
        Document(
            page_content=(
                "Login Testdaten Edge Cases — Leer- und Grenzwerte: "
                "Nur Username: username='tomsmith' password='' "
                "Nur Passwort: username='' password='SuperSecretPassword!' "
                "Sehr langer Username: username='a'*100 password='test' "
                "Sehr langes Passwort: username='test' password='a'*255 "
                "Whitespace: username='  ' password='  ' "
                "Erwartung bei allen: Flash 'invalid' sichtbar, kein Redirect zu /secure."
            ),
            metadata={
                "type": "test_data",
                "category": "edge_cases_boundary",
                "component": "login",
            },
        ),
        Document(
            page_content=(
                "Login Testdaten Edge Cases — Gross-/Kleinschreibung: "
                "Username Grossbuchstaben: username='TOMSMITH' password='SuperSecretPassword!' "
                "Passwort Kleinbuchstaben: username='tomsmith' password='supersecretpassword!' "
                "Passwort Grossbuchstaben: username='tomsmith' password='SUPERSECRETPASSWORD!' "
                "Erwartung: alle abgewiesen (Login ist case-sensitive), "
                "Flash 'invalid' sichtbar, kein Redirect zu /secure."
            ),
            metadata={
                "type": "test_data",
                "category": "edge_cases_case",
                "component": "login",
            },
        ),
    ]

    print(f"Indexiere {len(documents)} Dokumente...")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
    )

    print(f"\n✓ Knowledge Base erstellt → {CHROMA_PATH}")
    print(f"  Dokumente: {len(documents)}")

    # Smoke-Test: kurze Similarity-Search
    print("\nSmoke-Test Similarity Search:")
    results = vectorstore.similarity_search("selektoren", k=2)
    for r in results:
        print(f"  → [{r.metadata.get('type')}/{r.metadata.get('component')}] {r.page_content[:8000]}...")


if __name__ == "__main__":
    build_knowledge_base()