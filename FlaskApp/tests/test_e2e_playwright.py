from threading import Thread

import pytest
from werkzeug.serving import make_server

from FlaskApp import app as app_module


pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Error as PlaywrightError  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402


def fake_extraction_result(document_paths):
    extractor_config = app_module.INTERFACE_METADATA_EXTRACTOR_CONFIG
    return {
        "status": "pending_review",
        "message": "Extraction completed. Review, edit, approve, or reject the extracted values before final persistence.",
        "pdf_paths": [str(path) for path in document_paths],
        "extractor_name": "interfaceMetadata",
        "extractor_config": extractor_config,
        "workflow_run_id": "e2e-run",
        "run_id": None,
        "retry_count": 0,
        "validation_result": {"is_valid": True, "issues": [], "warnings": []},
        "guardrail_result": {"passed": True, "blocked": False, "issues": []},
        "persistence_result": {},
        "extracted_data": {
            "extractor_name": "interfaceMetadata",
            "fields": {
                "Name": {
                    "value": "Workday outbound feed",
                    "data_type": "string",
                    "confidence": "high",
                    "citations": [
                        {
                            "document": "interface.pdf",
                            "page": 1,
                            "quote": "Workday outbound feed",
                        }
                    ],
                }
            },
        },
        "log_path": "FlaskApp/logs/metadata_extractor.log",
    }


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(
        app_module,
        "run_template_metadata_extractor",
        lambda document_paths, extractor_config: fake_extraction_result(document_paths),
    )
    app_module.app.config.update(TESTING=True, UPLOAD_FOLDER=tmp_path / "uploads")

    try:
        server = make_server("127.0.0.1", 0, app_module.app)
    except SystemExit:
        pytest.skip("Local socket binding is not permitted in this environment.")

    thread = Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()

    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_metadata_extraction_upload_flow_in_browser(live_server, tmp_path):
    pdf_path = tmp_path / "interface.pdf"
    second_pdf_path = tmp_path / "mapping.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    second_pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except PlaywrightError as error:
            pytest.skip(f"Playwright Chromium is not installed: {error}")

        page = browser.new_page()
        try:
            page.goto(live_server, wait_until="networkidle")
            assert "Metadata Extractor" in page.locator("body").inner_text()

            page.set_input_files('input[name="documents"]', [str(pdf_path), str(second_pdf_path)])
            assert "2 PDF files selected" in page.locator("#selected-files").inner_text()
            assert "interface.pdf" in page.locator("#selected-files").inner_text()
            assert "mapping.pdf" in page.locator("#selected-files").inner_text()
            page.get_by_label("One output per file").check()
            page.get_by_role("button", name="Continue").click()

            page.wait_for_selector("text=Review Extracted Metadata")
            body_text = page.locator("body").inner_text()
            assert "Workflow run id:" not in body_text
            assert "e2e-run" not in body_text
            assert "Guardrails passed" in body_text
            assert "mapping.pdf" in body_text
            assert page.locator(".review-sheet tbody tr").count() == 2
            assert page.get_by_role("button", name="Approve").count() == 2
            assert page.get_by_role("button", name="Reject").count() == 2
        finally:
            browser.close()
