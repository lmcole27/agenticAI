from io import BytesIO

import pytest

from FlaskApp import app as app_module


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(app_module, "TEMPLATE_STORE_PATH", tmp_path / "extractor_templates.json")
    app_module.app.config.update(TESTING=True, UPLOAD_FOLDER=tmp_path / "uploads")
    return app_module.app.test_client()


def fake_extraction_result(document_paths):
    extractor_config = app_module.INTERFACE_METADATA_EXTRACTOR_CONFIG
    return {
        "status": "pending_review",
        "message": "Extraction completed. Review, edit, approve, or reject the extracted values before final persistence.",
        "pdf_paths": [str(path) for path in document_paths],
        "extractor_name": "interfaceMetadata",
        "extractor_config": extractor_config,
        "workflow_run_id": "unit-run",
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


def fake_persist_result(extracted_data, source_documents, extractor_config=None):
    return {
        "status": "valid",
        "message": "Reviewed extraction was approved and saved to SQLite.",
        "validation_result": {"is_valid": True, "issues": [], "warnings": []},
        "guardrail_result": {"passed": True, "blocked": False, "issues": []},
        "persistence_result": {"run_id": "sqlite-run", "validation_status": "valid"},
        "run_id": "sqlite-run",
    }


def fake_custom_extraction_result(document_paths, extractor_config):
    field_name = extractor_config["fields"][0]["name"]
    data_type = extractor_config["fields"][0]["data_type"]
    return {
        "status": "pending_review",
        "message": "Extraction completed. Review, edit, approve, or reject the extracted values before final persistence.",
        "pdf_paths": [str(path) for path in document_paths],
        "extractor_name": extractor_config["name"],
        "extractor_config": extractor_config,
        "workflow_run_id": "custom-run",
        "run_id": None,
        "retry_count": 0,
        "validation_result": {"is_valid": True, "issues": [], "warnings": []},
        "guardrail_result": {"passed": True, "blocked": False, "issues": []},
        "persistence_result": {},
        "extracted_data": {
            "extractor_name": extractor_config["name"],
            "fields": {
                field_name: {
                    "value": "Example custom value",
                    "data_type": data_type,
                    "confidence": "medium",
                    "citations": [],
                }
            },
        },
        "log_path": "FlaskApp/logs/metadata_extractor.log",
    }


def test_index_renders_upload_form_without_field_listing(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"Metadata Extractor" in response.data
    assert b"Extraction templates" in response.data
    assert b"Integration Metadata" in response.data
    assert b"Running extraction. This can take a minute." in response.data
    assert b'id="template-extraction-status" hidden' in response.data
    assert b'name="documents" id="documents" accept="application/pdf,.pdf" multiple' in response.data
    assert b'name="output_mode" value="combined" checked' in response.data
    assert b'name="output_mode" value="separate"' in response.data
    assert b"One output per file" in response.data
    assert b'id="selected-files" aria-live="polite" hidden' in response.data
    assert b'PDF file${documentInput.files.length === 1 ? "" : "s"} selected' in response.data
    assert b'startsWith("template:")' in response.data
    assert b"Existing extractor fields" not in response.data
    assert b"Payload Restrictions" not in response.data


def test_extract_rejects_non_pdf_upload(client):
    response = client.post(
        "/extract",
        data={
            "extractor_choice": "existing",
            "documents": (BytesIO(b"not a pdf"), "notes.txt"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"notes.txt is not a PDF file." in response.data


def test_extract_uses_integration_template_and_renders_review_screen(client, monkeypatch):
    captured = {}

    def capture_template_run(document_paths, extractor_config):
        captured["document_paths"] = document_paths
        captured["extractor_config"] = extractor_config
        return fake_extraction_result(document_paths)

    monkeypatch.setattr(app_module, "run_template_metadata_extractor", capture_template_run)

    response = client.post(
        "/extract",
        data={
            "extractor_choice": f"template:{app_module.INTEGRATION_TEMPLATE_ID}",
            "documents": [
                (BytesIO(b"%PDF-1.4\n%%EOF\n"), "interface.pdf"),
                (BytesIO(b"%PDF-1.4\n%%EOF\n"), "mapping.pdf"),
            ],
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert captured["extractor_config"] == app_module.INTERFACE_METADATA_EXTRACTOR_CONFIG
    assert [path.name for path in captured["document_paths"]] == ["interface.pdf", "mapping.pdf"]
    assert b"Review Extracted Metadata" in response.data
    assert b"One combined output" in response.data
    assert b'class="document-table review-sheet"' in response.data
    assert b"interface.pdf" in response.data
    assert b"mapping.pdf" in response.data
    assert b"<li>interface.pdf</li>" not in response.data
    assert str(captured["document_paths"][0]).encode() not in response.data
    assert b"Workflow run id:" not in response.data
    assert b"unit-run" not in response.data
    assert b"Guardrails passed" in response.data
    assert b'class="row-approve"' in response.data
    assert b'class="row-reject"' in response.data


def test_extract_separate_mode_runs_and_renders_one_row_per_document(client, monkeypatch):
    captured_groups = []

    def capture_template_run(document_paths, extractor_config):
        captured_groups.append([path.name for path in document_paths])
        return fake_extraction_result(document_paths)

    monkeypatch.setattr(app_module, "run_template_metadata_extractor", capture_template_run)

    response = client.post(
        "/extract",
        data={
            "extractor_choice": f"template:{app_module.INTEGRATION_TEMPLATE_ID}",
            "output_mode": "separate",
            "documents": [
                (BytesIO(b"%PDF-1.4\n%%EOF\n"), "interface.pdf"),
                (BytesIO(b"%PDF-1.4\n%%EOF\n"), "mapping.pdf"),
            ],
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert captured_groups == [["interface.pdf"], ["mapping.pdf"]]
    assert b"One output per file" in response.data
    assert b'name="value__0__Name"' in response.data
    assert b'name="value__1__Name"' in response.data
    assert response.data.count(b'class="document-cell"') == 2
    assert response.data.count(b'class="row-approve"') == 2
    assert response.data.count(b'class="row-reject"') == 2


def test_extract_custom_renders_schema_builder(client):
    response = client.post(
        "/extract",
        data={
            "extractor_choice": "custom",
            "documents": (BytesIO(b"%PDF-1.4\n%%EOF\n"), "custom.pdf"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert b"Define Custom Metadata" in response.data
    assert b"Run custom extraction" in response.data
    assert b"Running extraction. This can take a minute." in response.data
    assert b"Save this extraction template" in response.data
    assert b'name="template_name" required' in response.data
    assert b'name="extractor_name"' not in response.data
    assert b"customMetadata" not in response.data
    assert b"<li>custom.pdf</li>" in response.data
    assert b"Citation required" in response.data


def test_custom_extract_uses_frontend_schema_and_renders_review(client, monkeypatch):
    captured = {}

    def capture_custom_run(document_paths, extractor_config):
        captured["document_paths"] = document_paths
        captured["extractor_config"] = extractor_config
        return fake_custom_extraction_result(document_paths, extractor_config)

    monkeypatch.setattr(app_module, "run_template_metadata_extractor", capture_custom_run)

    response = client.post(
        "/custom-extract",
        data={
            "pdf_paths": "/tmp/custom.pdf",
            "template_name": "Contract Metadata",
            "field_name": ["Contract ID", "Notes"],
            "field_description": ["Identifier from the source document", "Reviewer notes"],
            "field_data_type": ["string", "string"],
            "citation_required": ["0"],
        },
    )

    assert response.status_code == 200
    assert captured["document_paths"] == ["/tmp/custom.pdf"]
    assert captured["extractor_config"]["name"] == "Contract Metadata"
    assert captured["extractor_config"]["fields"][0]["name"] == "Contract ID"
    assert captured["extractor_config"]["fields"][0]["citation_required"] is True
    assert captured["extractor_config"]["fields"][1]["citation_required"] is False
    assert b"Review Extracted Metadata" in response.data
    assert b"Contract ID" in response.data
    assert b"Citation required" in response.data
    assert b"Payload Restrictions" not in response.data


def test_custom_extract_can_save_template_for_future_reuse(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_custom_metadata_extractor", fake_custom_extraction_result)

    response = client.post(
        "/custom-extract",
        data={
            "pdf_paths": "/tmp/custom.pdf",
            "template_name": "Contract template",
            "save_template": "1",
            "field_name": ["Contract ID"],
            "field_description": ["Identifier from the source document"],
            "field_data_type": ["string"],
            "citation_required": ["0"],
        },
    )

    assert response.status_code == 200
    templates = app_module.load_extractor_templates()
    assert len(templates) == 1
    assert templates[0]["name"] == "Contract template"
    assert templates[0]["extractor_config"]["name"] == "Contract template"

    index_response = client.get("/")
    assert b"Extraction templates" in index_response.data
    assert b"Contract template" in index_response.data


def test_template_operations_are_exposed_as_tools(client):
    extractor_config = {
        "name": "contractMetadata",
        "fields": [
            {
                "name": "Contract ID",
                "description": "Identifier",
                "data_type": "string",
                "citation_required": True,
            }
        ],
    }

    template = app_module.save_extractor_template_tool.invoke({
        "extractor_config": extractor_config,
        "template_name": "Contract template",
    })
    templates = app_module.load_extractor_templates_tool.invoke({})
    found_template = app_module.find_extractor_template_tool.invoke({"template_id": template["id"]})

    assert app_module.save_extractor_template_tool.name == "save_extractor_template_tool"
    assert app_module.load_extractor_templates_tool.name == "load_extractor_templates_tool"
    assert app_module.find_extractor_template_tool.name == "find_extractor_template_tool"
    assert templates[0]["name"] == "Contract template"
    assert found_template["extractor_config"] == extractor_config


def test_extract_can_run_saved_template_from_front_page(client, monkeypatch):
    captured = {}
    extractor_config = {
        "name": "contractMetadata",
        "fields": [
            {
                "name": "Contract ID",
                "description": "Identifier",
                "data_type": "string",
                "citation_required": True,
            }
        ],
    }
    template = app_module.save_extractor_template(extractor_config, "Contract template")

    def capture_custom_run(document_paths, extractor_config):
        captured["document_paths"] = document_paths
        captured["extractor_config"] = extractor_config
        return fake_custom_extraction_result(document_paths, extractor_config)

    monkeypatch.setattr(app_module, "run_template_metadata_extractor", capture_custom_run)

    response = client.post(
        "/extract",
        data={
            "extractor_choice": f"template:{template['id']}",
            "documents": (BytesIO(b"%PDF-1.4\n%%EOF\n"), "contract.pdf"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert captured["extractor_config"] == extractor_config
    assert str(captured["document_paths"][0]).endswith("contract.pdf")
    assert b"Review Extracted Metadata" in response.data
    assert b"Contract ID" in response.data


def test_approve_review_persists_reviewed_values(client, monkeypatch):
    monkeypatch.setattr(app_module, "persist_reviewed_metadata", fake_persist_result)
    with client.session_transaction() as session:
        session["pending_review"] = fake_extraction_result(["/tmp/interface.pdf"])

    response = client.post(
        "/review/approve",
        data={
            "value__Name": "Edited interface name",
            "confidence__Name": "medium",
        },
    )

    assert response.status_code == 200
    assert b"Reviewed extraction was approved and saved to SQLite." in response.data
    assert b"SQLite run id:" in response.data
    assert b"sqlite-run" in response.data


def test_approve_review_uses_pending_custom_schema(client, monkeypatch):
    captured = {}
    extractor_config = {
        "name": "contractMetadata",
        "fields": [
            {
                "name": "Contract ID",
                "description": "Identifier",
                "data_type": "string",
                "citation_required": False,
            }
        ],
    }

    def capture_persist(extracted_data, source_documents, extractor_config=None):
        captured["extracted_data"] = extracted_data
        captured["source_documents"] = source_documents
        captured["extractor_config"] = extractor_config
        return fake_persist_result(extracted_data, source_documents, extractor_config)

    monkeypatch.setattr(app_module, "persist_reviewed_metadata", capture_persist)
    with client.session_transaction() as session:
        session["pending_review"] = fake_custom_extraction_result(["/tmp/custom.pdf"], extractor_config)

    response = client.post(
        "/review/approve",
        data={
            "value__Contract ID": "Edited contract id",
            "confidence__Contract ID": "high",
        },
    )

    assert response.status_code == 200
    assert captured["extractor_config"] == extractor_config
    assert captured["extracted_data"]["extractor_name"] == "contractMetadata"
    assert captured["extracted_data"]["fields"]["Contract ID"]["value"] == "Edited contract id"
    assert "Payload Restrictions" not in captured["extracted_data"]["fields"]


def test_approve_separate_reviews_persists_each_document(client, monkeypatch):
    persisted = []
    review_results = [
        fake_extraction_result(["/tmp/interface.pdf"]),
        fake_extraction_result(["/tmp/mapping.pdf"]),
    ]

    def capture_persist(extracted_data, source_documents, extractor_config=None):
        persisted.append({
            "name": extracted_data["fields"]["Name"]["value"],
            "source_documents": source_documents,
        })
        result = fake_persist_result(extracted_data, source_documents, extractor_config)
        result["run_id"] = f"sqlite-run-{len(persisted)}"
        result["persistence_result"]["run_id"] = result["run_id"]
        return result

    monkeypatch.setattr(app_module, "persist_reviewed_metadata", capture_persist)
    with client.session_transaction() as session:
        session["pending_review"] = app_module.combine_review_results(
            review_results,
            "separate",
        )

    response = client.post(
        "/review/approve",
        data={
            "value__0__Name": "Interface output",
            "confidence__0__Name": "high",
            "value__1__Name": "Mapping output",
            "confidence__1__Name": "medium",
        },
    )

    assert response.status_code == 200
    assert persisted == [
        {"name": "Interface output", "source_documents": ["/tmp/interface.pdf"]},
        {"name": "Mapping output", "source_documents": ["/tmp/mapping.pdf"]},
    ]
    assert b"2 reviewed extractions were approved and saved to SQLite." in response.data
    assert b"sqlite-run-1" in response.data
    assert b"sqlite-run-2" in response.data


def test_row_decisions_preserve_unreviewed_documents(client, monkeypatch):
    persisted = []
    review_results = [
        fake_extraction_result(["/tmp/interface.pdf"]),
        fake_extraction_result(["/tmp/mapping.pdf"]),
    ]

    def capture_persist(extracted_data, source_documents, extractor_config=None):
        persisted.append(source_documents)
        result = fake_persist_result(extracted_data, source_documents, extractor_config)
        result["run_id"] = "approved-interface"
        return result

    monkeypatch.setattr(app_module, "persist_reviewed_metadata", capture_persist)
    with client.session_transaction() as session:
        session["pending_review"] = app_module.combine_review_results(
            review_results,
            "separate",
        )

    approval = client.post(
        "/review/approve",
        data={
            "review_index": "0",
            "value__0__Name": "Approved interface",
            "confidence__0__Name": "high",
        },
    )

    assert approval.status_code == 200
    assert persisted == [["/tmp/interface.pdf"]]
    assert b"Row approved and saved." in approval.data
    assert b'class="row-decision approved">Approved</strong>' in approval.data
    assert approval.data.count(b'class="row-approve"') == 1

    rejection = client.post("/review/reject", data={"review_index": "1"})

    assert rejection.status_code == 200
    assert b"1 reviewed extractions were approved and saved to SQLite." in rejection.data
    assert b"1 were rejected." in rejection.data
    assert b"approved-interface" in rejection.data


def test_reject_review_does_not_persist(client):
    with client.session_transaction() as session:
        session["pending_review"] = fake_extraction_result(["/tmp/interface.pdf"])

    response = client.post("/review/reject")

    assert response.status_code == 200
    assert b"Extraction was rejected by the reviewer and was not saved." in response.data
    assert b'class="summary review-summary"' in response.data
    assert b"interface.pdf" in response.data
    assert b"<li>interface.pdf</li>" not in response.data
    assert b"/tmp/interface.pdf" not in response.data
    assert b"Local log:" not in response.data
    assert b"metadata_extractor.log" not in response.data
    assert b"SQLite run id:" not in response.data
