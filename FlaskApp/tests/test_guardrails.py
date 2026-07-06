def make_extractor(submission_module, tmp_path):
    return submission_module.DataExtractor(
        name="interfaceMetadata",
        fields={
            "Name": {"description": "Interface name", "data_type": "string"},
            "Parameters": {"description": "Runtime parameters", "data_type": "list[string]"},
        },
        db_path=str(tmp_path / "metadata.sqlite"),
    )


def valid_extraction():
    return {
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
            },
            "Parameters": {
                "value": ["batch_size=100"],
                "data_type": "list[string]",
                "confidence": "medium",
                "citations": [
                    {
                        "document": "interface.pdf",
                        "page": 2,
                        "quote": "batch_size=100",
                    }
                ],
            },
        },
    }


def test_guardrails_pass_valid_extraction(submission_module, tmp_path):
    extractor = make_extractor(submission_module, tmp_path)

    result = submission_module.metadata_guardrails.guard(
        data_extractor=extractor,
        extracted_data=valid_extraction(),
        validation_result={"is_valid": True, "issues": [], "warnings": []},
    )

    assert result["passed"] is True
    assert result["blocked"] is False
    assert result["issues"] == []


def test_guardrails_block_missing_citation_and_unexpected_field(submission_module, tmp_path):
    extractor = make_extractor(submission_module, tmp_path)
    extracted_data = valid_extraction()
    extracted_data["fields"]["Name"]["citations"] = []
    extracted_data["fields"]["Unexpected"] = {
        "value": "not allowed",
        "data_type": "string",
        "confidence": "high",
        "citations": [{"document": "interface.pdf", "quote": "not allowed"}],
    }

    result = submission_module.metadata_guardrails.guard(
        data_extractor=extractor,
        extracted_data=extracted_data,
        validation_result={"is_valid": True, "issues": [], "warnings": []},
    )

    messages = [issue["message"] for issue in result["issues"]]
    reasons = [issue["reason"] for issue in result["issues"] if issue["severity"] == "error"]
    assert result["passed"] is False
    assert result["blocked"] is True
    assert result["block_reason"]
    assert result["blocking_reasons"]
    assert "missing_citation_for_non_null_value" in reasons
    assert "unexpected_field" in reasons
    assert "This field requires every non-null value to include at least one citation." in messages
    assert "Unexpected field is not allowed by the active schema." in messages


def test_guardrails_allow_missing_citation_when_schema_marks_optional(submission_module, tmp_path):
    extractor = submission_module.DataExtractor(
        name="customMetadata",
        fields={
            "Notes": {
                "description": "Optional reviewer notes",
                "data_type": "string",
                "citation_required": False,
            }
        },
        db_path=str(tmp_path / "metadata.sqlite"),
    )
    extracted_data = {
        "extractor_name": "customMetadata",
        "fields": {
            "Notes": {
                "value": "No source citation required",
                "data_type": "string",
                "confidence": "low",
                "citations": [],
            }
        },
    }

    result = submission_module.metadata_guardrails.guard(
        data_extractor=extractor,
        extracted_data=extracted_data,
        validation_result={"is_valid": True, "issues": [], "warnings": []},
    )

    assert result["passed"] is True
    assert result["blocked"] is False


def test_persistence_is_exposed_as_tool(submission_module, tmp_path):
    extractor_config = {
        "name": "customMetadata",
        "fields": [
            {
                "name": "Contract ID",
                "description": "Identifier",
                "data_type": "string",
                "citation_required": False,
            }
        ],
    }
    extracted_data = {
        "extractor_name": "customMetadata",
        "fields": {
            "Contract ID": {
                "value": "A-123",
                "data_type": "string",
                "confidence": "high",
                "citations": [],
            }
        },
    }
    extractor = submission_module.DataExtractor(
        name="customMetadata",
        fields={
            "Contract ID": {
                "description": "Identifier",
                "data_type": "string",
                "citation_required": False,
            }
        },
        db_path=str(tmp_path / "metadata.sqlite"),
    )

    original_factory = submission_module.data_extractor_from_config
    submission_module.data_extractor_from_config = lambda config=None: extractor
    try:
        result = submission_module.save_extraction_record_tool.invoke({
            "data_extractor_config": extractor_config,
            "extracted_data": extracted_data,
            "validation_result": {"is_valid": True, "issues": [], "warnings": []},
            "source_documents": ["contract.pdf"],
        })
    finally:
        submission_module.data_extractor_from_config = original_factory

    assert submission_module.save_extraction_record_tool.name == "save_extraction_record_tool"
    assert result["run_id"]
    assert result["validation_status"] == "valid"
    assert result["storage"] == "custom_metadata_extractions"


def test_blocked_guardrail_summary_always_includes_reason(submission_module):
    summary = submission_module.summarize_guardrail_result(
        {"passed": False, "blocked": True, "issues": []}
    )

    assert summary["block_reason"]
    assert summary["blocking_reasons"] == [
        "Overall: unspecified_guardrail_failure - Guardrail result was blocked without issue details."
    ]


def test_guardrail_failures_make_validation_result_invalid(submission_module):
    validation_result = {"is_valid": True, "issues": [], "warnings": []}
    guardrail_result = {
        "passed": False,
        "blocked": True,
        "issues": [
            {
                "severity": "error",
                "field": "Name",
                "reason": "missing_citation_for_non_null_value",
                "message": "This field requires every non-null value to include at least one citation.",
            }
        ],
    }

    merged = submission_module.merge_guardrail_issues_into_validation(
        validation_result=validation_result,
        guardrail_result=guardrail_result,
    )

    assert merged["is_valid"] is False
    assert merged["issues"][0]["field"] == "Name"
    assert merged["issues"][0]["message"].startswith("Guardrail:")


def test_route_after_guardrails_retries_before_persistence(submission_module):
    retry_state = {
        "workflow_run_id": "test-run",
        "retry_count": 1,
        "max_retries": 3,
        "guardrail_result": {"passed": False, "blocked": True, "issues": []},
        "validation_result": {"is_valid": False, "issues": [], "warnings": []},
    }
    exhausted_state = {
        **retry_state,
        "retry_count": 3,
    }
    passed_state = {
        **retry_state,
        "guardrail_result": {"passed": True, "blocked": False, "issues": []},
    }

    assert submission_module.route_after_guardrails(retry_state) == "extract_metadata"
    assert submission_module.route_after_guardrails(exhausted_state) == "persist_metadata"
    assert submission_module.route_after_guardrails(passed_state) == "persist_metadata"
