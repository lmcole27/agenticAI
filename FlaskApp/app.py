import importlib.util
import logging
import json
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from flask import Flask, flash, redirect, render_template, request, session, url_for
from langchain_core.tools import tool
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
WORKFLOW_MODULE_PATH = BASE_DIR / "metadata_extraction_workflow.py"
TEMPLATE_STORE_PATH = BASE_DIR / "extractor_templates.json"
ALLOWED_EXTENSIONS = {".pdf"}
logger = logging.getLogger(__name__)


INTEGRATION_TEMPLATE_ID = "integration-metadata"
INTERFACE_METADATA_EXTRACTOR_CONFIG = {
    "name": "interfaceMetadata",
    "fields": [
        {
            "name": "Name",
            "data_type": "string",
            "description": "The name of the integration interface or data flow.",
            "citation_required": True,
        },
        {
            "name": "Source Server",
            "data_type": "string",
            "description": "The server, system, or application where the interface data originates.",
            "citation_required": True,
        },
        {
            "name": "Destination Server",
            "data_type": "string",
            "description": "The server, system, or application where the interface data is sent.",
            "citation_required": True,
        },
        {
            "name": "Schedule",
            "data_type": "string",
            "description": "The timing, frequency, trigger, or recurrence pattern for when the interface runs.",
            "citation_required": True,
        },
        {
            "name": "Transaction Volume",
            "data_type": "string",
            "description": "The number of records, messages, files, or transactions processed over a stated time period.",
            "citation_required": True,
        },
        {
            "name": "Component Name(s)",
            "data_type": "list[string]",
            "description": "The software, integration, middleware, batch, API, job, service, or application components involved.",
            "citation_required": True,
        },
        {
            "name": "Parameters",
            "data_type": "list[string]",
            "description": "Configuration values, runtime options, input arguments, environment variables, or other parameters.",
            "citation_required": True,
        },
        {
            "name": "Payload Restrictions",
            "data_type": "list[string]",
            "description": "Payload constraints such as size limits, required fields, formats, allowed values, or validation rules.",
            "citation_required": True,
        },
    ],
}
INTERFACE_METADATA_FIELDS = INTERFACE_METADATA_EXTRACTOR_CONFIG["fields"]

CUSTOM_FIELD_ROWS = range(1, 7)
SUPPORTED_DATA_TYPES = ["string", "list[string]", "integer", "number", "boolean"]
OUTPUT_MODES = {"combined", "separate"}


app = Flask(__name__)
app.secret_key = "metadata-extractor-dev"
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR


@app.template_filter("filename")
def filename_filter(path):
    """Return the final file name segment from a stored local path."""
    return str(path).replace("\\", "/").rstrip("/").split("/")[-1]


def is_allowed_pdf(filename):
    """Return True when an uploaded filename has a supported PDF extension."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def save_uploaded_documents(uploaded_files):
    """Validate and save one or more raw PDF documents for the extraction workflow."""
    UPLOAD_DIR.mkdir(exist_ok=True)
    saved_paths = []

    for uploaded_file in uploaded_files:
        if not uploaded_file or not uploaded_file.filename:
            continue

        if not is_allowed_pdf(uploaded_file.filename):
            raise ValueError(f"{uploaded_file.filename} is not a PDF file.")

        safe_name = secure_filename(uploaded_file.filename)
        destination = UPLOAD_DIR / safe_name
        uploaded_file.save(destination)
        saved_paths.append(destination)

    if not saved_paths:
        raise ValueError("Upload at least one PDF document.")

    return saved_paths


def _load_extractor_templates():
    """Read saved custom extractor templates from local JSON storage."""
    if not TEMPLATE_STORE_PATH.exists():
        return []

    try:
        with TEMPLATE_STORE_PATH.open("r", encoding="utf-8") as template_file:
            data = json.load(template_file)
    except (json.JSONDecodeError, OSError):
        logger.exception("Could not read extractor template store.")
        return []

    templates = data.get("templates", []) if isinstance(data, dict) else []
    return [template for template in templates if isinstance(template, dict)]


def built_in_extractor_templates():
    """Return extractor configs bundled with the app as template choices."""
    return [
        {
            "id": INTEGRATION_TEMPLATE_ID,
            "name": "Integration Metadata",
            "extractor_config": INTERFACE_METADATA_EXTRACTOR_CONFIG,
        }
    ]


def load_available_extractor_templates():
    """Return built-in and saved extractor templates for front-page selection."""
    # Built-in templates are kept in code so a missing or edited JSON file cannot
    # remove the default integration extractor from the UI.
    return [*built_in_extractor_templates(), *load_extractor_templates()]


def _find_extractor_template(template_id):
    """Return one built-in or saved extractor template by id."""
    for template in load_available_extractor_templates():
        if template.get("id") == template_id:
            return template
    return None


def _save_extractor_template(extractor_config, template_name=None):
    """Persist a custom extractor schema for later reuse from the front page."""
    templates = _load_extractor_templates()
    display_name = (template_name or extractor_config.get("name") or "Custom template").strip()
    template = {
        "id": str(uuid4()),
        "name": display_name,
        "extractor_config": extractor_config,
    }
    TEMPLATE_STORE_PATH.parent.mkdir(exist_ok=True)
    with TEMPLATE_STORE_PATH.open("w", encoding="utf-8") as template_file:
        json.dump({"templates": [*templates, template]}, template_file, indent=2)
    return template


@tool
def load_extractor_templates_tool() -> list[dict]:
    """Load saved extraction templates from local JSON storage."""
    return _load_extractor_templates()


@tool
def find_extractor_template_tool(template_id: str) -> dict | None:
    """Find one saved extraction template by template id."""
    return _find_extractor_template(template_id)


@tool
def save_extractor_template_tool(extractor_config: dict, template_name: str | None = None) -> dict:
    """Save a custom extraction schema as a reusable local template."""
    return _save_extractor_template(extractor_config, template_name)


def load_extractor_templates():
    """Read saved custom extractor templates through the explicit template tool."""
    return load_extractor_templates_tool.invoke({})


def find_extractor_template(template_id):
    """Return one saved extractor template through the explicit template tool."""
    return find_extractor_template_tool.invoke({"template_id": template_id})


def save_extractor_template(extractor_config, template_name=None):
    """Persist a custom extractor schema through the explicit template tool."""
    return save_extractor_template_tool.invoke({
        "extractor_config": extractor_config,
        "template_name": template_name,
    })


@lru_cache(maxsize=1)
def load_submission_module():
    """Load the metadata extraction workflow module used by the Flask routes."""
    # The workflow file is not packaged as an installable module, so Flask loads it
    # directly by path and caches the import to avoid rebuilding the LangGraph on every request.
    spec = importlib.util.spec_from_file_location(
        "metadata_extraction_workflow",
        WORKFLOW_MODULE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_existing_metadata_extractor(document_paths):
    """Run uploaded PDFs through the integration extractor template."""
    return run_template_metadata_extractor(
        document_paths,
        INTERFACE_METADATA_EXTRACTOR_CONFIG,
    )


def run_custom_metadata_extractor(document_paths, extractor_config):
    """Run uploaded PDFs through a frontend-defined extraction schema."""
    return run_template_metadata_extractor(document_paths, extractor_config)


def run_template_metadata_extractor(document_paths, extractor_config):
    """Run uploaded PDFs through a selected extractor template."""
    submission_module = load_submission_module()
    return submission_module.run_metadata_review_from_frontend(
        document_paths,
        extractor_config=extractor_config,
    )


def persist_reviewed_metadata(extracted_data, source_documents, extractor_config=None):
    """Persist human-reviewed metadata through the submission module."""
    submission_module = load_submission_module()
    return submission_module.persist_reviewed_metadata(
        extracted_data=extracted_data,
        source_documents=source_documents,
        extractor_config=extractor_config,
    )


def parse_review_value(raw_value, data_type):
    """Parse edited form text into the expected field value shape."""
    raw_value = raw_value.strip()
    if not raw_value:
        return None

    if data_type.startswith("list"):
        if raw_value.startswith("["):
            try:
                parsed_value = json.loads(raw_value)
            except json.JSONDecodeError:
                parsed_value = None
            if isinstance(parsed_value, list):
                return parsed_value
        return [line.strip() for line in raw_value.splitlines() if line.strip()]

    if data_type in {"integer", "int"}:
        try:
            return int(raw_value)
        except ValueError:
            return raw_value

    if data_type in {"number", "float", "decimal"}:
        try:
            return float(raw_value)
        except ValueError:
            return raw_value

    if data_type in {"boolean", "bool"}:
        return raw_value.lower() in {"true", "1", "yes", "on"}

    return raw_value


def editable_value(field_result):
    """Format a field value for textarea editing."""
    value = field_result.get("value")
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, indent=2)
    return str(value)


def schema_fields_for_review(extraction_result):
    """Return the schema that should drive review/edit controls."""
    extractor_config = extraction_result.get("extractor_config")
    return extractor_config.get("fields", []) if extractor_config else []


def build_review_fields(extraction_result):
    """Combine schema metadata with extracted values for the review screen."""
    extracted_fields = extraction_result.get("extracted_data", {}).get("fields", {})
    review_fields = []
    for field in schema_fields_for_review(extraction_result):
        field_result = extracted_fields.get(field["name"], {})
        review_fields.append({
            **field,
            "citation_required": field.get("citation_required", True),
            "value_text": editable_value(field_result),
            "confidence": field_result.get("confidence") or "",
            "citations": field_result.get("citations", []),
        })
    return review_fields


def apply_review_edits(pending_review, form_data, row_index=None):
    """Apply edited field values and confidence choices while preserving citations."""
    edited_data = pending_review.get("extracted_data", {}).copy()
    existing_fields = pending_review.get("extracted_data", {}).get("fields", {})
    edited_fields = {}

    for field in schema_fields_for_review(pending_review):
        field_name = field["name"]
        original = existing_fields.get(field_name, {})
        value_key = f"value__{field_name}"
        confidence_key = f"confidence__{field_name}"
        if row_index is not None:
            value_key = f"value__{row_index}__{field_name}"
            confidence_key = f"confidence__{row_index}__{field_name}"
        # Reviewers can correct values and confidence, but citations stay tied to
        # the extraction evidence returned by the model.
        edited_fields[field_name] = {
            "value": parse_review_value(
                form_data.get(value_key, ""),
                field["data_type"],
            ),
            "data_type": original.get("data_type") or field["data_type"],
            "confidence": form_data.get(confidence_key) or original.get("confidence"),
            "citations": original.get("citations", []),
        }

    edited_data["extractor_name"] = pending_review.get("extractor_name", "interfaceMetadata")
    edited_data["fields"] = edited_fields
    return edited_data


def requested_output_mode(form_data):
    """Return a supported output mode, preserving combined extraction as the default."""
    output_mode = form_data.get("output_mode", "combined")
    return output_mode if output_mode in OUTPUT_MODES else "combined"


def run_document_extractions(document_paths, extractor_config, output_mode, runner):
    """Run one combined extraction or one independent extraction per document."""
    document_groups = (
        [[document_path] for document_path in document_paths]
        if output_mode == "separate"
        else [document_paths]
    )
    return [runner(group, extractor_config) for group in document_groups]


def combine_review_results(review_results, output_mode, message=None):
    """Build the pending-review shape used by single and multi-output screens."""
    if len(review_results) == 1:
        combined = {**review_results[0], "output_mode": output_mode}
        if message:
            combined["message"] = message
        return combined

    first_result = review_results[0]
    return {
        "status": "pending_review",
        "message": message or (
            f"Extraction completed for {len(review_results)} documents. "
            "Review each row before saving."
        ),
        "pdf_paths": [
            path
            for result in review_results
            for path in result.get("pdf_paths", [])
        ],
        "extractor_name": first_result.get("extractor_name"),
        "extractor_config": first_result.get("extractor_config"),
        "output_mode": output_mode,
        "reviews": review_results,
    }


def pending_review_results(pending_review):
    """Return extraction results as rows regardless of single or multi-output shape."""
    return pending_review.get("reviews") or [pending_review]


def build_review_rows(pending_review):
    """Build spreadsheet rows with one independently editable extraction per row."""
    return [
        {
            "index": index,
            "pdf_paths": result.get("pdf_paths", []),
            "fields": build_review_fields(result),
            "retry_count": result.get("retry_count"),
            "validation_result": result.get("validation_result"),
            "guardrail_result": result.get("guardrail_result"),
            "status": result.get("status", "pending_review"),
            "run_id": result.get("run_id"),
            "resolved": bool(result.get("run_id")) or result.get("status") == "rejected",
        }
        for index, result in enumerate(pending_review_results(pending_review))
    ]


def render_review(pending_review):
    """Render the spreadsheet review screen for one or more extraction outputs."""
    return render_template(
        "review.html",
        fields=schema_fields_for_review(pending_review),
        review_rows=build_review_rows(pending_review),
        extraction_result=pending_review,
    )


def requested_review_index(form_data, review_count):
    """Return a valid row index, or None for legacy whole-review submissions."""
    raw_index = form_data.get("review_index")
    if raw_index is None:
        return None
    try:
        review_index = int(raw_index)
    except (TypeError, ValueError):
        raise ValueError("The selected review row is invalid.")
    if review_index < 0 or review_index >= review_count:
        raise ValueError("The selected review row is invalid.")
    return review_index


def review_collection_status(review_results):
    """Summarize whether every row has been approved or rejected."""
    approved_count = len([result for result in review_results if result.get("run_id")])
    rejected_count = len([
        result for result in review_results
        if result.get("status") == "rejected"
    ])
    resolved = approved_count + rejected_count
    if resolved < len(review_results):
        return "pending_review", approved_count, rejected_count
    if approved_count == len(review_results):
        return "valid", approved_count, rejected_count
    if rejected_count == len(review_results):
        return "rejected", approved_count, rejected_count
    return "completed", approved_count, rejected_count


def build_extractor_config_from_form(form_data):
    """Build a validated custom extractor schema from form fields."""
    template_name = (form_data.get("template_name") or "").strip()
    if not template_name:
        raise ValueError("Enter a template name.")

    field_names = form_data.getlist("field_name")
    descriptions = form_data.getlist("field_description")
    data_types = form_data.getlist("field_data_type")
    citation_rules = set(form_data.getlist("citation_required"))
    fields = []
    seen_names = set()

    for index, raw_name in enumerate(field_names):
        # Form rows are pre-rendered placeholders; empty rows are ignored so the
        # user only needs to fill the fields they want extracted.
        field_name = raw_name.strip()
        if not field_name:
            continue

        if field_name in seen_names:
            raise ValueError(f"Field name '{field_name}' is duplicated.")
        seen_names.add(field_name)

        data_type = data_types[index] if index < len(data_types) else "string"
        if data_type not in SUPPORTED_DATA_TYPES:
            raise ValueError(f"Data type '{data_type}' is not supported.")

        description = descriptions[index].strip() if index < len(descriptions) else ""
        fields.append({
            "name": field_name,
            "description": description or field_name,
            "data_type": data_type,
            "citation_required": str(index) in citation_rules,
        })

    if not fields:
        raise ValueError("Define at least one custom extractor field.")

    return {
        "name": template_name,
        "fields": fields,
    }


@app.get("/")
def index():
    """Render the first human decision point: existing extractor or custom extractor."""
    return render_template(
        "index.html",
        templates=load_available_extractor_templates(),
    )


@app.post("/extract")
def extract():
    """Accept extractor choice and uploaded documents from the front end."""
    extractor_choice = request.form.get("extractor_choice")
    output_mode = requested_output_mode(request.form)

    if extractor_choice == "custom":
        try:
            saved_paths = save_uploaded_documents(request.files.getlist("documents"))
        except ValueError as error:
            flash(str(error))
            return redirect(url_for("index"))

        return render_template(
            "custom_placeholder.html",
            pdf_paths=[str(path) for path in saved_paths],
            output_mode=output_mode,
            data_types=SUPPORTED_DATA_TYPES,
            field_rows=CUSTOM_FIELD_ROWS,
        )

    if extractor_choice == "existing":
        extractor_choice = f"template:{INTEGRATION_TEMPLATE_ID}"

    if extractor_choice and extractor_choice.startswith("template:"):
        template_id = extractor_choice.removeprefix("template:")
        template = find_extractor_template(template_id)
        if not template:
            flash("Extraction template was not found.")
            return redirect(url_for("index"))

        try:
            saved_paths = save_uploaded_documents(request.files.getlist("documents"))
        except ValueError as error:
            flash(str(error))
            return redirect(url_for("index"))

        extractor_config = template["extractor_config"]
        try:
            extraction_results = run_document_extractions(
                saved_paths,
                extractor_config,
                output_mode,
                run_template_metadata_extractor,
            )
            extraction_result = combine_review_results(extraction_results, output_mode)
        except Exception as error:
            logger.exception("Template metadata extractor failed.")
            extraction_result = {
                "status": "error",
                "message": f"Extraction did not complete: {error}",
                "pdf_paths": [str(path) for path in saved_paths],
                "extractor_name": extractor_config["name"],
                "extractor_config": extractor_config,
            }
            return render_template(
                "result.html",
                fields=extractor_config["fields"],
                extraction_result=extraction_result,
            )

        session["pending_review"] = extraction_result
        return render_review(extraction_result)

    flash("Choose an extractor option before continuing.")
    return redirect(url_for("index"))


@app.post("/custom-extract")
def custom_extract():
    """Run extraction with a custom schema defined from the Flask front end."""
    pdf_paths = request.form.getlist("pdf_paths")
    output_mode = requested_output_mode(request.form)
    if not pdf_paths:
        flash("Upload at least one PDF document before running a custom extraction.")
        return redirect(url_for("index"))

    try:
        extractor_config = build_extractor_config_from_form(request.form)
    except ValueError as error:
        flash(str(error))
        return render_template(
            "custom_placeholder.html",
            pdf_paths=pdf_paths,
            output_mode=output_mode,
            data_types=SUPPORTED_DATA_TYPES,
            field_rows=CUSTOM_FIELD_ROWS,
        )

    if request.form.get("save_template"):
        # The simplified custom flow uses one name for both the active extractor
        # schema and the reusable saved template shown on the front page.
        save_extractor_template(
            extractor_config,
            template_name=extractor_config["name"],
        )

    try:
        extraction_results = run_document_extractions(
            pdf_paths,
            extractor_config,
            output_mode,
            run_custom_metadata_extractor,
        )
        extraction_result = combine_review_results(extraction_results, output_mode)
    except Exception as error:
        logger.exception("Custom metadata extractor failed.")
        extraction_result = {
            "status": "error",
            "message": f"Extraction did not complete: {error}",
            "pdf_paths": pdf_paths,
            "extractor_name": extractor_config["name"],
            "extractor_config": extractor_config,
        }
        return render_template(
            "result.html",
            fields=extractor_config["fields"],
            extraction_result=extraction_result,
        )

    session["pending_review"] = extraction_result
    return render_review(extraction_result)


@app.post("/review/approve")
def approve_review():
    """Approve reviewed values and save them to SQLite."""
    pending_review = session.get("pending_review")
    if not pending_review:
        flash("No extraction is waiting for review.")
        return redirect(url_for("index"))

    review_results = pending_review_results(pending_review)
    try:
        selected_index = requested_review_index(request.form, len(review_results))
    except ValueError as error:
        flash(str(error))
        return render_review(pending_review)

    updated_results = []
    for index, review_result in enumerate(review_results):
        row_selected = selected_index is None or index == selected_index
        if not row_selected or review_result.get("run_id") or review_result.get("status") == "rejected":
            updated_results.append(review_result)
            continue

        edited_data = apply_review_edits(
            review_result,
            request.form,
            row_index=index if len(review_results) > 1 else None,
        )
        persistence_result = persist_reviewed_metadata(
            extracted_data=edited_data,
            source_documents=review_result.get("pdf_paths", []),
            extractor_config=review_result.get("extractor_config"),
        )
        updated_results.append({
            **review_result,
            "extracted_data": edited_data,
            "status": persistence_result["status"],
            "message": persistence_result["message"],
            "validation_result": persistence_result.get("validation_result"),
            "guardrail_result": persistence_result.get("guardrail_result"),
            "persistence_result": persistence_result.get("persistence_result"),
            "run_id": persistence_result.get("run_id"),
        })

    collection_status, approved_count, rejected_count = review_collection_status(updated_results)
    if collection_status == "pending_review":
        result_message = "Row approved and saved. Continue reviewing the remaining documents."
    elif len(updated_results) == 1:
        result_message = updated_results[0]["message"]
    else:
        result_message = f"{approved_count} reviewed extractions were approved and saved to SQLite."
        if rejected_count:
            result_message += f" {rejected_count} were rejected."
    updated_review = combine_review_results(
        updated_results,
        pending_review.get("output_mode", "combined"),
        message=result_message,
    )
    updated_review["status"] = collection_status

    if collection_status != "pending_review":
        session.pop("pending_review", None)
        return render_template(
            "result.html",
            fields=schema_fields_for_review(updated_review),
            extraction_result=updated_review,
        )

    session["pending_review"] = updated_review
    return render_review(updated_review)


@app.post("/review/reject")
def reject_review():
    """Reject a pending extraction without saving it."""
    pending_review = session.get("pending_review")
    if not pending_review:
        flash("No extraction is waiting for review.")
        return redirect(url_for("index"))

    review_results = pending_review_results(pending_review)
    try:
        selected_index = requested_review_index(request.form, len(review_results))
    except ValueError as error:
        flash(str(error))
        return render_review(pending_review)

    rejected_results = []
    for index, result in enumerate(review_results):
        row_selected = selected_index is None or index == selected_index
        if row_selected and not result.get("run_id"):
            result = {
                **result,
                "status": "rejected",
                "message": "Extraction was rejected by the reviewer and was not saved.",
                "run_id": None,
                "persistence_result": {},
            }
        rejected_results.append(result)

    collection_status, approved_count, rejected_count = review_collection_status(rejected_results)
    if collection_status == "pending_review":
        result_message = "Row rejected. Continue reviewing the remaining documents."
    elif len(rejected_results) == 1:
        result_message = "Extraction was rejected by the reviewer and was not saved."
    elif approved_count == 0:
        result_message = f"{rejected_count} extractions were rejected and were not saved."
    else:
        result_message = f"{approved_count} reviewed extractions were approved and saved to SQLite."
        if rejected_count:
            result_message += f" {rejected_count} were rejected."
    extraction_result = combine_review_results(
        rejected_results,
        pending_review.get("output_mode", "combined"),
        message=result_message,
    )
    extraction_result["status"] = collection_status

    if collection_status == "pending_review":
        session["pending_review"] = extraction_result
        return render_review(extraction_result)

    session.pop("pending_review", None)
    return render_template(
        "result.html",
        fields=schema_fields_for_review(extraction_result),
        extraction_result=extraction_result,
    )


@app.get("/health")
def health():
    """Simple endpoint for checking whether the Flask server is running."""
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True, port=5001)
