import os
import logging
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

load_dotenv()

# Load environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")
letta_enabled = os.getenv("LETTA_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}
letta_base_url = os.getenv("LETTA_BASE_URL", "http://localhost:8283")

Letta = None
if letta_enabled:
    try:
        from letta_client import Letta
    except ImportError as error:
        raise RuntimeError(
            "LETTA_ENABLED is true, but letta-client is not installed."
        ) from error

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

logger = logging.getLogger("metadata_extractor")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = RotatingFileHandler(
        LOG_DIR / "metadata_extractor.log",
        maxBytes=1_000_000,
        backupCount=3,
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

# Define models
OPENAI_MODEL = "openai/gpt-4.1"
OPENAI_EMBEDDING_MODEL = "openai/text-embedding-3-small"
OPENAI_RESPONSES_MODEL = "gpt-4.1"
LETTA_EXTRACTION_GUIDANCE_LABEL = "extraction_guidance"
LETTA_VALIDATION_LESSONS_LABEL = "validation_lessons"
LETTA_EXTRACTION_OBSERVATIONS_LABEL = "recent_extraction_observations"

# Create client instances
client = Letta(base_url=letta_base_url) if Letta else None
openai_client = OpenAI(api_key=openai_api_key)

# Create a ChatOpenAI instance using the OpenAI API key
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_api_key)

# If you are using the Ollama model, you can use the following code to create a ChatOllama instance:
# from langchain_ollama import ChatOllama
# llm = ChatOllama(model="llama3.2")

# If you are using the cloud version of Letta, you can use the following code to create an agent:
#letta_api_key = os.getenv("LETTA_API_KEY")
#client = Letta(api_key=letta_api_key, environment="cloud")


from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command, RetryPolicy
from langchain.messages import HumanMessage
from langchain_core.tools import tool
from typing import Any, TypedDict, Literal
from datetime import datetime, timezone
import base64
import json
import sqlite3


def summarize_validation_result(validation_result):
    """Return compact validation details for local workflow logs."""
    if not validation_result:
        return None

    issues = validation_result.get("issues", [])
    warnings = validation_result.get("warnings", [])
    return {
        "is_valid": validation_result.get("is_valid"),
        "error_count": len([issue for issue in issues if issue.get("severity") == "error"]),
        "warning_count": len(warnings),
        "issues": [
            {
                "field": issue.get("field"),
                "severity": issue.get("severity"),
                "message": issue.get("message"),
            }
            for issue in issues
        ],
    }


def summarize_guardrail_result(guardrail_result):
    """Return compact guardrail details for local workflow logs and the result page."""
    if not guardrail_result:
        return None

    issues = guardrail_result.get("issues", [])
    blocking_reasons = guardrail_result.get("blocking_reasons", [])
    if guardrail_result.get("blocked") and not blocking_reasons:
        blocking_reasons = [
            format_guardrail_issue_reason(issue)
            for issue in issues
            if issue.get("severity") == "error"
        ]
    if guardrail_result.get("blocked") and not blocking_reasons:
        blocking_reasons = [
            "Overall: unspecified_guardrail_failure - Guardrail result was blocked without issue details."
        ]

    return {
        "passed": guardrail_result.get("passed"),
        "blocked": guardrail_result.get("blocked"),
        "block_reason": guardrail_result.get("block_reason") or "; ".join(blocking_reasons) or None,
        "blocking_reasons": blocking_reasons,
        "issue_count": len(issues),
        "issues": [
            {
                "field": issue.get("field"),
                "severity": issue.get("severity"),
                "reason": issue.get("reason"),
                "message": issue.get("message"),
            }
            for issue in issues
        ],
    }


def format_guardrail_issue_reason(issue):
    """Format one guardrail issue into a log-friendly blocking reason."""
    field = issue.get("field") or "Overall"
    reason = issue.get("reason") or "unspecified_guardrail_failure"
    message = issue.get("message") or "Guardrail blocked the extraction without a detailed message."
    return f"{field}: {reason} - {message}"


def summarize_extracted_data(extracted_data):
    """Return field completeness and citation counts without logging full PDF content."""
    if not extracted_data:
        return None

    if extracted_data.get("parse_error"):
        return {
            "extractor_name": extracted_data.get("extractor_name"),
            "parse_error": extracted_data.get("parse_error"),
        }

    fields = extracted_data.get("fields", {})
    field_summaries = {}
    populated_count = 0
    citation_count = 0

    for field_name, field_result in fields.items():
        value = field_result.get("value") if isinstance(field_result, dict) else None
        citations = field_result.get("citations", []) if isinstance(field_result, dict) else []
        if value is not None:
            populated_count += 1
        citation_count += len(citations)
        field_summaries[field_name] = {
            "has_value": value is not None,
            "data_type": field_result.get("data_type") if isinstance(field_result, dict) else None,
            "confidence": field_result.get("confidence") if isinstance(field_result, dict) else None,
            "citation_count": len(citations),
        }

    return {
        "extractor_name": extracted_data.get("extractor_name"),
        "field_count": len(fields),
        "populated_count": populated_count,
        "citation_count": citation_count,
        "fields": field_summaries,
    }


def log_workflow_event(event, **payload):
    """Emit one structured JSON log line for workflow debugging."""
    safe_payload = json.dumps(payload, default=str, sort_keys=True)
    logger.info("%s %s", event, safe_payload)

# SQLiteExtractionStore is the persistence layer used by the LangGraph persistence node.
# It saves one interface metadata row per extraction run and stores field-level citations separately.
# DataExtractor remains the single source of truth for the active extraction schema.




class SQLiteExtractionStore:
    """SQLite-backed storage for interface metadata rows and field-level citations."""

    def __init__(self, db_path="metadata_extractions.sqlite"):
        """Create the SQLite store used by downstream LangGraph nodes."""
        self.db_path = Path(db_path)
        self.initialize_database()

    def connect(self):
        """Open a short-lived SQLite connection for one database operation."""
        return sqlite3.connect(self.db_path)

    def initialize_database(self):
        """Create fixed interface tables plus generic tables for custom schemas."""
        with self.connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS interface_metadata (
                    run_id TEXT PRIMARY KEY,
                    extractor_name TEXT NOT NULL,
                    source_documents TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    validation_result TEXT NOT NULL,
                    name TEXT,
                    source_server TEXT,
                    destination_server TEXT,
                    schedule TEXT,
                    transaction_volume TEXT,
                    component_names TEXT,
                    parameters TEXT,
                    payload_restrictions TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS interface_metadata_citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    document TEXT,
                    page TEXT,
                    quote TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES interface_metadata(run_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS custom_metadata_extractions (
                    run_id TEXT PRIMARY KEY,
                    extractor_name TEXT NOT NULL,
                    source_documents TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    validation_result TEXT NOT NULL,
                    extracted_data TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS custom_metadata_citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    document TEXT,
                    page TEXT,
                    quote TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES custom_metadata_extractions(run_id)
                )
            """)

    def column_name_for_field(self, field_name):
        """Map DataExtractor field names to stable SQLite column names."""
        return {
            "Name": "name",
            "Source Server": "source_server",
            "Destination Server": "destination_server",
            "Schedule": "schedule",
            "Transaction Volume": "transaction_volume",
            "Component Name(s)": "component_names",
            "Parameters": "parameters",
            "Payload Restrictions": "payload_restrictions",
        }.get(field_name)

    def serialize_value(self, value):
        """Store lists/dicts as JSON text and scalar values as text; keep missing values as NULL."""
        if value is None:
            return None
        if isinstance(value, (list, dict)):
            return json.dumps(value)
        return str(value)

    def save_extraction(self, data_extractor, extracted_data, validation_result=None, source_documents=None):
        """Write one interface metadata row and separate citation rows to SQLite."""
        # Known interface fields get first-class SQLite columns; any frontend-defined
        # schema falls back to JSON storage plus searchable citation rows.
        if any(self.column_name_for_field(field_name) is None for field_name in data_extractor.keys()):
            return self.save_custom_extraction(
                data_extractor=data_extractor,
                extracted_data=extracted_data,
                validation_result=validation_result,
                source_documents=source_documents,
            )

        validation_result = validation_result or {"is_valid": None, "issues": []}
        source_documents = source_documents or []
        run_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        validation_status = "valid" if validation_result.get("is_valid") else "needs_review"
        extracted_fields = extracted_data.get("fields", {})

        metadata_values = {}
        for field_name in data_extractor.keys():
            column_name = self.column_name_for_field(field_name)
            field_result = extracted_fields.get(field_name, {})
            metadata_values[column_name] = self.serialize_value(field_result.get("value"))

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO interface_metadata (
                    run_id,
                    extractor_name,
                    source_documents,
                    validation_status,
                    validation_result,
                    name,
                    source_server,
                    destination_server,
                    schedule,
                    transaction_volume,
                    component_names,
                    parameters,
                    payload_restrictions,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    data_extractor.name,
                    json.dumps(source_documents),
                    validation_status,
                    json.dumps(validation_result),
                    metadata_values["name"],
                    metadata_values["source_server"],
                    metadata_values["destination_server"],
                    metadata_values["schedule"],
                    metadata_values["transaction_volume"],
                    metadata_values["component_names"],
                    metadata_values["parameters"],
                    metadata_values["payload_restrictions"],
                    created_at,
                ),
            )

            print("\n=== SQLITE SAVE: INTERFACE METADATA ROW BEING WRITTEN ===")
            for field_name in data_extractor.keys():
                column_name = self.column_name_for_field(field_name)
                print(f"- {field_name} ({column_name}): {metadata_values[column_name]}")

            print("\n=== SQLITE SAVE: FIELD CITATIONS BEING WRITTEN ===")
            citation_count = 0
            for field_name, field_result in extracted_fields.items():
                for citation in field_result.get("citations", []):
                    citation_count += 1
                    print(
                        f"- {field_name}: "
                        f"document={citation.get('document')}, "
                        f"page={citation.get('page')}, "
                        f"quote={citation.get('quote')}"
                    )
                    conn.execute(
                        """
                        INSERT INTO interface_metadata_citations
                        (run_id, field_name, document, page, quote, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            field_name,
                            citation.get("document"),
                            None if citation.get("page") is None else str(citation.get("page")),
                            citation.get("quote"),
                            created_at,
                        ),
                    )

        print(
            f"Saved interface metadata run {run_id} "
            f"for {data_extractor.name}: "
            f"status={validation_status}, metadata_fields={len(data_extractor)}, citations={citation_count}, db={self.db_path}"
        )

        return {"run_id": run_id, "validation_status": validation_status}

    def save_custom_extraction(self, data_extractor, extracted_data, validation_result=None, source_documents=None):
        """Persist custom extractor output as JSON plus searchable citation rows."""
        validation_result = validation_result or {"is_valid": None, "issues": []}
        source_documents = source_documents or []
        run_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        validation_status = "valid" if validation_result.get("is_valid") else "needs_review"
        extracted_fields = extracted_data.get("fields", {})

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO custom_metadata_extractions (
                    run_id,
                    extractor_name,
                    source_documents,
                    validation_status,
                    validation_result,
                    extracted_data,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    data_extractor.name,
                    json.dumps(source_documents),
                    validation_status,
                    json.dumps(validation_result),
                    json.dumps(extracted_data),
                    created_at,
                ),
            )

            citation_count = 0
            for field_name, field_result in extracted_fields.items():
                for citation in field_result.get("citations", []):
                    citation_count += 1
                    conn.execute(
                        """
                        INSERT INTO custom_metadata_citations
                        (run_id, field_name, document, page, quote, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            field_name,
                            citation.get("document"),
                            None if citation.get("page") is None else str(citation.get("page")),
                            citation.get("quote"),
                            created_at,
                        ),
                    )

        print(
            f"Saved custom metadata run {run_id} "
            f"for {data_extractor.name}: "
            f"status={validation_status}, metadata_fields={len(data_extractor)}, citations={citation_count}, db={self.db_path}"
        )

        return {"run_id": run_id, "validation_status": validation_status, "storage": "custom_metadata_extractions"}

# DataExtractor is the schema object carried through LangGraph state.
# The extraction node uses it to tell the LLM what fields to return,
# the validation node uses it to verify completeness and types,
# and the persistence node uses its store reference to save results.

class DataExtractor(dict):
    """Extraction schema plus light storage delegation for one metadata target."""

    def __init__(self, name, fields, store=None, db_path="metadata_extractions.sqlite"):
        """Initialize a named extraction schema and attach a persistence store."""
        super().__init__(fields)
        self.name = name
        self.store = store or SQLiteExtractionStore(db_path=db_path)

    def add_field(self, field_name, description, data_type, citation_required=True):
        """Add a new field to the active extraction schema."""
        self[field_name] = {
            "description": description,
            "data_type": data_type,
            "citation_required": citation_required,
        }

    def save_extraction(self, extracted_data, validation_result=None, source_documents=None):
        """Delegate persistence to the SQLite store after validation completes."""
        return self.store.save_extraction(
            data_extractor=self,
            extracted_data=extracted_data,
            validation_result=validation_result,
            source_documents=source_documents,
        )

    def field_definitions(self):
        """Format schema fields for the LLM prompt used by the extraction node."""
        return "\n".join(
            (
                f"- {field_name}: {metadata['description']} "
                f"(type: {metadata['data_type']}; "
                f"citation: {'required' if metadata.get('citation_required', True) else 'optional'})"
            )
            for field_name, metadata in self.items()
        )

    def extract(self, text):
        """Small text-only extraction helper; the LangGraph PDF flow uses ExtractionAgent instead."""
        prompt = f"""
Extract {self.name} from the text below.

Return one JSON object with exactly these fields:
{self.field_definitions()}

Text:
{text}
"""
        response = llm.invoke(prompt)
        return response.content

# Concrete extractor schema for the initial integration-metadata use case.
# This object is supplied as state["data_extractor"] when the LangGraph runs.
interfaceMetadata = DataExtractor(
    name="interfaceMetadata",
    fields={
        "Name": {
            "description": "The name of the integration interface or data flow.",
            "data_type": "string",
        },
        "Source Server": {
            "description": "The server, system, or application where the interface data originates.",
            "data_type": "string",
        },
        "Destination Server": {
            "description": "The server, system, or application where the interface data is sent.",
            "data_type": "string",
        },
        "Schedule": {
            "description": "The timing, frequency, trigger, or recurrence pattern for when the interface runs.",
            "data_type": "string",
        },
        "Transaction Volume": {
            "description": "The expected or documented number of records, messages, files, or transactions processed by the interface over a stated time period.",
            "data_type": "string",
        },
        "Component Name(s)": {
            "description": "The named software, integration, middleware, batch, API, job, service, or application components involved in the interface.",
            "data_type": "list[string]",
        },
        "Parameters": {
            "description": "Configuration values, runtime options, input arguments, environment variables, or other parameters used by the interface.",
            "data_type": "list[string]",
        },
        "Payload Restrictions": {
            "description": "Constraints on the payload such as size limits, required fields, format rules, allowed values, prohibited values, encoding, or validation restrictions.",
            "data_type": "list[string]",
        },
    },
)


def normalize_extractor_config(extractor_config):
    """Return a session/API safe extractor config or None for the built-in schema."""
    if not extractor_config:
        return None

    # Configs are stored in Flask sessions and JSON files, so normalize them to
    # primitive values before converting back into a DataExtractor object.
    extractor_name = (extractor_config.get("name") or "customMetadata").strip()
    fields = []
    for field in extractor_config.get("fields", []):
        field_name = (field.get("name") or "").strip()
        description = (field.get("description") or "").strip()
        data_type = (field.get("data_type") or "string").strip()
        if not field_name:
            continue
        fields.append({
            "name": field_name,
            "description": description or field_name,
            "data_type": data_type,
            "citation_required": bool(field.get("citation_required", True)),
        })

    if not fields:
        raise ValueError("Custom extractor must define at least one field.")

    return {
        "name": extractor_name or "customMetadata",
        "fields": fields,
    }


def data_extractor_from_config(extractor_config=None):
    """Build a DataExtractor from a frontend schema config, or return the default one."""
    normalized_config = normalize_extractor_config(extractor_config)
    if not normalized_config:
        return interfaceMetadata

    return DataExtractor(
        name=normalized_config["name"],
        fields={
            field["name"]: {
                "description": field["description"],
                "data_type": field["data_type"],
                "citation_required": field["citation_required"],
            }
            for field in normalized_config["fields"]
        },
    )


def extractor_config_from_data_extractor(data_extractor):
    """Convert an active DataExtractor into a plain config suitable for tool input."""
    return {
        "name": data_extractor.name,
        "fields": [
            {
                "name": field_name,
                "description": metadata.get("description", field_name),
                "data_type": metadata.get("data_type", "string"),
                "citation_required": metadata.get("citation_required", True),
            }
            for field_name, metadata in data_extractor.items()
        ],
    }


INTERFACE_METADATA_EXTRACTOR_CONFIG = extractor_config_from_data_extractor(interfaceMetadata)

# DataValidation Agent
# This node receives state["extracted_data"] from the extraction node and checks it against
# state["data_extractor"] and the cited source evidence.


class DataValidation:
    """Validation logic for the LangGraph step between extraction and persistence."""

    def validate_type(self, value, expected_type):
        """Check whether an extracted value matches the expected schema data type."""
        if value is None:
            return True

        expected_type = expected_type.lower()
        if expected_type in ["string", "str", "text"]:
            return isinstance(value, str)
        if expected_type in ["integer", "int"]:
            return isinstance(value, int) and not isinstance(value, bool)
        if expected_type in ["number", "float", "decimal"]:
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected_type in ["boolean", "bool"]:
            return isinstance(value, bool)
        return True

    def validate(self, data_extractor, extracted_data):
        """Return errors/warnings before the graph allows the result to be persisted."""
        issues = []
        warnings = []
        extracted_fields = extracted_data.get("fields", {})

        if extracted_data.get("extractor_name") != data_extractor.name:
            issues.append({
                "severity": "error",
                "field": None,
                "message": "Extractor name does not match the DataExtractor instance.",
            })
        for field_name, metadata in data_extractor.items():
            field_result = extracted_fields.get(field_name)
            if field_result is None:
                issues.append({
                    "severity": "error",
                    "field": field_name,
                    "message": "Required field is missing from extracted data.",
                })
                continue

            value = field_result.get("value")
            citations = field_result.get("citations", [])
            expected_type = metadata["data_type"]
            citation_required = metadata.get("citation_required", True)

            if value is None:
                issues.append({
                    "severity": "error",
                    "field": field_name,
                    "message": "Required field has no extracted value.",
                })

            if not self.validate_type(value, expected_type):
                issues.append({
                    "severity": "error",
                    "field": field_name,
                    "message": f"Value does not match expected data type: {expected_type}.",
                })

            if citation_required and value is not None and not citations:
                issues.append({
                    "severity": "error",
                    "field": field_name,
                    "message": "Extracted value does not include a source citation.",
                })

            for citation in citations:
                if not citation.get("document") or not citation.get("quote"):
                    issues.append({
                        "severity": "error",
                        "field": field_name,
                        "message": "Citation must include at least document and quote.",
                    })
        unexpected_fields = set(extracted_fields) - set(data_extractor)
        for field_name in sorted(unexpected_fields):
            warnings.append({
                "severity": "warning",
                "field": field_name,
                "message": "Extracted field is not defined in the DataExtractor schema.",
            })

        return {
            "is_valid": not any(issue["severity"] == "error" for issue in issues),
            "issues": issues,
            "warnings": warnings,
        }


# Shared validator instance used by the LangGraph node wrapper below.
data_validation = DataValidation()


def validate_extracted_metadata(state):
    """LangGraph node: validate extracted data and write failed checks to Letta memory."""
    log_workflow_event(
        "node.validate.start",
        workflow_run_id=state.get("workflow_run_id"),
        retry_count=state.get("retry_count", 0),
    )
    validation_result = data_validation.validate(
        data_extractor=state["data_extractor"],
        extracted_data=state["extracted_data"],
    )
    write_validation_lessons_to_letta(
        extraction_agent=state.get("extraction_agent", ExtractionAgent),
        data_extractor=state["data_extractor"],
        validation_result=validation_result,
    )

    log_workflow_event(
        "node.validate.complete",
        workflow_run_id=state.get("workflow_run_id"),
        retry_count=state.get("retry_count", 0),
        validation_result=summarize_validation_result(validation_result),
    )
    return {"validation_result": validation_result}


# Active guardrails
# This node is the final safety gate before persistence. It turns structural,
# citation, and schema failures into blocking issues so bad extraction output is
# retried or saved as needs_review rather than marked valid.


class MetadataGuardrails:
    """Plain-Python output guardrails for the metadata extraction workflow."""

    allowed_confidence_values = {"high", "medium", "low", None}

    def issue(self, severity, field, reason, message):
        """Create a guardrail issue with a mandatory machine-readable reason."""
        return {
            "severity": severity,
            "field": field,
            "reason": reason,
            "message": message,
        }

    def guard(self, data_extractor, extracted_data, validation_result=None):
        """Block malformed, unsupported, or weakly cited extraction output before persistence."""
        issues = []
        validation_result = validation_result or {"is_valid": None, "issues": [], "warnings": []}

        if validation_result.get("is_valid") is False:
            issues.append(self.issue(
                severity="error",
                field=None,
                reason="validation_failed",
                message="Validation failed; persistence must not mark this extraction as valid.",
            ))

        if not isinstance(extracted_data, dict):
            issues.append(self.issue(
                severity="error",
                field=None,
                reason="output_not_object",
                message="Extraction output is not a JSON object.",
            ))
            return self.result(issues)

        if extracted_data.get("parse_error"):
            issues.append(self.issue(
                severity="error",
                field=None,
                reason="invalid_json",
                message="Extraction output could not be parsed as valid JSON.",
            ))

        if extracted_data.get("extractor_name") != data_extractor.name:
            issues.append(self.issue(
                severity="error",
                field=None,
                reason="extractor_name_mismatch",
                message="Extractor name does not match the expected schema.",
            ))

        extracted_fields = extracted_data.get("fields")
        if not isinstance(extracted_fields, dict):
            issues.append(self.issue(
                severity="error",
                field=None,
                reason="fields_not_object",
                message="Extraction output must include a fields object.",
            ))
            return self.result(issues)

        expected_fields = set(data_extractor.keys())
        returned_fields = set(extracted_fields.keys())

        for field_name in sorted(expected_fields - returned_fields):
            issues.append(self.issue(
                severity="error",
                field=field_name,
                reason="missing_required_field",
                message="Required schema field is missing.",
            ))

        for field_name in sorted(returned_fields - expected_fields):
            issues.append(self.issue(
                severity="error",
                field=field_name,
                reason="unexpected_field",
                message="Unexpected field is not allowed by the active schema.",
            ))

        for field_name in data_extractor.keys():
            field_result = extracted_fields.get(field_name)
            if field_result is None:
                continue
            if not isinstance(field_result, dict):
                issues.append(self.issue(
                    severity="error",
                    field=field_name,
                    reason="field_result_not_object",
                    message="Field result must be an object.",
                ))
                continue

            value = field_result.get("value")
            confidence = field_result.get("confidence")
            citations = field_result.get("citations", [])
            citation_required = data_extractor[field_name].get("citation_required", True)

            if confidence not in self.allowed_confidence_values:
                issues.append(self.issue(
                    severity="error",
                    field=field_name,
                    reason="invalid_confidence",
                    message="Confidence must be high, medium, low, or null.",
                ))

            if citations is None:
                citations = []
            if not isinstance(citations, list):
                issues.append(self.issue(
                    severity="error",
                    field=field_name,
                    reason="citations_not_list",
                    message="Citations must be a list.",
                ))
                continue

            if citation_required and value is not None and not citations:
                issues.append(self.issue(
                    severity="error",
                    field=field_name,
                    reason="missing_citation_for_non_null_value",
                    message="This field requires every non-null value to include at least one citation.",
                ))

            if value is None and citations:
                issues.append(self.issue(
                    severity="warning",
                    field=field_name,
                    reason="citation_on_null_value",
                    message="Null values should not include citations.",
                ))

            for citation in citations:
                if not isinstance(citation, dict):
                    issues.append(self.issue(
                        severity="error",
                        field=field_name,
                        reason="citation_not_object",
                        message="Each citation must be an object.",
                    ))
                    continue
                if not citation.get("document"):
                    issues.append(self.issue(
                        severity="error",
                        field=field_name,
                        reason="citation_missing_document",
                        message="Citation must include the source document.",
                    ))
                if not citation.get("quote"):
                    issues.append(self.issue(
                        severity="error",
                        field=field_name,
                        reason="citation_missing_quote",
                        message="Citation must include a supporting quote.",
                    ))

        return self.result(issues)

    def result(self, issues):
        """Return the normalized guardrail decision."""
        blocking_issues = [issue for issue in issues if issue.get("severity") == "error"]
        blocking_reasons = [
            self.format_blocking_reason(issue)
            for issue in blocking_issues
        ]
        return {
            "passed": not blocking_issues,
            "blocked": bool(blocking_issues),
            "block_reason": "; ".join(blocking_reasons) if blocking_reasons else None,
            "blocking_reasons": blocking_reasons,
            "issues": issues,
        }

    def format_blocking_reason(self, issue):
        """Format one blocking issue into a log-friendly reason string."""
        return format_guardrail_issue_reason(issue)


metadata_guardrails = MetadataGuardrails()


def merge_guardrail_issues_into_validation(validation_result, guardrail_result):
    """Ensure failed guardrails make final persistence status needs_review."""
    validation_result = validation_result or {"is_valid": None, "issues": [], "warnings": []}
    merged_issues = list(validation_result.get("issues", []))
    merged_warnings = list(validation_result.get("warnings", []))

    for issue in guardrail_result.get("issues", []):
        target = merged_issues if issue.get("severity") == "error" else merged_warnings
        target.append({
            "severity": issue.get("severity", "error"),
            "field": issue.get("field"),
            "message": f"Guardrail: {issue.get('message')}",
        })

    return {
        "is_valid": validation_result.get("is_valid") and guardrail_result.get("passed"),
        "issues": merged_issues,
        "warnings": merged_warnings,
    }


def guard_extracted_metadata(state):
    """LangGraph node: block unsafe extraction output before persistence."""
    log_workflow_event(
        "node.guard.start",
        workflow_run_id=state.get("workflow_run_id"),
        retry_count=state.get("retry_count", 0),
        validation_result=summarize_validation_result(state.get("validation_result")),
    )
    guardrail_result = metadata_guardrails.guard(
        data_extractor=state["data_extractor"],
        extracted_data=state["extracted_data"],
        validation_result=state.get("validation_result"),
    )
    guarded_validation_result = merge_guardrail_issues_into_validation(
        validation_result=state.get("validation_result"),
        guardrail_result=guardrail_result,
    )

    log_workflow_event(
        "node.guard.complete",
        workflow_run_id=state.get("workflow_run_id"),
        retry_count=state.get("retry_count", 0),
        guardrail_result=summarize_guardrail_result(guardrail_result),
    )
    return {
        "guardrail_result": guardrail_result,
        "validation_result": guarded_validation_result,
    }


# DataPersistence Agent
# This final graph node receives extracted_data and validation_result, then saves the run
# through the SQLiteExtractionStore attached to state["data_extractor"].


@tool
def save_extraction_record_tool(
    data_extractor_config: dict,
    extracted_data: dict,
    validation_result: dict | None = None,
    source_documents: list[str] | None = None,
) -> dict:
    """Save one reviewed or completed metadata extraction record to SQLite."""
    data_extractor = data_extractor_from_config(data_extractor_config)
    return data_extractor.save_extraction(
        extracted_data=extracted_data,
        validation_result=validation_result,
        source_documents=source_documents,
    )


class DataPersistence:
    """Persistence logic for saving completed LangGraph extraction runs."""

    def persist(self, data_extractor, extracted_data, validation_result=None, source_documents=None):
        """Store one extraction result plus validation metadata through a persistence tool."""
        return save_extraction_record_tool.invoke({
            "data_extractor_config": extractor_config_from_data_extractor(data_extractor),
            "extracted_data": extracted_data,
            "validation_result": validation_result,
            "source_documents": source_documents,
        })


# Shared persistence instance used by the LangGraph node wrapper below.
data_persistence = DataPersistence()


def persist_extracted_metadata(state):
    """LangGraph node: add persistence_result to state after writing to SQLite."""
    log_workflow_event(
        "node.persist.start",
        workflow_run_id=state.get("workflow_run_id"),
        retry_count=state.get("retry_count", 0),
        validation_result=summarize_validation_result(state.get("validation_result")),
    )
    persistence_result = data_persistence.persist(
        data_extractor=state["data_extractor"],
        extracted_data=state["extracted_data"],
        validation_result=state.get("validation_result"),
        source_documents=state.get("pdf_paths"),
    )

    log_workflow_event(
        "node.persist.complete",
        workflow_run_id=state.get("workflow_run_id"),
        sqlite_run_id=persistence_result.get("run_id"),
        validation_status=persistence_result.get("validation_status"),
    )
    return {"persistence_result": persistence_result}


# Extraction Agent
# This is the first active node in the LangGraph. The Letta agent stores the extraction role/rules,
# while the helper functions send raw PDF bytes and the DataExtractor schema to OpenAI Responses API.



LETTA_EXTRACTION_AGENT_NAME = "metadata-extraction-agent"
LETTA_INITIAL_MEMORY_BLOCKS = [
    {
        "label": "persona",
        "description": "Agent role",
        "value": "You extract structured metadata from source documents and provide citations for every non-null value.",
    },
    {
        "label": "extraction_rules",
        "description": "Extraction constraints",
        "value": "Do not guess. Return valid JSON only. Every non-null extracted value must include the source PDF filename, page number when available, and a short supporting quote.",
    },
    {
        "label": LETTA_EXTRACTION_GUIDANCE_LABEL,
        "description": "Persistent guidance learned across metadata extraction runs",
        "value": "Use validation feedback from prior runs to avoid repeating extraction mistakes.",
    },
    {
        "label": LETTA_VALIDATION_LESSONS_LABEL,
        "description": "Validation failures and corrections learned across runs",
        "value": "No validation lessons have been recorded yet.",
    },
    {
        "label": LETTA_EXTRACTION_OBSERVATIONS_LABEL,
        "description": "Short notes about recent extraction outcomes",
        "value": "No extraction observations have been recorded yet.",
    },
]


def get_or_create_extraction_agent():
    """Reuse the named Letta extraction agent so memory persists across workflow runs."""
    if client is None:
        return SimpleNamespace(id="openai-only")

    try:
        existing_agents = list(client.agents.list(name=LETTA_EXTRACTION_AGENT_NAME, limit=10))
    except Exception as error:
        raise RuntimeError(
            f"Could not connect to Letta at {letta_base_url}. "
            "Check LETTA_BASE_URL and the Letta service, or disable Letta by "
            "unsetting LETTA_ENABLED."
        ) from error

    if existing_agents:
        return existing_agents[0]

    try:
        return client.agents.create(
            name=LETTA_EXTRACTION_AGENT_NAME,
            model=OPENAI_MODEL,
            embedding_config={
                "embedding_model": OPENAI_EMBEDDING_MODEL,
                "embedding_endpoint_type": "openai",
                "embedding_endpoint": "https://api.openai.com/v1",
                "embedding_dim": 1536,
                "temperature": 0.0,
            },
            context_window_limit=16000,
            memory_blocks=LETTA_INITIAL_MEMORY_BLOCKS,
        )
    except Exception as error:
        raise RuntimeError(
            "Connected to Letta, but could not create the extraction agent. "
            "Check the Letta container logs and OpenAI/Letta environment settings."
        ) from error


# Standalone Letta agent identity and persistent memory container for the extraction stage.
# It is created lazily so importing this module for tests does not require a running Letta service.
ExtractionAgent = None


def get_default_extraction_agent():
    """Return the shared Letta extraction agent, creating it on first workflow use."""
    global ExtractionAgent
    if ExtractionAgent is None:
        ExtractionAgent = get_or_create_extraction_agent()
    return ExtractionAgent


def get_letta_agent_blocks(extraction_agent):
    """Return memory blocks attached to the Letta extraction agent."""
    if client is None or extraction_agent is None:
        return []

    return list(client.agents.blocks.list(agent_id=extraction_agent.id, limit=100))


def get_letta_block_by_label(extraction_agent, label):
    """Find one Letta memory block by label on the extraction agent."""
    for block in get_letta_agent_blocks(extraction_agent):
        if getattr(block, "label", None) == label:
            return block
    return None


def ensure_letta_memory_block(extraction_agent, label, description, initial_value):
    """Create and attach a Letta memory block if the extraction agent does not already have it."""
    if client is None or extraction_agent is None:
        return None

    existing_block = get_letta_block_by_label(extraction_agent, label)
    if existing_block:
        return existing_block

    created_block = client.blocks.create(
        label=label,
        description=description,
        value=initial_value,
    )
    client.agents.blocks.attach(created_block.id, agent_id=extraction_agent.id)
    return created_block


def append_to_letta_memory_block(extraction_agent, label, description, entry, max_chars=6000):
    """Append a concise memory entry to a Letta block while keeping the block bounded."""
    if client is None or extraction_agent is None:
        return

    try:
        block = ensure_letta_memory_block(
            extraction_agent=extraction_agent,
            label=label,
            description=description,
            initial_value="",
        )
        current_value = getattr(block, "value", "") or ""
        updated_value = f"{current_value}\n\n{entry}".strip()
        if len(updated_value) > max_chars:
            # Keep the most recent lessons and observations so memory remains useful
            # without allowing old runs to consume the prompt context window.
            updated_value = updated_value[-max_chars:]

        client.blocks.update(block.id, value=updated_value)
    except Exception as error:
        print(f"Letta memory write skipped for {label}: {error}")


def read_letta_extraction_memory(extraction_agent):
    """Read persistent Letta guidance that should influence the next extraction prompt."""
    if client is None or extraction_agent is None:
        return ""

    # Only workflow-learning blocks are injected into the OpenAI prompt. Persona
    # and extraction rules remain attached to the Letta agent but are not repeated here.
    memory_labels = [
        LETTA_EXTRACTION_GUIDANCE_LABEL,
        LETTA_VALIDATION_LESSONS_LABEL,
        LETTA_EXTRACTION_OBSERVATIONS_LABEL,
    ]
    memory_sections = []

    try:
        for memory_block in LETTA_INITIAL_MEMORY_BLOCKS:
            if memory_block["label"] in memory_labels:
                ensure_letta_memory_block(
                    extraction_agent=extraction_agent,
                    label=memory_block["label"],
                    description=memory_block["description"],
                    initial_value=memory_block["value"],
                )
        blocks = get_letta_agent_blocks(extraction_agent)
    except Exception as error:
        print(f"Letta memory read skipped: {error}")
        return ""

    for block in blocks:
        label = getattr(block, "label", None)
        value = getattr(block, "value", None)
        if label in memory_labels and value:
            memory_sections.append(f"{label}:\n{value}")

    if not memory_sections:
        return ""

    return "\n\n".join(memory_sections)


def write_extraction_observation_to_letta(extraction_agent, data_extractor, extracted_data):
    """Save a short note about what the extraction returned so future runs have context."""
    if extracted_data.get("parse_error"):
        observation = f"{datetime.now(timezone.utc).isoformat()} - {data_extractor.name}: LLM returned invalid JSON."
    else:
        extracted_fields = extracted_data.get("fields", {})
        missing_fields = [
            field_name
            for field_name in data_extractor.keys()
            if not extracted_fields.get(field_name, {}).get("value")
        ]
        populated_count = len(data_extractor) - len(missing_fields)
        observation = (
            f"{datetime.now(timezone.utc).isoformat()} - {data_extractor.name}: "
            f"{populated_count}/{len(data_extractor)} fields populated. "
            f"Missing or null fields: {', '.join(missing_fields) if missing_fields else 'none'}."
        )

    append_to_letta_memory_block(
        extraction_agent=extraction_agent,
        label=LETTA_EXTRACTION_OBSERVATIONS_LABEL,
        description="Short notes about recent extraction outcomes",
        entry=observation,
    )


def write_validation_lessons_to_letta(extraction_agent, data_extractor, validation_result):
    """Persist validation failures as Letta lessons for future extraction attempts."""
    if validation_result.get("is_valid"):
        return

    issues = validation_result.get("issues", [])
    if not issues:
        return

    lesson_lines = [
        f"{datetime.now(timezone.utc).isoformat()} - {data_extractor.name}: validation failed.",
    ]
    lesson_lines.extend(
        f"- {issue.get('field') or 'Overall'}: {issue.get('message')}"
        for issue in issues
    )

    append_to_letta_memory_block(
        extraction_agent=extraction_agent,
        label=LETTA_VALIDATION_LESSONS_LABEL,
        description="Validation failures and corrections learned across runs",
        entry="\n".join(lesson_lines),
    )


def encode_pdf_input(pdf_path):
    """Convert one local PDF path into the OpenAI Responses API input_file format."""
    pdf_path = Path(pdf_path)
    # Responses API accepts inline file data for this workflow, which avoids a
    # separate upload lifecycle for temporary Flask uploads.
    pdf_base64 = base64.b64encode(pdf_path.read_bytes()).decode("utf-8")

    return {
        "type": "input_file",
        "filename": pdf_path.name,
        "file_data": f"data:application/pdf;base64,{pdf_base64}",
    }


def extraction_instructions(
    data_extractor,
    extraction_agent,
    validation_result=None,
    guardrail_result=None,
    letta_memory="",
):
    """Build the LLM instruction block from schema, Letta memory, and retry feedback."""
    retry_feedback = ""
    if validation_result and validation_result.get("issues"):
        retry_feedback = "\nPrevious validation failed. Correct these issues on this retry:\n"
        retry_feedback += "\n".join(
            f"- {issue.get('field') or 'Overall'}: {issue['message']}"
            for issue in validation_result["issues"]
        )

    guardrail_feedback = ""
    if guardrail_result and guardrail_result.get("issues"):
        guardrail_feedback = "\nPrevious guardrail checks failed. Correct these issues before returning JSON:\n"
        guardrail_feedback += "\n".join(
            f"- {issue.get('field') or 'Overall'}: {issue['message']}"
            for issue in guardrail_result["issues"]
        )

    memory_guidance = ""
    if letta_memory:
        memory_guidance = f"""
Persistent Letta memory from prior extraction and validation runs:
{letta_memory}

Use this memory as guidance, but do not let memory override the attached PDF evidence.
"""

    agent_context = ""
    if client is not None and extraction_agent is not None:
        agent_context = f"You are acting as Letta agent {extraction_agent.id}.\n\n"

    return f"""
{agent_context}Read the attached raw PDF document or documents and extract values for this metadata schema:

{data_extractor.field_definitions()}
{memory_guidance}

Rules:
- Return only valid JSON.
- Do not guess. If a value is not supported by the attached PDFs, use null.
- Include citations for every non-null value where the schema says citation is required.
- Citations are optional only for fields explicitly marked citation optional in the schema.
- Citations must identify the source PDF filename, page number when available, and a short supporting quote copied from the document.
- The next agent node will use this JSON as its input, so keep the structure exact.
{retry_feedback}
{guardrail_feedback}

Return this JSON shape:
{{
  "extractor_name": "{data_extractor.name}",
  "fields": {{
    "Field Name": {{
      "value": "extracted value or null",
      "data_type": "expected data type",
      "confidence": "high | medium | low",
      "citations": [
        {{
          "document": "source PDF filename",
          "page": 1,
          "quote": "short supporting quote"
        }}
      ]
    }}
  }}
}}
"""


def run_extraction_agent(
    data_extractor,
    pdf_paths,
    extraction_agent=None,
    validation_result=None,
    guardrail_result=None,
):
    """Run the extraction stage: PDF inputs plus schema in, extracted JSON with citations out."""
    if isinstance(pdf_paths, (str, Path)):
        pdf_paths = [pdf_paths]
    extraction_agent = extraction_agent or get_default_extraction_agent()

    log_workflow_event(
        "agent.extraction.start",
        extractor_name=data_extractor.name,
        pdf_filenames=[Path(pdf_path).name for pdf_path in pdf_paths],
        has_retry_feedback=bool(validation_result and validation_result.get("issues")),
        has_guardrail_feedback=bool(guardrail_result and guardrail_result.get("issues")),
    )
    letta_memory = read_letta_extraction_memory(extraction_agent)
    content = [
        {
            "type": "input_text",
            "text": extraction_instructions(
                data_extractor=data_extractor,
                extraction_agent=extraction_agent,
                validation_result=validation_result,
                guardrail_result=guardrail_result,
                letta_memory=letta_memory,
            ),
        }
    ]
    # Each PDF is sent beside the instruction text so citations can refer to the
    # original filenames that the user uploaded.
    content.extend(encode_pdf_input(pdf_path) for pdf_path in pdf_paths)

    response = openai_client.responses.create(
        model=OPENAI_RESPONSES_MODEL,
        input=[
            {
                "role": "user",
                "content": content,
            }
        ],
    )

    try:
        extracted_data = json.loads(response.output_text)
    except json.JSONDecodeError:
        extracted_data = {
            "extractor_name": data_extractor.name,
            "raw_response": response.output_text,
            "parse_error": "LLM response was not valid JSON",
        }

    write_extraction_observation_to_letta(extraction_agent, data_extractor, extracted_data)
    log_workflow_event(
        "agent.extraction.complete",
        extractor_name=data_extractor.name,
        extraction_summary=summarize_extracted_data(extracted_data),
    )
    return extracted_data


def print_extracted_metadata(data_extractor, extracted_data):
    """Print a clearly labelled summary of what the extraction agent returned."""
    print("\n=== METADATA FOUND BY EXTRACTION AGENT ===")
    print(f"Extractor: {extracted_data.get('extractor_name')}")

    if extracted_data.get("parse_error"):
        print(f"Parse error: {extracted_data['parse_error']}")
        print(extracted_data.get("raw_response"))
        return

    extracted_fields = extracted_data.get("fields", {})
    for field_name in data_extractor.keys():
        field_result = extracted_fields.get(field_name)
        print(f"\n--- {field_name} ---")

        if field_result is None:
            print("Value: MISSING FROM EXTRACTION OUTPUT")
            continue

        print(f"Value: {field_result.get('value')}")
        print(f"Data type: {field_result.get('data_type')}")
        print(f"Confidence: {field_result.get('confidence')}")

        citations = field_result.get("citations", [])
        print(f"Citations: {len(citations)}")
        for citation_number, citation in enumerate(citations, start=1):
            print(
                f"  {citation_number}. "
                f"document={citation.get('document')}, "
                f"page={citation.get('page')}, "
                f"quote={citation.get('quote')}"
            )

    unexpected_fields = set(extracted_fields) - set(data_extractor)
    if unexpected_fields:
        print("\n--- Unexpected fields returned by extraction agent ---")
        for field_name in sorted(unexpected_fields):
            print(f"- {field_name}: {extracted_fields[field_name]}")


def extract_metadata_with_citations(state):
    """LangGraph node: add extracted_data to state and count validation retries."""
    retry_count = state.get("retry_count", 0)
    if (
        state.get("validation_result", {}).get("is_valid") is False
        or state.get("guardrail_result", {}).get("blocked")
    ):
        retry_count += 1

    log_workflow_event(
        "node.extract.start",
        workflow_run_id=state.get("workflow_run_id"),
        retry_count=retry_count,
        pdf_filenames=[Path(pdf_path).name for pdf_path in state.get("pdf_paths", [])],
        retry_feedback=summarize_validation_result(state.get("validation_result")),
        guardrail_feedback=summarize_guardrail_result(state.get("guardrail_result")),
    )
    extracted_data = run_extraction_agent(
        data_extractor=state["data_extractor"],
        pdf_paths=state["pdf_paths"],
        extraction_agent=state.get("extraction_agent") or get_default_extraction_agent(),
        validation_result=state.get("validation_result"),
        guardrail_result=state.get("guardrail_result"),
    )
    print_extracted_metadata(state["data_extractor"], extracted_data)

    log_workflow_event(
        "node.extract.complete",
        workflow_run_id=state.get("workflow_run_id"),
        retry_count=retry_count,
        extraction_summary=summarize_extracted_data(extracted_data),
    )
    return {"extracted_data": extracted_data, "retry_count": retry_count}


# Example LangGraph state input for this node.
# Replace these PDF paths with the raw source documents you want the extraction agent to read.
extraction_state = {
    "data_extractor": interfaceMetadata,
    "pdf_paths": ["./source-documents/interface-design.pdf"],
    "extraction_agent": None,
    "workflow_run_id": "example-run",
    "retry_count": 0,
    "max_retries": 3,
}

# Next-node input shape:
# extract_metadata_with_citations(extraction_state) -> {"extracted_data": {...}}


# LangGraph workflow for metadata extraction
# This cell wires the previously defined node functions into the end-to-end graph:
# raw PDFs -> extraction agent -> validation agent -> retry if needed -> persistence agent -> SQLite.



class MetadataExtractionState(TypedDict, total=False):
    """Shared state passed between all metadata extraction graph nodes."""
    data_extractor: DataExtractor
    pdf_paths: list[str]
    extraction_agent: Any
    extracted_data: dict
    validation_result: dict
    guardrail_result: dict
    persistence_result: dict
    workflow_run_id: str
    retry_count: int
    max_retries: int


def route_after_guardrails(state):
    """Route guarded results to persistence or back to extraction up to max_retries."""
    if state["guardrail_result"].get("passed"):
        log_workflow_event(
            "route.guard",
            workflow_run_id=state.get("workflow_run_id"),
            decision="persist_metadata",
            reason="guardrails_passed",
            retry_count=state.get("retry_count", 0),
            guardrail_result=summarize_guardrail_result(state.get("guardrail_result")),
        )
        return "persist_metadata"

    if state.get("retry_count", 0) < state.get("max_retries", 3):
        log_workflow_event(
            "route.guard",
            workflow_run_id=state.get("workflow_run_id"),
            decision="extract_metadata",
            reason="guardrails_failed_retry_available",
            retry_count=state.get("retry_count", 0),
            max_retries=state.get("max_retries", 3),
            validation_result=summarize_validation_result(state.get("validation_result")),
            guardrail_result=summarize_guardrail_result(state.get("guardrail_result")),
        )
        return "extract_metadata"

    log_workflow_event(
        "route.guard",
        workflow_run_id=state.get("workflow_run_id"),
        decision="persist_metadata",
        reason="max_retries_reached",
        retry_count=state.get("retry_count", 0),
        max_retries=state.get("max_retries", 3),
        validation_result=summarize_validation_result(state.get("validation_result")),
        guardrail_result=summarize_guardrail_result(state.get("guardrail_result")),
    )
    # Persist after retry exhaustion, but the merged validation result marks the
    # row as needs_review rather than valid.
    return "persist_metadata"


def route_after_guardrails_for_review(state):
    """Route guarded results to review or back to extraction up to max_retries."""
    if state["guardrail_result"].get("passed"):
        log_workflow_event(
            "route.review_guard",
            workflow_run_id=state.get("workflow_run_id"),
            decision="end_review",
            reason="guardrails_passed",
            retry_count=state.get("retry_count", 0),
            guardrail_result=summarize_guardrail_result(state.get("guardrail_result")),
        )
        return "end_review"

    if state.get("retry_count", 0) < state.get("max_retries", 3):
        log_workflow_event(
            "route.review_guard",
            workflow_run_id=state.get("workflow_run_id"),
            decision="extract_metadata",
            reason="guardrails_failed_retry_available",
            retry_count=state.get("retry_count", 0),
            max_retries=state.get("max_retries", 3),
            validation_result=summarize_validation_result(state.get("validation_result")),
            guardrail_result=summarize_guardrail_result(state.get("guardrail_result")),
        )
        return "extract_metadata"

    log_workflow_event(
        "route.review_guard",
        workflow_run_id=state.get("workflow_run_id"),
        decision="end_review",
        reason="max_retries_reached_review_required",
        retry_count=state.get("retry_count", 0),
        max_retries=state.get("max_retries", 3),
        validation_result=summarize_validation_result(state.get("validation_result")),
        guardrail_result=summarize_guardrail_result(state.get("guardrail_result")),
    )
    # Review mode always stops before SQLite persistence so Flask can present the
    # values for human approval or rejection.
    return "end_review"


# Create the workflow object that will own nodes and edges.
metadata_workflow = StateGraph(MetadataExtractionState)

# Register each graph node. Each node receives state and returns a partial state update.
# RetryPolicy handles transient technical failures, such as API timeouts or temporary service errors.
# This is separate from the validation retry loop below, which re-runs extraction when the
# extracted metadata is incomplete or inconsistent.
metadata_workflow.add_node(
    "extract_metadata",
    extract_metadata_with_citations,
    retry_policy=RetryPolicy(max_attempts=3),
)
metadata_workflow.add_node("validate_metadata", validate_extracted_metadata)
metadata_workflow.add_node("guard_metadata", guard_extracted_metadata)
metadata_workflow.add_node("persist_metadata", persist_extracted_metadata)

# Define the control flow. Guardrail failures loop back to extraction for correction.
metadata_workflow.add_edge(START, "extract_metadata")
metadata_workflow.add_edge("extract_metadata", "validate_metadata")
metadata_workflow.add_edge("validate_metadata", "guard_metadata")
metadata_workflow.add_conditional_edges(
    "guard_metadata",
    route_after_guardrails,
    {
        "extract_metadata": "extract_metadata",
        "persist_metadata": "persist_metadata",
    },
)
metadata_workflow.add_edge("persist_metadata", END)

# Compile the workflow into an executable LangGraph app.
metadata_app = metadata_workflow.compile()


# Compile a review workflow that stops before persistence so a human can approve,
# edit, or reject extracted values before they become final SQLite records.
metadata_review_workflow = StateGraph(MetadataExtractionState)
metadata_review_workflow.add_node(
    "extract_metadata",
    extract_metadata_with_citations,
    retry_policy=RetryPolicy(max_attempts=3),
)
metadata_review_workflow.add_node("validate_metadata", validate_extracted_metadata)
metadata_review_workflow.add_node("guard_metadata", guard_extracted_metadata)
metadata_review_workflow.add_edge(START, "extract_metadata")
metadata_review_workflow.add_edge("extract_metadata", "validate_metadata")
metadata_review_workflow.add_edge("validate_metadata", "guard_metadata")
metadata_review_workflow.add_conditional_edges(
    "guard_metadata",
    route_after_guardrails_for_review,
    {
        "extract_metadata": "extract_metadata",
        "end_review": END,
    },
)
metadata_review_app = metadata_review_workflow.compile()


# Example graph input. Running this will call OpenAI with the attached PDF and then write to SQLite.
metadata_initial_state = {
    "data_extractor": interfaceMetadata,
    "pdf_paths": ["./source-documents/workday_woms_interface_design.pdf"],
    "extraction_agent": None,
    "workflow_run_id": "example-run",
    "retry_count": 0,
    "max_retries": 3,
}


def run_metadata_extraction_from_frontend(pdf_paths, max_retries=3, extractor_config=None):
    """Entry point used by FlaskApp/app.py to run uploaded PDFs through LangGraph."""
    if isinstance(pdf_paths, (str, Path)):
        pdf_paths = [pdf_paths]

    pdf_paths = [str(Path(pdf_path)) for pdf_path in pdf_paths]
    normalized_config = normalize_extractor_config(extractor_config)
    data_extractor = data_extractor_from_config(normalized_config)
    # Return the resolved schema config so the Flask review/results pages do not
    # need to know whether the run used a built-in or saved template.
    active_config = extractor_config_from_data_extractor(data_extractor)
    workflow_run_id = str(uuid4())
    initial_state = {
        "data_extractor": data_extractor,
        "pdf_paths": pdf_paths,
        "extraction_agent": get_default_extraction_agent(),
        "workflow_run_id": workflow_run_id,
        "retry_count": 0,
        "max_retries": max_retries,
    }

    log_workflow_event(
        "workflow.start",
        workflow_run_id=workflow_run_id,
        extractor_name=data_extractor.name,
        pdf_filenames=[Path(pdf_path).name for pdf_path in pdf_paths],
        max_retries=max_retries,
    )
    final_state = metadata_app.invoke(initial_state)
    persistence_result = final_state.get("persistence_result", {})
    log_workflow_event(
        "workflow.complete",
        workflow_run_id=workflow_run_id,
        sqlite_run_id=persistence_result.get("run_id"),
        retry_count=final_state.get("retry_count", 0),
        validation_result=summarize_validation_result(final_state.get("validation_result")),
        guardrail_result=summarize_guardrail_result(final_state.get("guardrail_result")),
        persistence_result=persistence_result,
    )

    return {
        "status": persistence_result.get("validation_status", "completed"),
        "message": "Extraction workflow completed and the result was saved to SQLite.",
        "pdf_paths": pdf_paths,
        "extractor_name": data_extractor.name,
        "extractor_config": active_config,
        "workflow_run_id": workflow_run_id,
        "run_id": persistence_result.get("run_id"),
        "retry_count": final_state.get("retry_count", 0),
        "validation_result": final_state.get("validation_result"),
        "guardrail_result": final_state.get("guardrail_result"),
        "persistence_result": persistence_result,
        "extracted_data": final_state.get("extracted_data"),
        "log_path": str(LOG_DIR / "metadata_extractor.log"),
    }


def run_metadata_review_from_frontend(pdf_paths, max_retries=3, extractor_config=None):
    """Run uploaded PDFs through extraction, validation, and guardrails without saving."""
    if isinstance(pdf_paths, (str, Path)):
        pdf_paths = [pdf_paths]

    pdf_paths = [str(Path(pdf_path)) for pdf_path in pdf_paths]
    normalized_config = normalize_extractor_config(extractor_config)
    data_extractor = data_extractor_from_config(normalized_config)
    active_config = extractor_config_from_data_extractor(data_extractor)
    workflow_run_id = str(uuid4())
    initial_state = {
        "data_extractor": data_extractor,
        "pdf_paths": pdf_paths,
        "extraction_agent": get_default_extraction_agent(),
        "workflow_run_id": workflow_run_id,
        "retry_count": 0,
        "max_retries": max_retries,
    }

    log_workflow_event(
        "review_workflow.start",
        workflow_run_id=workflow_run_id,
        extractor_name=data_extractor.name,
        pdf_filenames=[Path(pdf_path).name for pdf_path in pdf_paths],
        max_retries=max_retries,
    )
    final_state = metadata_review_app.invoke(initial_state)
    log_workflow_event(
        "review_workflow.complete",
        workflow_run_id=workflow_run_id,
        retry_count=final_state.get("retry_count", 0),
        validation_result=summarize_validation_result(final_state.get("validation_result")),
        guardrail_result=summarize_guardrail_result(final_state.get("guardrail_result")),
    )

    return {
        "status": "pending_review",
        "message": "Extraction completed. Review, edit, approve, or reject the extracted values before final persistence.",
        "pdf_paths": pdf_paths,
        "extractor_name": data_extractor.name,
        "extractor_config": active_config,
        "workflow_run_id": workflow_run_id,
        "retry_count": final_state.get("retry_count", 0),
        "validation_result": final_state.get("validation_result"),
        "guardrail_result": final_state.get("guardrail_result"),
        "extracted_data": final_state.get("extracted_data"),
        "log_path": str(LOG_DIR / "metadata_extractor.log"),
    }


def persist_reviewed_metadata(extracted_data, source_documents, extractor_config=None):
    """Validate, guard, and persist human-reviewed extraction data."""
    data_extractor = data_extractor_from_config(extractor_config)
    # Human edits are treated as a new final candidate and must pass the same
    # validation and guardrail checks as model-produced output.
    validation_result = data_validation.validate(
        data_extractor=data_extractor,
        extracted_data=extracted_data,
    )
    guardrail_result = metadata_guardrails.guard(
        data_extractor=data_extractor,
        extracted_data=extracted_data,
        validation_result=validation_result,
    )
    guarded_validation_result = merge_guardrail_issues_into_validation(
        validation_result=validation_result,
        guardrail_result=guardrail_result,
    )

    if guardrail_result.get("blocked"):
        return {
            "status": "needs_review",
            "message": "Reviewed values still failed guardrails. Edit the highlighted fields before approving.",
            "validation_result": guarded_validation_result,
            "guardrail_result": guardrail_result,
            "persistence_result": {},
            "run_id": None,
        }

    persistence_result = data_persistence.persist(
        data_extractor=data_extractor,
        extracted_data=extracted_data,
        validation_result=guarded_validation_result,
        source_documents=source_documents,
    )
    return {
        "status": persistence_result.get("validation_status", "valid"),
        "message": "Reviewed extraction was approved and saved to SQLite.",
        "validation_result": guarded_validation_result,
        "guardrail_result": guardrail_result,
        "persistence_result": persistence_result,
        "run_id": persistence_result.get("run_id"),
    }


# Inspect everything currently saved in the SQLite database.
# Run this after metadata_app.invoke(...) to review interface metadata rows and citations.


def format_sql_value(column_name, value):
    """Pretty-print JSON text columns while leaving scalar columns readable."""
    if value is None:
        return None

    json_columns = {
        "source_documents",
        "validation_result",
        "component_names",
        "parameters",
        "payload_restrictions",
    }
    if column_name in json_columns:
        try:
            return json.dumps(json.loads(value), indent=2)
        except (TypeError, json.JSONDecodeError):
            return value

    return value


def print_sqlite_database(db_path):
    """Print every table and row in the SQLite database used by the workflow."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        tables = [
            row["name"]
            for row in conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            )
        ]

        if not tables:
            print(f"No user tables found in {db_path}")
            return

        for table in tables:
            print(f"\n=== {table} ===")
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()

            if not rows:
                print("(no rows)")
                continue

            for row_number, row in enumerate(rows, start=1):
                print(f"\n-- row {row_number} --")
                for column_name in row.keys():
                    value = format_sql_value(column_name, row[column_name])
                    print(f"{column_name}: {value}")


if __name__ == "__main__":
    final_state = metadata_app.invoke(metadata_initial_state)
    print(final_state)
    print_sqlite_database(interfaceMetadata.store.db_path)
