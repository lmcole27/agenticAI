## Project Description

Metadata Extractor is a web tool that turns uploaded PDF documents into structured metadata records with source citations. A user selects an extraction template, uploads one or more PDFs, reviews the extracted values, and then either approves the result for storage or rejects it.

The tool supports both a built-in integration metadata template and user-defined custom templates. Custom templates let a user choose the fields to extract, describe what each field means, set the expected data type, and decide whether citations are required.

## Main Components

- **Flask front end:** Provides the upload form, template selection, custom template builder, review screen, and approve/reject actions.
- **Extractor templates:** Define the fields the system should extract. Templates can be built in or saved locally for reuse.
- **LangGraph workflow:** Orchestrates the extraction flow, including extraction, validation, guardrails, retries, review, and persistence.
- **OpenAI Responses API:** Reads the uploaded PDFs and returns structured JSON values with citations.
- **Letta memory:** Stores lightweight lessons from prior extraction and validation runs so future prompts can use that guidance. PDF evidence remains the source of truth.
- **Guardrails and validation:** Check that the output has the expected schema, valid data types, acceptable confidence values, and citations where required.
- **Human review:** Lets the user edit extracted values, approve the run for storage, or reject it without saving.
- **SQLite database:** Stores approved extraction results and field-level citations.
- **Automated tests:** Cover Flask routes, guardrail behavior, and a mocked browser upload flow.

## Basic Workflow

1. The user selects an extraction template or creates a custom template.
2. The user uploads one or more PDF documents.
3. LangGraph sends the PDFs and active template schema to the extraction step.
4. OpenAI extracts structured values and citations from the PDFs.
5. Validation and guardrails check the output and retry extraction when needed.
6. The user reviews the extracted values in Flask.
7. Approved results are saved to SQLite; rejected results are not saved.

## Next Steps

Potential additions include:

- Split `metadata_extraction_workflow.py` into smaller modules for workflow, prompts, guardrails, memory, persistence, and tools.
- Add evaluation fixtures with known PDFs and expected extracted fields/citations.
- Add search over prior SQLite extraction records.
- Add edit, rename, and delete actions for saved templates.
- Add a short final-submission summary that maps the implementation to the project rubric.
