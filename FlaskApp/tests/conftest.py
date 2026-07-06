import importlib.util
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FLASK_APP_DIR = PROJECT_ROOT / "FlaskApp"
WORKFLOW_MODULE_PATH = FLASK_APP_DIR / "metadata_extraction_workflow.py"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def submission_module():
    """Import the metadata extraction workflow module for focused unit tests."""
    spec = importlib.util.spec_from_file_location(
        "metadata_extraction_workflow_under_test",
        WORKFLOW_MODULE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
