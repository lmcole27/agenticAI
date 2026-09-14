"""Capture the Flask app with mock data and build a LinkedIn carousel deck."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from werkzeug.serving import make_server


CAROUSEL_DIR = Path(__file__).resolve().parent
REPO_ROOT = CAROUSEL_DIR.parent
DEFAULT_SCREENSHOTS_DIR = CAROUSEL_DIR / "screenshots"
DEFAULT_OUTPUT_PATH = CAROUSEL_DIR / "output" / "linkedin-carousel.pdf"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from FlaskApp import app as app_module  # noqa: E402


MOCK_VALUES = {
    "interface": {
        "Name": "Workday employee export",
        "Source Server": "Workday",
        "Destination Server": "Azure Data Lake",
        "Schedule": "Daily at 02:00",
        "Transaction Volume": "Approximately 25,000 records",
        "Component Name(s)": ["Workday API", "Azure Data Factory"],
        "Parameters": ["batch_size=1000", "retry_count=3"],
        "Payload Restrictions": ["JSON only", "Maximum 10 MB"],
    },
    "mapping": {
        "Name": "Customer account synchronization",
        "Source Server": "Salesforce",
        "Destination Server": "Microsoft Dynamics 365",
        "Schedule": "Every 15 minutes",
        "Transaction Volume": "Approximately 8,500 records per day",
        "Component Name(s)": ["Salesforce REST API", "Azure Logic Apps"],
        "Parameters": ["page_size=500", "timeout=60"],
        "Payload Restrictions": ["UTF-8 JSON", "Required account identifier"],
    },
}

CAPTURE_STYLES = """
html,
body {
  min-height: 900px;
  background: #ffffff;
}

.shell {
  width: 100%;
  min-height: 900px;
  margin: 0;
}

.panel {
  min-height: 900px;
  border: 0;
  border-radius: 0;
  padding: 28px;
  box-shadow: none;
}

.panel:has(#extractor-selection-form),
.panel:has(.review-sheet) {
  display: flex;
  flex-direction: column;
}

#extractor-selection-form {
  flex: 1;
  align-content: space-between;
}

.template-options .option:nth-of-type(n + 2) {
  display: none;
}

.panel:has(.review-sheet) .review-form {
  flex: 1;
  grid-template-rows: minmax(0, 1fr) auto;
}

.panel:has(.review-sheet) .review-sheet-wrap,
.panel:has(.review-sheet) .review-sheet {
  height: 100%;
  max-height: none;
}
"""

SELECTED_FILES_STYLES = """
.header,
#extractor-selection-form > fieldset:first-child {
  display: none;
}

#extractor-selection-form {
  display: flex;
  flex: 1;
  flex-direction: column;
  justify-content: center;
  gap: 48px;
}
"""


def mock_extraction_result(document_paths, extractor_config):
    """Return realistic deterministic metadata without calling an LLM."""
    document_name = Path(document_paths[0]).name
    sample_key = "mapping" if "mapping" in document_name.lower() else "interface"
    sample_values = MOCK_VALUES[sample_key]
    fields = {}

    for definition in extractor_config["fields"]:
        field_name = definition["name"]
        fields[field_name] = {
            "value": sample_values.get(field_name, "Example extracted value"),
            "data_type": definition["data_type"],
            "confidence": "high" if field_name != "Transaction Volume" else "medium",
            "citations": [
                {
                    "document": document_name,
                    "page": 2,
                    "quote": f"Supporting source text for {field_name}.",
                }
            ],
        }

    return {
        "status": "pending_review",
        "message": "Extraction completed. Review each row before saving.",
        "pdf_paths": [str(path) for path in document_paths],
        "extractor_name": extractor_config["name"],
        "extractor_config": extractor_config,
        "workflow_run_id": "linkedin-carousel-demo",
        "run_id": None,
        "retry_count": 0,
        "validation_result": {"is_valid": True, "issues": [], "warnings": []},
        "guardrail_result": {
            "passed": True,
            "blocked": False,
            "issues": [],
            "blocking_reasons": [],
        },
        "persistence_result": {},
        "extracted_data": {
            "extractor_name": extractor_config["name"],
            "fields": fields,
        },
    }


@contextmanager
def mock_app_server(upload_dir):
    """Serve the real Flask UI while replacing only the extraction boundary."""
    original_upload_dir = app_module.UPLOAD_DIR
    original_runner = app_module.run_template_metadata_extractor
    original_testing = app_module.app.config.get("TESTING", False)
    original_upload_folder = app_module.app.config.get("UPLOAD_FOLDER")

    app_module.UPLOAD_DIR = upload_dir
    app_module.run_template_metadata_extractor = mock_extraction_result
    app_module.app.config.update(TESTING=True, UPLOAD_FOLDER=upload_dir)

    server = make_server("127.0.0.1", 0, app_module.app)
    server_thread = Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server_thread.join(timeout=5)
        app_module.UPLOAD_DIR = original_upload_dir
        app_module.run_template_metadata_extractor = original_runner
        app_module.app.config.update(
            TESTING=original_testing,
            UPLOAD_FOLDER=original_upload_folder,
        )


def capture_mock_app(screenshots_dir, headful=False):
    """Capture 4:5 screenshots of the upload and mock review workflow."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise RuntimeError(
            "Playwright is not installed. Run: "
            "python -m pip install -r LinkedInCarousel/requirements.txt"
        ) from error

    screenshots_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        upload_dir = temp_path / "uploads"
        interface_pdf = temp_path / "interface-overview.pdf"
        mapping_pdf = temp_path / "mapping-specification.pdf"
        interface_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
        mapping_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

        with mock_app_server(upload_dir) as base_url:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=not headful)
                page = browser.new_page(
                    viewport={"width": 720, "height": 900},
                    device_scale_factor=3,
                )

                try:
                    page.goto(base_url, wait_until="networkidle")
                    page.add_style_tag(content=CAPTURE_STYLES)
                    page.screenshot(
                        path=str(screenshots_dir / "01-upload.png"),
                        animations="disabled",
                    )

                    page.set_input_files(
                        'input[name="documents"]',
                        [str(interface_pdf), str(mapping_pdf)],
                    )
                    page.get_by_label("One output per file").check()
                    page.add_style_tag(content=SELECTED_FILES_STYLES)
                    page.evaluate("window.scrollTo(0, 0)")
                    page.screenshot(
                        path=str(screenshots_dir / "02-files-selected.png"),
                        animations="disabled",
                    )

                    page.get_by_role("button", name="Continue").click()
                    page.wait_for_selector("text=Review Extracted Metadata")
                    page.add_style_tag(content=CAPTURE_STYLES)
                    page.screenshot(
                        path=str(screenshots_dir / "03-review-left.png"),
                        animations="disabled",
                    )

                    spreadsheet = page.locator(".review-sheet-wrap")
                    spreadsheet.evaluate(
                        "element => { element.scrollLeft = element.scrollWidth; }"
                    )
                    page.screenshot(
                        path=str(screenshots_dir / "04-review-right.png"),
                        animations="disabled",
                    )
                finally:
                    browser.close()

    return sorted(screenshots_dir.glob("*.png"))


def cover_dimensions(image_path, frame_width, frame_height):
    """Return centered cover dimensions without changing the image aspect ratio."""
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError(
            "Pillow is not installed. Run: "
            "python -m pip install -r LinkedInCarousel/requirements.txt"
        ) from error

    with Image.open(image_path) as image:
        image_width, image_height = image.size

    image_ratio = image_width / image_height
    frame_ratio = frame_width / frame_height

    if image_ratio > frame_ratio:
        height = frame_height
        width = int(height * image_ratio)
        left = int((frame_width - width) / 2)
        top = 0
    else:
        width = frame_width
        height = int(width / image_ratio)
        left = 0
        top = int((frame_height - height) / 2)

    return left, top, width, height


def add_cover_image(slide, image_path, slide_width, slide_height):
    """Fill a slide while preserving image aspect ratio and centering the crop."""
    left, top, width, height = cover_dimensions(
        image_path,
        slide_width,
        slide_height,
    )

    slide.shapes.add_picture(
        str(image_path),
        left,
        top,
        width=width,
        height=height,
    )


def create_powerpoint_carousel(image_paths, output_path):
    """Create an optional 4:5 PowerPoint carousel from ordered raster images."""
    try:
        from pptx import Presentation
        from pptx.util import Inches
    except ImportError as error:
        raise RuntimeError(
            "python-pptx is not installed. Run: "
            "python -m pip install -r LinkedInCarousel/requirements.txt"
        ) from error

    if not image_paths:
        raise ValueError("No PNG or JPEG images were found for the carousel.")

    presentation = Presentation()
    presentation.slide_width = Inches(8)
    presentation.slide_height = Inches(10)
    blank_layout = presentation.slide_layouts[6]

    for image_path in image_paths:
        slide = presentation.slides.add_slide(blank_layout)
        add_cover_image(
            slide,
            image_path,
            presentation.slide_width,
            presentation.slide_height,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(output_path)
    return output_path


def create_pdf_carousel(image_paths, output_path):
    """Create an image-only, multipage 4:5 PDF for direct LinkedIn upload."""
    try:
        from reportlab.pdfgen import canvas
    except ImportError as error:
        raise RuntimeError(
            "reportlab is not installed. Run: "
            "python -m pip install -r LinkedInCarousel/requirements.txt"
        ) from error

    if not image_paths:
        raise ValueError("No PNG or JPEG images were found for the carousel.")

    page_width = 8 * 72
    page_height = 10 * 72
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(
        str(output_path),
        pagesize=(page_width, page_height),
        pageCompression=1,
    )
    pdf.setTitle("LinkedIn Carousel")
    pdf.setCreator("AgenticAI LinkedIn Carousel")

    for image_path in image_paths:
        left, top, width, height = cover_dimensions(
            image_path,
            page_width,
            page_height,
        )
        pdf.saveState()
        clip_path = pdf.beginPath()
        clip_path.rect(0, 0, page_width, page_height)
        pdf.clipPath(clip_path, stroke=0, fill=0)
        pdf.drawImage(
            str(image_path),
            left,
            top,
            width=width,
            height=height,
            preserveAspectRatio=True,
            mask="auto",
        )
        pdf.restoreState()
        pdf.showPage()

    pdf.save()
    return output_path


def create_carousel(image_paths, output_path, output_format="pdf"):
    """Create the requested carousel format from ordered raster images."""
    if output_format == "pptx":
        return create_powerpoint_carousel(image_paths, output_path)
    return create_pdf_carousel(image_paths, output_path)


def images_in(directory):
    """Return numbered carousel images in deterministic filename order."""
    supported_suffixes = {".png", ".jpg", ".jpeg"}
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in supported_suffixes
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture the Flask app with mock data and build a LinkedIn carousel."
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("all", "capture", "build"),
        default="all",
    )
    parser.add_argument(
        "--screenshots-dir",
        type=Path,
        default=DEFAULT_SCREENSHOTS_DIR,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )
    parser.add_argument(
        "--format",
        choices=("pdf", "pptx"),
        default="pdf",
        dest="output_format",
        help="Carousel output format (default: pdf).",
    )
    parser.add_argument(
        "--headful",
        action="store_true",
        help="Show Chromium while capturing the mock workflow.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.command in {"all", "capture"}:
        screenshots = capture_mock_app(args.screenshots_dir, headful=args.headful)
        print(f"Captured {len(screenshots)} screenshots in {args.screenshots_dir}")

    if args.command in {"all", "build"}:
        screenshots = images_in(args.screenshots_dir)
        output_path = args.output
        expected_suffix = f".{args.output_format}"
        if output_path.suffix.lower() != expected_suffix:
            output_path = output_path.with_suffix(expected_suffix)
        output_path = create_carousel(
            screenshots,
            output_path,
            output_format=args.output_format,
        )
        print(f"Created {output_path}")


if __name__ == "__main__":
    main()
