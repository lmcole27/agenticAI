# LinkedIn Carousel

This folder contains a self-contained workflow for capturing the Flask metadata
extractor with deterministic mock data and turning the resulting screenshots
into a portrait 4:5 PDF carousel for direct LinkedIn upload. PowerPoint output
is still available as an option.

The mock capture uses the real Flask routes, templates, and CSS. Only the
metadata extraction function is replaced, so it does not call OpenAI or Letta
and does not write reviewed metadata to the application database.

## Setup

From the repository root:

```bash
python -m pip install -r LinkedInCarousel/requirements.txt
python -m playwright install chromium
```

## Capture And Build

Run the complete workflow:

```bash
python LinkedInCarousel/create_carousel.py all
```

This creates four 2160 x 2700 PNG screenshots in
`LinkedInCarousel/screenshots/` and writes the PDF to
`LinkedInCarousel/output/linkedin-carousel.pdf`.

Show the browser while the screenshots are being captured:

```bash
python LinkedInCarousel/create_carousel.py all --headful
```

Capture screenshots without rebuilding the PDF:

```bash
python LinkedInCarousel/create_carousel.py capture
```

Build a PDF from the PNG or JPEG files currently in the screenshots
folder:

```bash
python LinkedInCarousel/create_carousel.py build
```

Create a PowerPoint instead when an editable deck is required:

```bash
python LinkedInCarousel/create_carousel.py build \
  --format pptx \
  --output LinkedInCarousel/output/linkedin-carousel.pptx
```

Files are ordered alphabetically. Prefix custom images with numbers such as
`01-cover.png`, `02-upload.png`, and `03-review.png` to control slide order.

Custom locations can be supplied when needed:

```bash
python LinkedInCarousel/create_carousel.py all \
  --screenshots-dir LinkedInCarousel/my-images \
  --output LinkedInCarousel/output/demo-carousel.pdf
```

## Mock Content

Edit `MOCK_VALUES` in `create_carousel.py` to change the values displayed in
the spreadsheet review. The two generated PDF files are only upload
placeholders; their contents are never parsed.
