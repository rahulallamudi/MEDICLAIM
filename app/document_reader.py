import os
import pymupdf


def read_pdf(file_path):
    """Extract text from every page of a PDF."""

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    document = pymupdf.open(file_path)
    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        pages.append({
            "page": page_number,
            "text": text.strip()
        })

    document.close()
    return pages

def get_full_text(file_path):
    """Combine text from all pages."""

    pages = read_pdf(file_path)

    return "\n".join(
        f"Page {page['page']}:\n{page['text']}"
        for page in pages
    )