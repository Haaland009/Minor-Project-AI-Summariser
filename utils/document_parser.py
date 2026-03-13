"""
document_parser.py
==================
Utility module for extracting text content from various document formats
(PDF, DOCX, TXT) and web URLs.

Each function returns a cleaned string of extracted text.
"""

import os
import requests
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from docx import Document


# ---------------------------------------------------------------------------
# PDF Extraction
# ---------------------------------------------------------------------------
def extract_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file using PyPDF2.

    Args:
        file_path: Absolute path to the PDF file.

    Returns:
        Concatenated text from all pages.

    Raises:
        ValueError: If no readable text is found in the PDF.
    """
    try:
        reader = PdfReader(file_path)
        text_parts = []

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

        full_text = "\n".join(text_parts).strip()

        if not full_text:
            raise ValueError(
                "Could not extract text from the PDF. "
                "It may be a scanned/image-based document."
            )

        return full_text

    except Exception as e:
        raise ValueError(f"Error reading PDF: {str(e)}")


# ---------------------------------------------------------------------------
# DOCX Extraction
# ---------------------------------------------------------------------------
def extract_from_docx(file_path: str) -> str:
    """
    Extract text from a Microsoft Word (.docx) file using python-docx.

    Args:
        file_path: Absolute path to the DOCX file.

    Returns:
        Concatenated paragraph text.

    Raises:
        ValueError: If no readable text is found.
    """
    try:
        doc = Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]

        full_text = "\n".join(paragraphs).strip()

        if not full_text:
            raise ValueError("The DOCX file appears to be empty or unreadable.")

        return full_text

    except Exception as e:
        raise ValueError(f"Error reading DOCX: {str(e)}")


# ---------------------------------------------------------------------------
# TXT Extraction
# ---------------------------------------------------------------------------
def extract_from_txt(file_path: str) -> str:
    """
    Read plain text from a .txt file.

    Args:
        file_path: Absolute path to the text file.

    Returns:
        File contents as a string.

    Raises:
        ValueError: If the file is empty.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()

        if not text:
            raise ValueError("The text file is empty.")

        return text

    except Exception as e:
        raise ValueError(f"Error reading TXT file: {str(e)}")


# ---------------------------------------------------------------------------
# URL Scraping
# ---------------------------------------------------------------------------
def extract_from_url(url: str) -> str:
    """
    Scrape the main textual content from a web page using BeautifulSoup.

    Targets common content containers (<article>, <main>, or falls back to
    <p> tags) and strips out scripts, styles, and navigation elements.

    Args:
        url: The web page URL to scrape.

    Returns:
        Cleaned text content from the page.

    Raises:
        ValueError: If the URL is unreachable or yields no text.
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }

        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        # Remove unwanted elements
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        # Try to find the main content area
        content = soup.find("article") or soup.find("main") or soup.find("body")

        if content:
            # Extract text from paragraph tags for cleaner output
            paragraphs = content.find_all("p")
            if paragraphs:
                text = "\n".join(p.get_text(strip=True) for p in paragraphs)
            else:
                text = content.get_text(separator="\n", strip=True)
        else:
            text = soup.get_text(separator="\n", strip=True)

        # Clean up excessive whitespace
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        full_text = "\n".join(lines)

        if not full_text or len(full_text) < 50:
            raise ValueError(
                "Could not extract meaningful text from the URL. "
                "The page may be dynamic or require JavaScript."
            )

        return full_text

    except requests.exceptions.RequestException as e:
        raise ValueError(f"Error fetching URL: {str(e)}")
    except Exception as e:
        raise ValueError(f"Error parsing URL content: {str(e)}")


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
# Map of supported file extensions to their extraction functions
EXTRACTORS = {
    ".pdf": extract_from_pdf,
    ".docx": extract_from_docx,
    ".txt": extract_from_txt,
}


def extract_text(file_path: str = None, url: str = None) -> str:
    """
    Unified dispatcher that routes to the correct extraction function
    based on file extension or URL input.

    Args:
        file_path: Path to an uploaded document (PDF, DOCX, or TXT).
        url:       A web URL to scrape.

    Returns:
        Extracted text content as a string.

    Raises:
        ValueError: If no valid input is provided or format is unsupported.
    """
    if url:
        return extract_from_url(url)

    if file_path:
        ext = os.path.splitext(file_path)[1].lower()

        if ext not in EXTRACTORS:
            raise ValueError(
                f"Unsupported file format: '{ext}'. "
                f"Supported formats: {', '.join(EXTRACTORS.keys())}"
            )

        return EXTRACTORS[ext](file_path)

    raise ValueError("No file or URL provided for text extraction.")
