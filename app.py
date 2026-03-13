"""
app.py
======
Flask application entry point for the AI Document Summarizer.

Routes:
    GET  /               — Serve the main UI page.
    POST /api/summarize   — Accept file upload or URL, run summarization, return JSON.
"""

import os
import logging
from datetime import datetime

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

from utils.document_parser import extract_text
from utils.summarizer import generate_summary

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")

# Ensure the uploads directory exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed extension."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def _cleanup_file(file_path: str) -> None:
    """Silently remove a temporary file."""
    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Serve the main application page."""
    return render_template("index.html")


@app.route("/api/summarize", methods=["POST"])
def summarize():
    """
    Summarization API endpoint.

    Accepts either:
        - A file upload (field name: 'document')
        - A URL string  (field name: 'url')

    Additional form fields:
        - method:       'extractive' or 'abstractive' (default: 'extractive')
        - summary_type: 'brief', 'detailed', or 'bullet' (default: 'brief')

    Returns:
        JSON with summary, method, word counts, and metadata.
    """
    saved_path = None

    try:
        # --- Parse request parameters ---
        method = request.form.get("method", "extractive").lower()
        summary_type = request.form.get("summary_type", "brief").lower()
        url = request.form.get("url", "").strip()

        # Validate method
        if method not in ("extractive", "abstractive"):
            return jsonify({"error": "Invalid method. Use 'extractive' or 'abstractive'."}), 400

        # Validate summary type
        if summary_type not in ("brief", "detailed", "bullet"):
            return jsonify({"error": "Invalid summary type. Use 'brief', 'detailed', or 'bullet'."}), 400

        # --- Extract text from file or URL ---
        if "document" in request.files and request.files["document"].filename:
            file = request.files["document"]

            if not _allowed_file(file.filename):
                return jsonify({
                    "error": (
                        f"Unsupported file type. "
                        f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
                    )
                }), 400

            # Save file temporarily
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                f"{timestamp}_{filename}",
            )
            file.save(saved_path)

            logger.info(f"Processing uploaded file: {filename}")
            text = extract_text(file_path=saved_path)

        elif url:
            logger.info(f"Processing URL: {url}")
            text = extract_text(url=url)

        else:
            return jsonify({"error": "Please upload a document or provide a URL."}), 400

        # --- Run summarization ---
        logger.info(
            f"Summarizing with method='{method}', type='{summary_type}', "
            f"text length={len(text)} chars"
        )
        result = generate_summary(text, method=method, summary_type=summary_type)

        return jsonify({
            "success": True,
            **result,
        })

    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        return jsonify({"error": str(e)}), 400

    except Exception as e:
        logger.exception("Unexpected error during summarization")
        return jsonify({"error": f"An unexpected error occurred: {str(e)}"}), 500

    finally:
        # Always clean up temporary uploaded files
        _cleanup_file(saved_path)


# ---------------------------------------------------------------------------
# Health Check (useful for deployment)
# ---------------------------------------------------------------------------
@app.route("/api/health")
def health():
    """Simple health check endpoint."""
    return jsonify({"status": "ok", "timestamp": datetime.now().isoformat()})


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
