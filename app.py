
import re
import uuid
from pathlib import Path

import requests
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from rag import ingest_document
from main_agents import run_six_agent_pipeline

# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

ALLOWED_EXTENSIONS = {"pdf", "txt"}


# ============================================================
# 2. FILE VALIDATION
# ============================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ============================================================
# 3. FIND A MATCHING PERSON'S IMAGE
# ============================================================

def find_person_image(answer_text):

    if not answer_text:
        return None

    answer_lower = answer_text.lower()

    # Explicit mapping for the Telangana Chief Minister.
    # This avoids accidentally returning another politician.
    known_people = {
        "revanth reddy": "Anumula Revanth Reddy"
    }

    search_title = None

    for name, wikipedia_title in known_people.items():

        if name in answer_lower:
            search_title = wikipedia_title
            break

    # Do not guess a person's identity from arbitrary text.
    if not search_title:
        return None

    try:

        response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": search_title,
                "redirects": 1,
                "prop": "pageimages",
                "piprop": "thumbnail",
                "pithumbsize": 640,
                "format": "json"
            },
            headers={
                "User-Agent": "VerifiedAIStudentProject/1.0"
            },
            timeout=10
        )

        response.raise_for_status()

        pages = (
            response.json()
            .get("query", {})
            .get("pages", {})
        )

        for page in pages.values():

            title = page.get("title", "").lower()

            # Confirm the returned page is for the requested person.
            if "revanth reddy" in answer_lower:

                if "revanth reddy" not in title:
                    continue

            thumbnail = (
                page.get("thumbnail", {})
                .get("source")
            )

            if thumbnail:
                return thumbnail

    except (
        requests.RequestException,
        ValueError,
        TypeError
    ) as error:

        app.logger.warning(
            "Person image lookup failed: %s",
            error
        )

    return None


# ============================================================
# 4. HOME PAGE
# ============================================================

@app.get("/")
def home():

    return render_template("index.html")


# ============================================================
# 5. HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():

    return jsonify({
        "status": "ok",
        "message": "Verified AI server is running"
    })


# ============================================================
# 6. UPLOAD PDF AND TXT DOCUMENTS
# ============================================================

@app.post("/api/upload")
def upload_file():

    if "file" not in request.files:

        return jsonify({
            "status": "error",
            "error": "No file was selected."
        }), 400

    file = request.files["file"]

    if not file.filename:

        return jsonify({
            "status": "error",
            "error": "No file was selected."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "status": "error",
            "error": "Only PDF and TXT files are supported."
        }), 400

    safe_name = secure_filename(file.filename)

    document_id = str(uuid.uuid4())

    stored_name = f"{document_id}_{safe_name}"

    destination = UPLOAD_DIR / stored_name

    file.save(destination)

    try:

        result = ingest_document(
            str(destination),
            original_filename=safe_name,
            document_id=document_id
        )

        return jsonify({
            "status": "success",
            "document_id": document_id,
            "filename": safe_name,
            "chunks": result.get("chunks", 0),
            "message": f"{safe_name} uploaded and indexed."
        })

    except Exception as error:

        destination.unlink(missing_ok=True)

        app.logger.exception(
            "Document upload failed"
        )

        return jsonify({
            "status": "error",
            "error": str(error)
        }), 500


# ============================================================
# 7. CHAT API - SIX AGENT PIPELINE
# ============================================================

@app.post("/api/chat")
def chat():

    payload = request.get_json(silent=True) or {}

    question = (
        payload.get("message")
        or payload.get("question")
        or ""
    ).strip()

    document_ids = payload.get("document_ids") or None

    if not question:

        return jsonify({
            "status": "error",
            "error": "Please enter a question."
        }), 400

    try:

        # Run all six agents.
        result = run_six_agent_pipeline(
            question,
            document_ids=document_ids
        )

        # Retrieve an image only when the final answer identifies
        # a supported person for whom we have a precise lookup.
        image_url = find_person_image(
            str(result.get("answer", ""))
        )

        result["image_url"] = image_url

        result["display_answer"] = result.get(
            "answer",
            ""
        )

        return jsonify({
            "status": "success",
            "query": question,
            "verified_response": result,
            "result": result
        })

    except Exception as error:

        app.logger.exception(
            "Chat pipeline failed"
        )

        return jsonify({
            "status": "error",
            "error": str(error)
        }), 500


# ============================================================
# 8. RUN FLASK SERVER
# ============================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
