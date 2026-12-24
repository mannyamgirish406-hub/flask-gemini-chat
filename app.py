import base64
import mimetypes
import os
import tempfile
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_from_directory
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__, template_folder="templates", static_folder="static")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

ALLOWED_CHAT_MODELS = {
    "gpt-oss-120b",
    "qwen/qwen3.8-27b",
}
DEFAULT_CHAT_MODEL = "gpt-oss-120b"
WHISPER_MODEL = "whisper-large-v3-turbo"

# In-memory conversation store keyed by client-generated thread_id (uuid)
THREADS: dict[str, list[dict[str, Any]]] = {}


def get_groq_client() -> OpenAI:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)


def transcribe_media(client: OpenAI, filename: str, raw_bytes: bytes) -> str:
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=(filename, audio_file),
            )
        return (getattr(transcript, "text", "") or "").strip()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def build_user_content(
    client: OpenAI,
    message: str,
    uploads: list[Any],
) -> tuple[str | list[dict[str, Any]], list[str]]:
    notes: list[str] = []
    image_parts: list[dict[str, Any]] = []

    for storage in uploads:
        if not storage or not storage.filename:
            continue
        filename = storage.filename
        raw = storage.read()
        if not raw:
            continue

        mime = storage.mimetype or mimetypes.guess_type(filename)[0] or "application/octet-stream"

        if mime.startswith("image/"):
            b64 = base64.b64encode(raw).decode("ascii")
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )
            notes.append(f"[Image attached: {filename}]")
        elif mime.startswith("audio/") or mime.startswith("video/"):
            try:
                text = transcribe_media(client, filename, raw)
                notes.append(
                    f"[Transcript from {filename} via {WHISPER_MODEL}]: {text or '(empty)'}"
                )
            except Exception as exc:
                notes.append(f"[Media {filename} transcription failed: {exc}]")
        else:
            decoded = raw.decode("utf-8", errors="replace")
            snippet = decoded[:8000]
            truncated = "\n...(truncated)" if len(decoded) > 8000 else ""
            notes.append(f"[File {filename}]:\n{snippet}{truncated}")

    combined_text = "\n\n".join([p for p in [message, *notes] if p]).strip()
    if not combined_text:
        combined_text = "Analyze the attached files."

    if image_parts:
        content: list[dict[str, Any]] = [{"type": "text", "text": combined_text}, *image_parts]
        return content, notes

    return combined_text, notes


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/nitro-logo.png")
def nitro_logo():
    return send_from_directory(BASE_DIR, "nitro-logo.png", mimetype="image/png")


@app.route("/nitro-bolt.png")
def nitro_bolt():
    return send_from_directory(BASE_DIR, "nitro-bolt.png", mimetype="image/png")


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok", "has_api_key": bool(GROQ_API_KEY)})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    thread_id = (request.form.get("thread_id") or "default").strip()
    message = (request.form.get("message") or "").strip()
    requested_model = (request.form.get("model") or DEFAULT_CHAT_MODEL).strip()
    uploads = request.files.getlist("files")

    if not message and not any(f and f.filename for f in uploads):
        return jsonify({"error": "Provide a message or at least one file."}), 400

    try:
        client = get_groq_client()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500

    model = requested_model if requested_model in ALLOWED_CHAT_MODELS else DEFAULT_CHAT_MODEL
    history = THREADS.setdefault(thread_id, [])

    try:
        user_content, _ = build_user_content(client, message, uploads)
        history.append({"role": "user", "content": user_content})

        # Keep recent turns so context stays bounded on free-tier Render instances
        trimmed_history = history[-20:]

        completion = client.chat.completions.create(
            model=model,
            messages=trimmed_history,
            temperature=0.7,
        )
        reply = (completion.choices[0].message.content or "").strip()
        history.append({"role": "assistant", "content": reply})

        return jsonify({"reply": reply, "model": model, "thread_id": thread_id})
    except Exception as exc:
        return jsonify({"error": f"Groq request failed: {exc}"}), 502


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
