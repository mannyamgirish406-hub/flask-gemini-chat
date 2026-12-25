import base64
import os
from flask import Flask, jsonify, render_template, request
from openai import OpenAI
from pypdf import PdfReader

app = Flask(__name__)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TEXT_MODEL = os.environ.get("GROQ_MODEL_ID", "openai/gpt-oss-120b")
VISION_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3-turbo"

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

SYSTEM_PROMPT = (
    "You are MaxAI, a sharp, helpful AI assistant. "
    "Use clear Markdown, headings, bullet points, and syntax-highlighted code blocks."
)


def extract_file_text(file_storage):
    filename = (file_storage.filename or "").lower()
    if filename.endswith(".pdf"):
        reader = PdfReader(file_storage)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[Page {idx}]\n{text}")
        return "\n\n".join(pages)[:15000]
    raw = file_storage.read()
    return raw.decode("utf-8", errors="ignore")[:15000]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    if not GROQ_API_KEY:
        return jsonify({"error": "GROQ_API_KEY is not configured on the server."}), 500

    if request.content_type and "multipart/form-data" in request.content_type:
        message = (request.form.get("message") or "").strip()
        uploaded_file = request.files.get("file")
    else:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        uploaded_file = None

    if not message and not uploaded_file:
        return jsonify({"error": "Enter a message or attach a photo, file, or video."}), 400

    try:
        # Photo -> Groq Vision
        if uploaded_file and (uploaded_file.mimetype or "").startswith("image/"):
            mime = uploaded_file.mimetype or "image/jpeg"
            b64_img = base64.b64encode(uploaded_file.read()).decode("utf-8")
            completion = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": message or "Analyze this image in detail."},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64_img}"},
                            },
                        ],
                    },
                ],
                temperature=0.4,
            )
            return jsonify({
                "reply": completion.choices[0].message.content or "",
                "model": VISION_MODEL,
            })

        # Video / Audio -> Whisper transcription + text model
        if uploaded_file and (
            (uploaded_file.mimetype or "").startswith("video/")
            or (uploaded_file.mimetype or "").startswith("audio/")
        ):
            mime = uploaded_file.mimetype or "video/mp4"
            transcript = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=(uploaded_file.filename or "media.mp4", uploaded_file.read(), mime),
            )
            transcript_text = getattr(transcript, "text", str(transcript))
            prompt = (
                f"Uploaded media: {uploaded_file.filename}\n"
                f"Transcript:\n{transcript_text[:12000]}\n\n"
                f"Task: {message or 'Summarize the key points from this media.'}"
            )
            completion = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
            )
            return jsonify({
                "reply": completion.choices[0].message.content or "",
                "model": f"{WHISPER_MODEL} + {TEXT_MODEL}",
            })

        # Document / File or Text
        if uploaded_file:
            doc_text = extract_file_text(uploaded_file)
            if not doc_text:
                return jsonify({"error": f"Could not read text from {uploaded_file.filename}."}), 400
            prompt = (
                f"File: {uploaded_file.filename}\n{doc_text}\n\n"
                f"Question: {message or 'Summarize this file.'}"
            )
        else:
            prompt = message

        completion = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        return jsonify({
            "reply": completion.choices[0].message.content or "",
            "model": TEXT_MODEL,
        })

    except Exception as exc:
        return jsonify({"error": f"MaxAI backend error: {exc}"}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
