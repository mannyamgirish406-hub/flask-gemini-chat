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


def extract_file_text(file_storage):
    name = (file_storage.filename or "").lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file_storage)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Page {idx}]\n{txt}")
        return "\n\n".join(pages)[:15000]
    raw = file_storage.read()
    try:
        return raw.decode("utf-8", errors="ignore")[:15000]
    except Exception:
        return ""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    if not GROQ_API_KEY:
        return jsonify({"error": "GROQ_API_KEY is not configured."}), 500

    if request.content_type and "multipart/form-data" in request.content_type:
        message = (request.form.get("message") or "").strip()
        uploaded = request.files.get("file")
    else:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        uploaded = None

    if not message and not uploaded:
        return jsonify({"error": "Enter a prompt or attach a photo, file, or video."}), 400

    system_prompt = (
        "You are MaxAI, a sharp, helpful AI assistant. "
        "Respond clearly with clean Markdown, lists, tables, and syntax-fenced code blocks."
    )

    try:
        # Photo -> Groq Vision
        if uploaded and (uploaded.mimetype or "").startswith("image/"):
            b64 = base64.b64encode(uploaded.read()).decode("utf-8")
            completion = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": message or "Analyze this image."},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{uploaded.mimetype};base64,{b64}"
                                },
                            },
                        ],
                    },
                ],
                temperature=0.4,
            )
            return jsonify(
                {
                    "reply": completion.choices[0].message.content or "",
                    "model": VISION_MODEL,
                }
            )

        # Video / Audio -> Whisper transcription + GPT-OSS reasoning
        if uploaded and (
            (uploaded.mimetype or "").startswith("video/")
            or (uploaded.mimetype or "").startswith("audio/")
        ):
            uploaded.stream.seek(0)
            transcript = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=(uploaded.filename, uploaded.read(), uploaded.mimetype),
            )
            transcript_text = getattr(transcript, "text", str(transcript))
            prompt = (
                f"File: {uploaded.filename}\nTranscript:\n{transcript_text[:12000]}\n\n"
                f"Request: {message or 'Summarize this video/audio.'}"
            )
            completion = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
            )
            return jsonify(
                {
                    "reply": completion.choices[0].message.content or "",
                    "model": f"{WHISPER_MODEL} + {TEXT_MODEL}",
                }
            )

        # Document / File -> extracted text + GPT-OSS
        if uploaded:
            doc_text = extract_file_text(uploaded)
            if not doc_text:
                return jsonify({"error": "Could not extract text from this file."}), 400
            prompt = (
                f"File ({uploaded.filename}):\n{doc_text}\n\n"
                f"Question: {message or 'Summarize this file.'}"
            )
        else:
            prompt = message

        completion = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        return jsonify(
            {
                "reply": completion.choices[0].message.content or "",
                "model": TEXT_MODEL,
            }
        )

    except Exception as exc:
        return jsonify({"error": f"MaxAI error: {exc}"}), 502


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )
