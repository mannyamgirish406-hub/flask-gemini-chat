import base64
import json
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
        return jsonify({"error": "GROQ_API_KEY is not configured on Render."}), 500

    if request.content_type and "multipart/form-data" in request.content_type:
        message = (request.form.get("message") or "").strip()
        history_raw = request.form.get("history") or "[]"
        uploaded_file = request.files.get("file")
    else:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        history_raw = json.dumps(data.get("history") or [])
        uploaded_file = None

    try:
        history = json.loads(history_raw)
        if not isinstance(history, list):
            history = []
    except Exception:
        history = []

    if not message and not uploaded_file:
        return jsonify({"error": "Enter a message or attach a photo, file, or video."}), 400

    system_prompt = (
        "You are MaxAI, a sharp, helpful AI assistant built by Mannyam Girish. "
        "Respond clearly using Markdown, bullet points, and code blocks."
    )

    try:
        # 1. Photo -> Groq Vision model (qwen/qwen3.8-27b)
        if uploaded_file and (uploaded_file.mimetype or "").startswith("image/"):
            img_bytes = uploaded_file.read()
            b64_img = base64.b64encode(img_bytes).decode("utf-8")
            prompt_text = message or "Analyze this image and explain what you see."

            completion = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{uploaded_file.mimetype};base64,{b64_img}"
                                },
                            },
                        ],
                    },
                ],
                temperature=0.4,
            )
            return jsonify({"reply": completion.choices[0].message.content or "", "model": VISION_MODEL})

        # 2. Video / Audio -> Whisper transcription + text LLM
        if uploaded_file and (
            (uploaded_file.mimetype or "").startswith("video/")
            or (uploaded_file.mimetype or "").startswith("audio/")
        ):
            transcript = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=(uploaded_file.filename, uploaded_file.read(), uploaded_file.mimetype),
            )
            transcript_text = getattr(transcript, "text", str(transcript))
            user_prompt = (
                f"Attached media: {uploaded_file.filename}\n"
                f"Transcript:\n{transcript_text[:12000]}\n\n"
                f"Task: {message or 'Summarize this video/audio clearly.'}"
            )
            completion = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.4,
            )
            return jsonify({
                "reply": completion.choices[0].message.content or "",
                "model": f"{WHISPER_MODEL} + {TEXT_MODEL}",
            })

        # 3. Document / File -> extracted text + text LLM
        if uploaded_file:
            doc_text = extract_file_text(uploaded_file)
            if not doc_text:
                return jsonify({"error": f"Could not read text from {uploaded_file.filename}."}), 400
            user_prompt = (
                f"Attached file ({uploaded_file.filename}):\n{doc_text}\n\n"
                f"Task: {message or 'Summarize this document.'}"
            )
        else:
            user_prompt = message

        messages = [{"role": "system", "content": system_prompt}]
        for item in history[-8:]:
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})

        completion = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=messages,
            temperature=0.4,
        )
        return jsonify({"reply": completion.choices[0].message.content or "", "model": TEXT_MODEL})

    except Exception as exc:
        return jsonify({"error": f"MaxAI error: {exc}"}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
