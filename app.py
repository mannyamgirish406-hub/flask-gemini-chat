import base64
import io
import os
from flask import Flask, jsonify, render_template, request, send_from_directory
from openai import OpenAI
from PIL import Image, ImageDraw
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


def _build_m_icon(size: int) -> bytes:
    img = Image.new("RGBA", (size, size), (15, 16, 18, 255))
    draw = ImageDraw.Draw(img)
    pad = int(size * 0.12)
    radius = int(size * 0.24)
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(24, 27, 36, 255),
        outline=(129, 140, 248, 255),
        width=max(2, size // 48),
    )

    left = size * 0.26
    right = size * 0.74
    top = size * 0.28
    bottom = size * 0.74
    mid_y = size * 0.56
    stroke = max(6, int(size * 0.085))

    points = [
        (left, bottom),
        (left, top),
        (size * 0.5, mid_y),
        (right, top),
        (right, bottom),
    ]
    draw.line(points, fill=(129, 140, 248, 255), width=stroke, joint="curve")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/icon-192.png")
def icon_192():
    return _build_m_icon(192), 200, {"Content-Type": "image/png"}


@app.route("/icon-512.png")
def icon_512():
    return _build_m_icon(512), 200, {"Content-Type": "image/png"}


@app.route("/sw.js")
def service_worker():
    return send_from_directory("static", "sw.js", mimetype="application/javascript")


@app.route("/chat", methods=["POST"])
def chat():
    if not GROQ_API_KEY:
        return jsonify({"error": "GROQ_API_KEY is not configured."}), 500

    if request.content_type and "multipart/form-data" in request.content_type:
        message = (request.form.get("message") or "").strip()
        uploaded = request.files.get("file")
        selected_model = (request.form.get("model") or "").strip()
    else:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        uploaded = None
        selected_model = (data.get("model") or "").strip()

    if not message and not uploaded:
        return jsonify({"error": "Enter a prompt or attach a photo, file, or video."}), 400

    active_text_model = selected_model if selected_model else TEXT_MODEL

    system_prompt = (
        "You are MaxAI, a sharp, helpful AI assistant. "
        "Respond clearly with clean Markdown, lists, tables, and syntax-fenced code blocks."
    )

    try:
        # Photo / Camera -> Groq Vision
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

        # Video / Audio -> Whisper transcription + LLM reasoning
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
                model=active_text_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
            )
            return jsonify(
                {
                    "reply": completion.choices[0].message.content or "",
                    "model": f"{WHISPER_MODEL} + {active_text_model}",
                }
            )

        # Document / File -> extracted text + LLM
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
            model=active_text_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        return jsonify(
            {
                "reply": completion.choices[0].message.content or "",
                "model": active_text_model,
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
