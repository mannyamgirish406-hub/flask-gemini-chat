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
        uploaded = request.files.get("file")
    else:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        uploaded = None

    if not message and not uploaded:
        return jsonify({"error": "Enter a prompt or attach a photo, file, or video."}), 400

    system_prompt = (
        "You are MaxAI, a sharp, helpful multimodal AI assistant. "
        "Respond clearly using Markdown, headings, lists, and syntax-highlighted code blocks."
    )

    try:
        # 1. Photo -> Vision model
        if uploaded and (uploaded.mimetype or "").startswith("image/"):
            b64_img = base64.b64encode(uploaded.read()).decode("utf-8")
            completion = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": message or "Analyze this image clearly."},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{uploaded.mimetype};base64,{b64_img}"},
                            },
                        ],
                    },
                ],
                temperature=0.35,
            )
            return jsonify({"reply": completion.choices[0].message.content or "", "model": VISION_MODEL})

        # 2. Video / Audio -> Whisper transcription + reasoning model
        if uploaded and (
            (uploaded.mimetype or "").startswith("video/")
            or (uploaded.mimetype or "").startswith("audio/")
        ):
            transcript = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=(uploaded.filename or "media.mp4", uploaded.read(), uploaded.mimetype or "video/mp4"),
            )
            transcript_text = getattr(transcript, "text", str(transcript))
            prompt = (
                f"Attached media: {uploaded.filename}\n\n"
                f"Audio Transcript:\n{transcript_text[:12000]}\n\n"
                f"Request: {message or 'Summarize the key points from this video.'}"
            )
            completion = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.35,
            )
            return jsonify({
                "reply": completion.choices[0].message.content or "",
                "model": f"{WHISPER_MODEL} + {TEXT_MODEL}",
            })

        # 3. Document / File -> Extracted text + reasoning model
        if uploaded:
            doc_text = extract_file_text(uploaded)
            if not doc_text:
                return jsonify({"error": f"Could not read text from {uploaded.filename}."}), 400
            prompt = (
                f"Attached file: {uploaded.filename}\n\n"
                f"Content:\n{doc_text}\n\n"
                f"Request: {message or 'Summarize and highlight key takeaways from this file.'}"
            )
        else:
            prompt = message

        completion = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.35,
        )
        return jsonify({"reply": completion.choices[0].message.content or "", "model": TEXT_MODEL})

    except Exception as exc:
        return jsonify({"error": f"MaxAI backend error: {exc}"}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
