import base64
import os
import uuid
from flask import Flask, jsonify, render_template, request, session
from openai import OpenAI
from pypdf import PdfReader

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "nitro-ai-dev-secret")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TEXT_MODEL = os.environ.get("GROQ_MODEL_ID", "openai/gpt-oss-120b")
VISION_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3-turbo"

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

# Per-session history: {session_id: [{"role": "user"|"assistant", "content": str}]}
CHAT_HISTORY = {}
MAX_HISTORY_TURNS = 10


def get_history():
    sid = session.get("sid")
    if not sid:
        sid = str(uuid.uuid4())
        session["sid"] = sid
    return CHAT_HISTORY.setdefault(sid, [])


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
    return raw.decode("utf-8", errors="ignore")[:15000].strip()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/reset", methods=["POST"])
def reset():
    sid = session.get("sid")
    if sid and sid in CHAT_HISTORY:
        CHAT_HISTORY[sid] = []
    return jsonify({"status": "cleared"})


@app.route("/chat", methods=["POST"])
def chat():
    if not GROQ_API_KEY:
        return jsonify({"error": "GROQ_API_KEY is not configured in environment variables."}), 500

    if request.content_type and "multipart/form-data" in request.content_type:
        message = (request.form.get("message") or "").strip()
        uploaded_file = request.files.get("file")
    else:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        uploaded_file = None

    if not message and not uploaded_file:
        return jsonify({"error": "Enter a prompt or attach a photo, file, or video."}), 400

    history = get_history()
    system_prompt = (
        "You are Nitro.Ai, a fast, helpful Gemini-style AI assistant. "
        "Use clear Markdown, bullet points, and syntax-highlighted code blocks when appropriate."
    )

    try:
        # 1) Photo -> Groq Vision
        if uploaded_file and (uploaded_file.mimetype or "").startswith("image/"):
            mime = uploaded_file.mimetype
            img_bytes = uploaded_file.read()
            if len(img_bytes) > 20 * 1024 * 1024:
                return jsonify({"error": "Image exceeds Groq's 20 MB limit."}), 400
            b64_img = base64.b64encode(img_bytes).decode("utf-8")
            prompt_text = message or "Analyze this image clearly and concisely."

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
                                "image_url": {"url": f"data:{mime};base64,{b64_img}"},
                            },
                        ],
                    },
                ],
                temperature=0.4,
            )
            reply = completion.choices[0].message.content or ""
            history.append({"role": "user", "content": f"[Photo: {uploaded_file.filename}] {prompt_text}"})
            history.append({"role": "assistant", "content": reply})
            return jsonify({"reply": reply, "model": VISION_MODEL})

        # 2) Video / Audio -> Whisper transcription + TEXT_MODEL
        if uploaded_file and (
            (uploaded_file.mimetype or "").startswith("video/")
            or (uploaded_file.mimetype or "").startswith("audio/")
        ):
            media_bytes = uploaded_file.read()
            transcript = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=(uploaded_file.filename, media_bytes, uploaded_file.mimetype),
            )
            transcript_text = getattr(transcript, "text", str(transcript)).strip()
            user_prompt = message or "Summarize this video/audio and list key takeaways."
            combined_user = (
                f"Attached media: {uploaded_file.filename}\n"
                f"Transcript:\n{transcript_text[:12000]}\n\n"
                f"Request: {user_prompt}"
            )
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(history[-MAX_HISTORY_TURNS:])
            messages.append({"role": "user", "content": combined_user})

            completion = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=messages,
                temperature=0.4,
            )
            reply = completion.choices[0].message.content or ""
            history.append({"role": "user", "content": f"[Video: {uploaded_file.filename}] {user_prompt}"})
            history.append({"role": "assistant", "content": reply})
            return jsonify({"reply": reply, "model": f"{WHISPER_MODEL} + {TEXT_MODEL}"})

        # 3) Document / File -> extracted text + TEXT_MODEL
        if uploaded_file:
            doc_text = extract_file_text(uploaded_file)
            if not doc_text:
                return jsonify({"error": f"Could not read text from {uploaded_file.filename}."}), 400
            user_prompt = message or "Summarize this file and highlight key points."
            combined_user = (
                f"Attached file: {uploaded_file.filename}\n"
                f"Content:\n{doc_text}\n\n"
                f"Request: {user_prompt}"
            )
            history_label = f"[File: {uploaded_file.filename}] {user_prompt}"
        else:
            combined_user = message
            history_label = message

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history[-MAX_HISTORY_TURNS:])
        messages.append({"role": "user", "content": combined_user})

        completion = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=messages,
            temperature=0.4,
        )
        reply = completion.choices[0].message.content or ""
        history.append({"role": "user", "content": history_label})
        history.append({"role": "assistant", "content": reply})
        return jsonify({"reply": reply, "model": TEXT_MODEL})

    except Exception as exc:
        return jsonify({"error": f"Nitro.Ai backend error: {exc}"}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
