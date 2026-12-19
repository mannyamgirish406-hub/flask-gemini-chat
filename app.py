import os
from flask import Flask, render_template, request, jsonify
from openai import OpenAI

app = Flask(__name__)

api_key = (os.environ.get("GROQ_API_KEY") or "").strip().strip('"').strip("'")
if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing or empty.")

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
)

MODEL_ID = (os.environ.get("GROQ_MODEL_ID") or "llama-3.1-8b-instant").strip()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = (request.json or {}).get("message", "").strip()
    if not user_message:
        return jsonify({"response": "Please type a message."}), 400

    try:
        completion = client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "user", "content": user_message}],
        )
        reply = completion.choices[0].message.content or ""
        return jsonify({"response": reply})
    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)