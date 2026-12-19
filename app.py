import os
from flask import Flask, render_template, request, jsonify
from google import genai

app = Flask(__name__)

api_key = (os.environ.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing or empty.")

client = genai.Client(api_key=api_key)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"response": "Please type a message."}), 400

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=user_message,
        )
        return jsonify({"response": response.text})
    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)