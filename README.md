# Flask AI Chat Application (Groq API)

A lightweight, full-stack web chatbot built with **Python**, **Flask**, **Gunicorn**, and the **Groq API** (`openai/gpt-oss-120b`) using the OpenAI-compatible Python SDK. Deployed live on **Render** with secure environment-variable management.

**Live Demo:** [https://flask-gemini-chat-hle5.onrender.com](https://flask-gemini-chat-hle5.onrender.com)  
*(Note: Hosted on Render's free tier—if the app has been idle, the first request may take 30–60 seconds to wake up.)*

## Tech Stack
- **Backend:** Python, Flask, Gunicorn
- **LLM Provider:** Groq API (`openai/gpt-oss-120b`) via the `openai` SDK
- **Frontend:** HTML, CSS, JavaScript (`templates/index.html`)
- **Deployment:** Render (HTTPS, environment-based secret management)

## Features
- Real-time chat interface accessible on desktop and mobile browsers
- OpenAI-compatible API integration (`https://api.groq.com/openai/v1`) for fast LLM inference
- Secure API key handling via environment variables (no hardcoded credentials)
- Input validation and structured JSON error handling

## Project Structure
```text
├── app.py              # Flask server and Groq API integration
├── requirements.txt    # Python dependencies (flask, openai, gunicorn)
├── templates/
│   └── index.html      # Frontend chat UI
└── README.md           # Project documentation
