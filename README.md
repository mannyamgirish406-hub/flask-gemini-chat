# MaxAI

A multimodal AI chat web application and installable Progressive Web App (PWA) built with **Python**, **Flask**, and **Groq APIs**, featuring a custom **M** brand mark, animated thinking indicator, and full-screen mobile layout.

- **Live Demo:** https://flask-gemini-chat-hle5.onrender.com
- **Repository:** https://github.com/mannyamgirish406-hub/flask-gemini-chat

## Features
- **Conversational AI:** Text, reasoning, and syntax-highlighted Markdown responses (tables, lists, code blocks).
- **Multimodal Inputs:**
  - **Photos & Live Camera:** Visual analysis via `qwen/qwen3.8-27b` (`capture="environment"` on mobile).
  - **Documents & Code:** PDF text extraction (`pypdf`) and plain-text/code files.
  - **Video & Audio:** Speech transcription via `whisper-large-v3-turbo` followed by summarization/Q&A.
- **Voice Input:** Browser Web Speech API (`en-IN`) dictation in the composer.
- **Workspace UI:** Slide-out drawer, chat search, pinned chats, notebooks (`localStorage`), and draft new-chat behavior that avoids cluttering history before a message is sent.
- **Installable PWA:** Standalone viewport (`100dvh` + safe-area insets), service worker (`/sw.js`), manifest (`/static/manifest.json`), and dynamically generated **M** app icons (`/icon-192.png`, `/icon-512.png`).

## Tech Stack
- **Backend:** Flask, Gunicorn, OpenAI Python SDK (pointed at Groq's OpenAI-compatible endpoint), `pypdf`, `Pillow`
- **Frontend:** Vanilla HTML/CSS/JS, Marked.js, Highlight.js, PWA Service Worker
- **Hosting:** Render

## Environment Variables
| Variable | Description | Example |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | Required Groq API key | `gsk_...` |
| `GROQ_MODEL_ID` | Optional default text/reasoning model | `openai/gpt-oss-120b` |

## Local Setup
```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
gunicorn app:app
