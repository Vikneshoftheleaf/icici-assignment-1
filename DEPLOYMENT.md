# Vercel deployment

This project exposes the Flask application from `app.py`; Vercel serves files in
`public/` directly and runs the Python app as a function.

1. Import the project into Vercel (or deploy it with the Vercel CLI).
2. Set `GEMINI_API_KEY` and `FLASK_SECRET_KEY` in the Vercel project environment
   for each deployment target. Generate a strong signing key with
   `python -c "import secrets; print(secrets.token_hex(32))"`.
3. Optionally set `GEMINI_LIVE_MODEL` and `FACTSHEET_PATH`. The factsheet defaults
   to the bundled `kb_out/chunks.jsonl`.
4. Deploy. Do not upload `.env`; configure secrets in Vercel instead.

The app's profile and conversation history currently live in process memory.
Vercel can route requests to different instances or restart them, so chat context
is best-effort and is not durable across instances. Use shared persistent storage
before relying on conversation history in production.
