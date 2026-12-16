# ICICI Mutual Fund RAG Assistant

An evidence-grounded mutual fund recommendation web app built with Flask, Uvicorn, Google Gemini, and a JSONL knowledge base generated from an ICICI Prudential factsheet PDF.

The app does not query a vector database at runtime. It converts the factsheet into structured fund records and source chunks, loads those chunks into memory, shortlists funds deterministically, and sends the verified context to Gemini for a cited answer.

## Features

- Conversational investor profile collection and follow-up memory
- Deterministic fund filtering and ranking
- Gemini-powered recommendation and live conversation modes
- Sentence-level source citations linked to the original factsheet chunks
- Streaming SSE responses
- Flask health, source, reset, and chat endpoints
- Local Uvicorn and Vercel deployment support

## Repository layout

```text
app.py                 Flask routes and ASGI entry point
assistant.py           Profile extraction, fund ranking, and Gemini generation
kb.py                  Factsheet PDF extraction and knowledge-base builder
icici-funds.pdf        Source factsheet PDF
kb_out/                Generated structured knowledge-base files
templates/index.html   Web interface
public/static/         Browser assets
tests/                 Pytest coverage
vercel.json            Vercel function configuration
DEPLOYMENT.md          Deployment notes
requirements.txt       Python dependencies
```

## Prerequisites

- Python 3.11 or newer (Python 3.13 is used by the included environment)
- A Google Gemini API key
- Git

## 1. Clone the repository

```bash
git clone https://github.com/Vikneshoftheleaf/icici-assignment-1.git
cd icici-assignment-1
```

## 2. Create a virtual environment

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If script execution is disabled, use:

```powershell
.venv\Scripts\activate.bat
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Configure environment variables

Copy the template and edit it:

```bash
cp .env.example .env
```

On Windows PowerShell, use:

```powershell
Copy-Item .env.example .env
```

The resulting `.env` should contain:

```dotenv
GEMINI_API_KEY=your-gemini-api-key
FLASK_SECRET_KEY=replace-with-a-random-secret

# Optional model and ranking settings
EXTRACT_MODEL=gemini-3.5-flash-lite
ANSWER_MODEL=gemini-3.5-flash-lite
GEMINI_LIVE_MODEL=gemini-4-live
GEMINI_MODEL=gemini-3.5-flash

FACTSHEET_PATH=kb_out/chunks.jsonl
SHORTLIST_TOP_N=8
MAX_FUNDS_PER_BUCKET=3

# Optional local server settings
HOST=127.0.0.1
PORT=8000
```

Generate a Flask signing key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

`GEMINI_API_KEY` is accepted by all modules. `GOOGLE_API_KEY` is also supported as a fallback.

Do not commit `.env`. The repository `.gitignore` already excludes environment files.

## 4. Build or reuse the knowledge base

A ready-to-use knowledge base is included at `kb_out/chunks.jsonl`. To serve the app immediately, skip to step 5.

To regenerate the knowledge base from the bundled PDF:

```bash
# Extract fund fields without Gemini
python kb.py extract

# Fill extraction gaps and validate returns using Gemini
python kb.py fix

# Generate market-outlook chunks from PDF pages 5-13
python kb.py outlook

# Build the final JSONL consumed by assistant.py
python kb.py chunk
```

The pipeline produces:

| File | Purpose |
|---|---|
| `kb_out/funds_raw.json` | Raw PDF extraction |
| `kb_out/fixes/*.json` | Cached Gemini corrections |
| `kb_out/funds.json` | Merged and normalized fund data |
| `kb_out/outlook/p*.json` | Market-outlook summaries |
| `kb_out/chunks.jsonl` | Runtime factsheet consumed by the app |

`fix` and `outlook` make Gemini API calls and may take several minutes because `kb.py` adds delays and retry backoff.

### Replacing the PDF

To reproduce this architecture with your own factsheet:

1. Replace `icici-funds.pdf` with the new PDF.
2. Keep the PDF page layout compatible, or update the parsing logic in `kb.py`.
3. Update `AS_OF` in `kb.py` to the factsheet date.
4. Update the outlook page range and glossary pages in `kb.py` if their locations differ.
5. Inspect `python kb.py extract` output before running `fix`.
6. Run `extract`, `fix`, `outlook`, and `chunk` again.

The extraction logic is layout-specific. A visually redesigned PDF may require new PyMuPDF coordinates or text patterns in `kb.py`.

## 5. Serve the app locally

```bash
python app.py
```

Open `http://127.0.0.1:8000`.

You can also run the Uvicorn entry point directly:

```bash
uvicorn app:asgi_app --host 127.0.0.1 --port 8000 --reload
```

Check readiness:

```bash
curl http://127.0.0.1:8000/api/health
```

A ready service returns HTTP 200 with:

```json
{"fundCount": 81, "knowledgeBase": "ready", "status": "ok"}
```

The exact fund count depends on `kb_out/chunks.jsonl`.

## 6. Run the CLI assistant

You can test the recommendation pipeline without the web interface:

```bash
python assistant.py
```

Or point it at another knowledge file:

```bash
python assistant.py path/to/chunks.jsonl
```

Enter prompts interactively. Example:

```text
I can invest Rs 10,000 per month for 5 years and I have moderate risk tolerance.
```

## 7. Run tests

```bash
pytest -q
```

The tests cover the assistant pipeline and Flask routes, including source citations and response streaming.

## Environment reference

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `GEMINI_API_KEY` | Yes | none | Gemini API authentication |
| `GOOGLE_API_KEY` | No | fallback | Alternative Gemini API variable |
| `FLASK_SECRET_KEY` | Locally optional | generated per process | Signs session cookies; set permanently in production |
| `EXTRACT_MODEL` | No | `gemini-3.5-flash-lite` | Profile extraction model |
| `ANSWER_MODEL` | No | `gemini-3.5-flash-lite` | Recommendation model |
| `GEMINI_LIVE_MODEL` | No | `gemini-4-live` | Live conversation model |
| `GEMINI_MODEL` | No | `gemini-3.5-flash` | Knowledge-base repair model |
| `FACTSHEET_PATH` | No | `kb_out/chunks.jsonl` | Runtime knowledge file |
| `SHORTLIST_TOP_N` | No | `8` | Maximum funds sent for recommendation |
| `MAX_FUNDS_PER_BUCKET` | No | `3` | Maximum funds selected from one category |
| `HOST` | No | `127.0.0.1` | Local server bind address |
| `PORT` | No | `8000` | Local server port |
| `FLASK_COOKIE_SECURE` | No | `true` on Vercel, otherwise `false` | Secure session-cookie flag |

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web chat interface |
| GET | `/api/health` | Knowledge-base readiness |
| POST | `/api/chat` | Streaming recommendation response |
| POST | `/api/live-token` | Ephemeral live-session token |
| POST | `/api/reset` | Clear conversation state |
| GET | `/api/sources/<source_id>` | Read the exact cited source chunk |

## Deploy with Vercel

The repository includes `vercel.json` and an ASGI-wrapped Flask app.

1. Import the GitHub repository into Vercel.
2. Set these environment variables for each deployment target:
   - `GEMINI_API_KEY`
   - `FLASK_SECRET_KEY`
3. Optionally set `GEMINI_LIVE_MODEL`, `ANSWER_MODEL`, `EXTRACT_MODEL`, or `FACTSHEET_PATH`.
4. Deploy.

`kb_out/chunks.jsonl` is included by `vercel.json`. The PDF is excluded from the serverless bundle.

See [DEPLOYMENT.md](./DEPLOYMENT.md) for deployment notes and session-storage limitations.

## Current limitations

- Chat and profile state are stored in process memory and are not shared between server instances.
- The signed browser session does not make conversation history durable across Vercel restarts or restarts of the local process.
- The market-specific knowledge extraction is tailored to this PDF and factsheet layout.
- Gemini output is validated and can fall back to a grounded deterministic response.
- Mutual-fund recommendations are informational and should not replace advice from a qualified financial adviser.
