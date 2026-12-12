# Project Plan

**Status**: Approved
**Created**: 2026-12-12
**Mode**: AUGMENT

---

## 1. Project Overview

**Goal**: Add a presentation-quality browser chat interface and a Flask API around the existing ICICI mutual-fund assistant. The API will preserve `assistant.py` profile extraction, follow-up profile updates, deterministic fund filtering/ranking, factsheet-based context, and streamed Gemini responses instead of creating a disconnected application.

**App Type**: SPA + API

**API Login**: No

**Mode**: AUGMENT

**Deployment Plan**: No deployment plan found

---

## 2. Backend — Flask

| Component | Technology |
|-----------|-----------|
| **Language** | Python |
| **Runtime** | CPython |
| **Package Manager** | pip |
| **Test Runner** | pytest |
| **Mocking Library** | unittest.mock |
| **Test Command** | pytest |

The Flask backend will reuse the existing modules and functions in `assistant.py` and `kb.py`; it will not duplicate the recommendation or profile logic.

Core integration points:
- Load recommendable funds from `kb_out/chunks.jsonl` through `assistant.parse_funds(...)`.
- Build market views through `assistant.build_market_views(...)`.
- Extract follow-up profiles through `assistant.extract_profile(...)`, preserving the previous raw profile supplied by the session.
- Apply defaults and shortlist funds through `assistant.apply_defaults(...)`, `assistant.shortlist(...)`, and `assistant.pick_market_view(...)`.
- Stream Gemini recommendation text through `assistant.recommend(...)`.
- Keep a session-scoped profile and chat history in a server-side in-memory mapping keyed by an opaque browser-session identifier stored in a signed Flask session cookie. This state is not shared across browser sessions and is cleared by reset/profile reset or session expiry.

---

## 3. Frontend — Flask-Rendered Web UI

| Component | Technology |
|-----------|-----------|
| **Language** | HTML, CSS, JavaScript |
| **Framework** | Flask templates with Jinja2 |
| **Package Manager** | pip (shared with Flask backend) |
| **Test Runner** | pytest |
| **Mocking Library** | unittest.mock |
| **Test Command** | pytest |

Flask will render the browser UI from Jinja2 templates, keeping the application and existing assistant integration in Python without Streamlit or a separate JavaScript framework. A small amount of browser JavaScript will submit chat messages, read the streamed response, update the current profile view, and expose loading/error and reset states. Follow-up prompts update the current investor profile through the same Flask application.

---

## 4. Services Required

| Azure Service | Role in App | Environment Variable | Default Value (Local) | Classification |
|---------------|------------|---------------------|----------------------|----------------|
| No Azure data/store service required | Local read-only knowledge base and session-scoped in-memory state | `GEMINI_API_KEY` / `FACTSHEET_PATH` | `.env` / `kb_out/chunks.jsonl` | Essential |

Profile and chat history are intentionally ephemeral and browser-session-scoped. No database, Blob Storage, Queue Storage, cache, or service-associated storage account is required.

---

## 5. Prerequisites

### Run

| Tool | Service(s) | Installed | Version |
|------|------------|-----------|---------|
| Python | assistant-api | ✅ | 3.13.14 |
| pip | assistant-api | ✅ | 26.2.1 |

### Debug

| Tool | Service(s) | Installed | Version |
|------|------------|-----------|---------|
| Python | assistant-api | ✅ | 3.13.14 |
| pytest | assistant-api | ❓ | Not confirmed |
| ms-python.python | assistant-api | ❓ | VS Code extension not confirmed |

---

## 6. Design System & UI

**Component Library**: Pico.css

**Style Direction**: Calm, trustworthy financial console with high-contrast information hierarchy, restrained teal and navy tones, restrained elevation, and scannable chat content. Use semantic HTML and Pico.css rather than a React component library.

**Typography**: Segoe UI Variable, Segoe UI, system-ui

### Color Palette

| Token | Hex | Usage |
|-------|-----|-------|
| `primary` | `#005F73` | Primary send/reset actions and active chat controls |
| `accent`  | `#CFAE63` | Investor profile highlights and fund emphasis |
| `surface` | `#F5F7F8` | Assistant page background and quiet panels |
| `text`    | `#14252B` | Chat copy, fund names, and profile values |
| `muted`   | `#60757B` | Timestamps, assumptions, disclaimers, and helper text |
| `border`  | `#D5DEE1` | Composer, cards, dividers, and input borders |

### Pages

| Page | Route | Purpose | Layout |
|------|-------|---------|--------|
| Mutual Fund Assistant | `/` | Chat with the investor assistant, review the current profile, stream Gemini recommendations, and reset session state | header, sidebar, main, card-list, form, actions |

### Sample Content

Mutual Fund Assistant — investor chat:

| Speaker | Message | Profile/State |
|---------|---------|---------------|
| Investor | I want a 3-year investment of ₹100,000 and I prefer moderate risk. | 3 years · Moderate · ₹100,000 · SIP |
| Assistant | For a three-year horizon, consider diversified debt and balanced funds, then review the shortlist assumptions. | Streaming complete |
| Investor | Make it a one-time investment. | Mode: Lumpsum |

Profile:
`Goal: Wealth creation · Horizon: 3 years · Risk: Moderate · Mode: SIP · Amount: ₹100,000 per month`

Reset action: `Reset profile`
Chat state: `Streaming Gemini recommendation…`

---

## 7. Project Structure

```
.
├── assistant.py
├── kb.py
├── requirements.txt
├── icici-funds.pdf
├── kb_out/
│   ├── chunks.jsonl
│   └── funds.json
├── app.py
├── templates/
│   └── index.html
├── static/
│   ├── app.css
│   └── app.js
└── tests/
    ├── test_assistant_integration.py
    └── test_chat_routes.py
```

---

## 8. Route Definitions

| # | Method | Path | Description | Request Body | Response Body | Status Codes |
|---|--------|------|-------------|-------------|--------------|-------------|
| 1 | GET | `/api/health` | Health and knowledge-base readiness | — | `{ "status": "ok", "fundCount": 0, "knowledgeBase": "ready" }` | 200, 503 |
| 2 | POST | `/api/chat` | Update the session profile and stream a Gemini-backed recommendation | `{ "message": "string" }` | Server-Sent Events with text and profile/status events | 200, 400, 503 |
| 3 | POST | `/api/reset` | Clear the current browser session's profile and chat history | — | `{ "reset": true }` | 200 |
| 4 | GET | `/` | Render the Jinja2 chat page from Flask | — | Server-rendered HTML with Flask-served static assets | 200 |

---

## 9. Next Steps

1. Run **azure-project-scaffold** to execute this plan
2. Verify the Flask-rendered chat page, streamed chat route, profile updates, and reset behavior against the existing assistant
3. Run **azure-debug-plan** → **azure-debug-generate** for Docker emulators and VS Code debugging
4. Run the **azure-deploy** agent when ready; it uses **azure-app-onboard** for architecture, cost estimation, IaC generation, provisioning, and health verification
