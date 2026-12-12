"""Flask web interface served through an ASGI adapter for Uvicorn."""

from __future__ import annotations

import json
import logging
import math
import os
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from a2wsgi import WSGIMiddleware
from flask import Flask, Response, jsonify, render_template, request, session, stream_with_context
from google import genai
from google.genai import types
from markdown_it import MarkdownIt

import assistant

logger = logging.getLogger(__name__)
MARKDOWN = MarkdownIt("default", {"html": False})

_SESSION_KEY = "assistant_session_id"
_STATE_TTL_SECONDS = 60 * 60 * 12
_MAX_HISTORY_ITEMS = 80
_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live")


def _event(name: str, payload: Any) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _live_system_instruction(profile: assistant.Profile | None, funds: list, market_views: dict) -> str:
    context = {
        "known_investor_profile": profile.model_dump() if profile else None,
        "funds": [assistant.compact(fund) for fund in funds],
        "market_views": market_views,
    }
    return (
        "You are an accurate, conversational mutual-fund information assistant for Indian investors. "
        "Answer the latest spoken request directly and use prior turns only when relevant. Adapt your "
        "answer to the question; do not force a standard recommendation format or recommend a fund when "
        "the user asks for a definition or factual explanation. Use simple words, distinguish facts from "
        "interpretation, and ask one focused follow-up only when essential information for a personal "
        "recommendation is missing. Ground fund-specific claims in the supplied context. Use only listed "
        "funds and figures; never invent live NAVs, returns, dates, guarantees, or citations. Fund returns "
        "are historical Growth-option CAGR, not promises. Use the supplied page and as_of fields when citing "
        "a fact; say when relevant data is unavailable. Debt and liquid funds have no capital guarantee. "
        "Make clear a specific suggestion is general information, not personalised financial advice. Speak "
        "naturally in concise sentences and do not read Markdown symbols aloud.\n\n"
        "Factsheet context (JSON):\n"
        + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    )


def create_app(config: dict[str, Any] | None = None) -> Flask:
    """Create an app; signed browser cookies point to per-process assistant state."""
    is_vercel = bool(os.environ.get("VERCEL"))
    secret_key = os.environ.get("FLASK_SECRET_KEY")
    if is_vercel and not secret_key:
        raise RuntimeError("Set FLASK_SECRET_KEY in the Vercel project environment.")

    static_folder = None if is_vercel else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "public", "static"
    )
    app = Flask(__name__, static_folder=static_folder)
    cookie_secure = os.environ.get("FLASK_COOKIE_SECURE")
    if cookie_secure is None:
        cookie_secure = "true" if is_vercel else "false"

    app.config.from_mapping(
        SECRET_KEY=secret_key or secrets.token_hex(32),
        FACTSHEET_PATH=assistant.FACTSHEET_PATH,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=cookie_secure.lower() == "true",
        PERMANENT_SESSION_LIFETIME=_STATE_TTL_SECONDS,
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    if config:
        app.config.update(config)

    state_store: dict[str, dict[str, Any]] = {}
    state_lock = threading.RLock()
    app.extensions["assistant_state_store"] = state_store

    try:
        funds, market_chunks = assistant.parse_funds(app.config["FACTSHEET_PATH"])
        market_views = assistant.build_market_views(market_chunks)
        knowledge_error = None
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        logger.exception("Could not load the assistant knowledge base")
        funds, market_views = [], {"equity": "", "debt": ""}
        knowledge_error = str(exc)

    app.extensions["assistant_funds"] = funds
    app.extensions["assistant_market_views"] = market_views
    app.extensions["assistant_knowledge_error"] = knowledge_error

    def current_state() -> tuple[str, dict[str, Any]]:
        sid = session.get(_SESSION_KEY)
        if not isinstance(sid, str) or len(sid) < 32:
            sid = secrets.token_urlsafe(32)
            session[_SESSION_KEY] = sid
        now = time.time()
        with state_lock:
            expired = [
                key for key, value in state_store.items()
                if now - value["updated_at"] > _STATE_TTL_SECONDS
            ]
            for key in expired:
                state_store.pop(key, None)
            state = state_store.setdefault(
                sid,
                {"profile": None, "history": [], "updated_at": now},
            )
            state["updated_at"] = now
        return sid, state

    @app.get("/")
    def index():
        _, state = current_state()
        history = [
            {
                **item,
                "html": MARKDOWN.render(item["text"]) if item["role"] == "assistant" else None,
            }
            for item in state["history"]
        ]
        return render_template(
            "index.html",
            history=history,
        )

    @app.get("/api/health")
    def health():
        if knowledge_error is not None:
            return jsonify(
                status="unavailable",
                fundCount=0,
                knowledgeBase="unavailable",
            ), 503
        return jsonify(
            status="ok",
            fundCount=len(funds),
            knowledgeBase="ready",
        )

    @app.post("/api/reset")
    def reset():
        sid = session.get(_SESSION_KEY)
        with state_lock:
            if isinstance(sid, str):
                state_store.pop(sid, None)
        # Rotate the opaque id so any in-flight request cannot repopulate this session.
        session[_SESSION_KEY] = secrets.token_urlsafe(32)
        return jsonify(reset=True)

    @app.post("/api/live-token")
    def live_token():
        if knowledge_error is not None:
            return jsonify(error="The knowledge base is unavailable."), 503
        if not assistant.GEMINI_API_KEY:
            return jsonify(error="Gemini is not configured for live voice."), 503

        _, state = current_state()
        with state_lock:
            profile = state["profile"].model_copy(deep=True) if state["profile"] else None
            history = [
                {"role": item["role"], "text": item["text"][-1600:]}
                for item in state["history"][-12:]
                if item.get("role") in ("user", "assistant")
                and isinstance(item.get("text"), str)
            ]
        if history and history[0]["role"] == "assistant":
            history = history[1:]

        live_config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=types.Content(
                parts=[types.Part(text=_live_system_instruction(profile, funds, market_views))]
            ),
        )
        now = datetime.now(timezone.utc)
        token_config = types.CreateAuthTokenConfig(
            uses=1,
            expire_time=now + timedelta(minutes=30),
            new_session_expire_time=now + timedelta(minutes=1),
            live_connect_constraints=types.LiveConnectConstraints(
                model=_LIVE_MODEL,
                config=live_config,
            ),
        )
        websocket_config = live_config.model_dump(
            exclude_none=True,
            by_alias=True,
            mode="json",
        )
        websocket_config["generationConfig"] = {
            "responseModalities": websocket_config.pop("responseModalities")
        }
        try:
            client = genai.Client(
                api_key=assistant.GEMINI_API_KEY,
                http_options={"api_version": "v1beta"},
            )
            token = client.auth_tokens.create(config=token_config)
            if not token.name:
                raise RuntimeError("Gemini did not return an ephemeral Live API token.")
        except Exception:
            logger.exception("Could not create a Gemini Live API token")
            return jsonify(error="Could not start live voice. Please try again."), 503

        response = jsonify(
            token=token.name,
            model=_LIVE_MODEL,
            config=websocket_config,
            history=history,
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/api/live-history")
    def live_history():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Invalid voice transcript."), 400
        user_text = payload.get("userText", "")
        assistant_text = payload.get("assistantText", "")
        response_seconds = payload.get("responseSeconds")
        if not isinstance(user_text, str) or not isinstance(assistant_text, str):
            return jsonify(error="Invalid voice transcript."), 400
        if response_seconds is not None and (
            isinstance(response_seconds, bool)
            or not isinstance(response_seconds, (int, float))
            or not math.isfinite(response_seconds)
            or response_seconds < 0
            or response_seconds > 3600
        ):
            return jsonify(error="Invalid response time."), 400
        user_text, assistant_text = user_text.strip(), assistant_text.strip()
        if not user_text and not assistant_text:
            return jsonify(error="Voice transcript is empty."), 400
        if len(user_text) > 4000 or len(assistant_text) > 8000:
            return jsonify(error="Voice transcript is too long."), 400

        _, state = current_state()
        with state_lock:
            if user_text:
                state["history"].append({"role": "user", "text": user_text})
            if assistant_text:
                assistant_entry = {"role": "assistant", "text": assistant_text}
                if response_seconds is not None:
                    assistant_entry["response_seconds"] = round(response_seconds, 1)
                state["history"].append(assistant_entry)
            state["history"] = state["history"][-_MAX_HISTORY_ITEMS:]
            state["updated_at"] = time.time()
        return jsonify(saved=True)

    @app.post("/api/chat")
    def chat():
        if knowledge_error is not None:
            return jsonify(error="The knowledge base is unavailable."), 503

        payload = request.get_json(silent=True)
        message = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(message, str) or not message.strip():
            return jsonify(error="Enter a message before sending."), 400
        message = message.strip()
        if len(message) > 4000:
            return jsonify(error="Messages must be 4,000 characters or fewer."), 400

        client = app.config.get("GENAI_CLIENT")
        if client is None:
            api_key = assistant.GEMINI_API_KEY
            if not api_key:
                return jsonify(error="Gemini is not configured for this service."), 503
            try:
                client = genai.Client(api_key=api_key)
            except Exception:
                logger.exception("Could not initialize Gemini client")
                return jsonify(error="The recommendation service is unavailable."), 503

        _, state = current_state()
        with state_lock:
            previous = state["profile"].model_copy(deep=True) if state["profile"] else None
            previous_messages = [
                {"role": item["role"], "text": item["text"]}
                for item in state["history"][-12:]
            ]

        @stream_with_context
        def generate():
            started_at = time.perf_counter()
            try:
                yield _event("status", {"state": "thinking"})
                profile = assistant.extract_profile(client, message, previous)
                state["history"].append({"role": "user", "text": message})

                has_profile = any(value is not None for value in profile.model_dump().values())
                work_profile = profile.model_copy(deep=True)
                if has_profile:
                    state["profile"] = profile.model_copy(deep=True)
                    assumptions = assistant.apply_defaults(work_profile)
                    picks, notes = assistant.shortlist(
                        work_profile,
                        funds,
                        top_n=assistant.SHORTLIST_TOP_N,
                        max_per_bucket=assistant.MAX_FUNDS_PER_BUCKET,
                    )
                    market_view = assistant.pick_market_view(market_views, picks)
                else:
                    assumptions, picks, notes, market_view = [], [], [], ""
                conversation_history = previous_messages + [{"role": "user", "text": message}]
                yield _event(
                    "profile",
                    {"profile": work_profile.model_dump(), "assumptions": assumptions},
                )
                yield _event("status", {"state": "streaming"})

                response_parts = []
                for chunk in assistant.recommend(
                    client,
                    work_profile,
                    assumptions,
                    picks,
                    notes,
                    market_view,
                    conversation_history,
                ):
                    text = getattr(chunk, "text", None) or ""
                    if text:
                        response_parts.append(text)
                        yield _event("text", text)

                answer = "".join(response_parts)
                normalized_answer = answer.strip().strip("#*`_ \t\r\n").casefold()
                if not answer.strip() or normalized_answer == "formatted answer":
                    logger.warning("Gemini returned an incomplete recommendation")
                    yield _event(
                        "error",
                        {"message": "The assistant returned an incomplete response. Please try again."},
                    )
                    return
                response_seconds = round(time.perf_counter() - started_at, 1)
                if answer:
                    state["history"].append(
                        {"role": "assistant", "text": answer, "response_seconds": response_seconds}
                    )
                    yield _event("rendered", MARKDOWN.render(answer))
                state["history"] = state["history"][-_MAX_HISTORY_ITEMS:]
                state["updated_at"] = time.time()
                yield _event("status", {"state": "complete"})
                yield _event(
                    "done",
                    {"complete": True, "responseSeconds": response_seconds},
                )
            except Exception:
                logger.exception("Assistant response failed")
                yield _event("status", {"state": "error"})
                yield _event(
                    "error",
                    {"message": "The assistant could not complete this response. Please try again."},
                )

        return Response(
            generate(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
asgi_app = WSGIMiddleware(app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        asgi_app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )
