"""Flask web interface served through an ASGI adapter for Uvicorn."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from html import escape
from typing import Any
from urllib.parse import unquote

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
_SOURCE_PATTERN = re.compile(r"\[{1,2}source:([^\]]+)\]{1,2}", re.IGNORECASE)
_BARE_SOURCE_PATTERN = re.compile(r"\[\[([a-z0-9-]+::[a-z0-9_]+)\]\]", re.IGNORECASE)
_INTERNAL_BLOCK_PATTERN = re.compile(
    r"\[\[(?:user|profile|shortlist|timing)\s*:[\s\S]*?\]\]",
    re.IGNORECASE,
)


def _event(name: str, payload: Any) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _clean_generated_answer(answer: str) -> str:
    answer = _INTERNAL_BLOCK_PATTERN.sub("", answer)
    answer = re.sub(
        r"\[\[(?:system\s+note|user(?:\s+profile)?)\]\]",
        "",
        answer,
        flags=re.IGNORECASE,
    )
    answer = re.sub(
        r"(?im)^\s*\[(?:profile|shortlist|assumed|timing)\].*(?:\r?\n|$)",
        "",
        answer,
    )
    return answer.strip()


def _render_answer(
    answer: str,
    sources: dict[str, dict],
    allowed_source_ids: set[str] | None = None,
) -> str:
    source_numbers: dict[str, int] = {}
    citation_tokens: dict[str, str] = {}

    def citation(match: re.Match) -> str:
        replacements = []
        for source_id in re.split(r"\s*[,;]\s*", match.group(1).strip()):
            source_id = source_id.strip()
            source = sources.get(source_id)
            if source is None or (
                allowed_source_ids is not None and source_id not in allowed_source_ids
            ):
                continue
            if source_id not in source_numbers:
                source_numbers[source_id] = len(source_numbers) + 1
            number = source_numbers[source_id]
            token = f"CITATIONTOKEN{number}END"
            citation_tokens[token] = (
                f'<button class="citation-marker" type="button" '
                f'data-source="{escape(source_id, quote=True)}">[S{number}]</button>'
            )
            replacements.append(token)
        return " ".join(replacements)

    def bare_source(match: re.Match) -> str:
        source_id = match.group(1)
        if source_id not in sources or (
            allowed_source_ids is not None and source_id not in allowed_source_ids
        ):
            return ""
        return f"[[source:{source_id}]]"

    answer = _BARE_SOURCE_PATTERN.sub(bare_source, answer)
    rendered = MARKDOWN.render(_SOURCE_PATTERN.sub(citation, answer))
    for token, marker in citation_tokens.items():
        rendered = rendered.replace(token, marker)
    if not source_numbers:
        return rendered

    items = []
    for source_id, number in source_numbers.items():
        source = sources[source_id]
        kind = (source.get("kind") or "factsheet").replace("_", " ").title()
        fund = source.get("fund") or "Factsheet"
        pages = source.get("pages") or []
        page_label = f" · p{pages[0]}" if pages else ""
        label = f"{fund} · {kind}{page_label}"
        items.append(
            f'<li><button type="button" class="source-link" '
            f'data-source="{escape(source_id, quote=True)}">'
            f'[S{number}] {escape(label)}</button></li>'
        )
    return (
        rendered
        + '<div class="answer-sources"><span>Sources</span><ol>'
        + "".join(items)
        + "</ol></div>"
    )


def _cite_live_answer(answer: str, funds: list[dict], sources: dict[str, dict]) -> tuple[str, set[str]]:
    allowed_source_ids: set[str] = set()
    cited_sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        mentioned = [
            fund
            for fund in funds
            if fund.get("name") and fund["name"].casefold() in sentence.casefold()
        ]
        sentence_sources = set()
        for fund in mentioned:
            lowered = sentence.casefold()
            kinds = set()
            if re.search(r"\b(returns?|returned|cagr|performance|historical)\b", lowered):
                kinds.add("performance")
            if re.search(
                r"\b(expense|cost|minimum|min investment|exit load|lock[- ]in)\b",
                lowered,
            ):
                kinds.add("costs_and_terms")
            if re.search(
                r"\b(duration|standard deviation|volatility|riskometer|risk rating)\b",
                lowered,
            ):
                kinds.update({"portfolio_and_risk", "profile"})
            if not kinds:
                kinds.add("profile")
            sentence_sources.update(
                source_id
                for source_id in fund.get("source_ids", [])
                if source_id in sources and source_id.rsplit("::", 1)[-1] in kinds
            )

        lowered = sentence.casefold()
        if re.search(r"\b(evi|valuation zone|amber zone)\b", lowered):
            sentence_sources.update(
                source_id for source_id in ("outlook-p9", "outlook-p10") if source_id in sources
            )
        if re.search(r"\b(repo rate|g-sec yield|bond yield|debt-market)\b", lowered):
            sentence_sources.update(
                source_id for source_id in ("outlook-p11", "outlook-p12") if source_id in sources
            )

        if sentence_sources:
            allowed_source_ids.update(sentence_sources)
            sentence += " " + " ".join(
                f"[[source:{source_id}]]" for source_id in sorted(sentence_sources)
            )
        cited_sentences.append(sentence)
    return " ".join(cited_sentences), allowed_source_ids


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
        "the user asks for a definition or factual explanation. Use short sentences and common everyday "
        "English. Explain necessary finance terms in one simple phrase. Prefer 'money can fall' to 'NAV can "
        "decline,' 'yearly cost' to 'expense ratio,' and 'past result' to 'CAGR.' Use a number only when it "
        "helps the user decide, and explain what it means. Distinguish facts from interpretation, and ask one "
        "focused follow-up only when essential information for a personal recommendation is missing. Ground "
        "fund-specific claims in the supplied context. Use only listed "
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

    sources = {}
    try:
        funds, market_chunks = assistant.parse_funds(app.config["FACTSHEET_PATH"])
        market_views = assistant.build_market_views(market_chunks)
        sources = assistant.load_source_index(app.config["FACTSHEET_PATH"])
        knowledge_error = None
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        logger.exception("Could not load the assistant knowledge base")
        funds, market_views = [], {"equity": "", "debt": ""}
        knowledge_error = str(exc)

    app.extensions["assistant_funds"] = funds
    app.extensions["assistant_market_views"] = market_views
    app.extensions["assistant_sources"] = sources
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
                "html": (
                    _render_answer(
                        item["text"],
                        sources,
                        set(item["source_ids"]) if "source_ids" in item else None,
                    )
                    if item["role"] == "assistant"
                    else None
                ),
            }
            for item in state["history"]
        ]
        return render_template(
            "index.html",
            history=history,
            answer_model=assistant.ANSWER_MODEL,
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

    @app.get("/api/sources/<source_id>")
    def source(source_id: str):
        source_id = unquote(source_id)
        item = sources.get(source_id)
        if item is None:
            return jsonify(error="Source not found."), 404
        response = jsonify(item)
        response.headers["Cache-Control"] = "public, max-age=86400"
        return response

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

        assistant_text, allowed_source_ids = _cite_live_answer(
            assistant_text, funds, sources
        )
        rendered = _render_answer(assistant_text, sources, allowed_source_ids)
        _, state = current_state()
        with state_lock:
            if user_text:
                state["history"].append({"role": "user", "text": user_text})
            if assistant_text:
                assistant_entry = {
                    "role": "assistant",
                    "text": assistant_text,
                    "source_ids": sorted(allowed_source_ids),
                }
                if response_seconds is not None:
                    assistant_entry["response_seconds"] = round(response_seconds, 1)
                state["history"].append(assistant_entry)
            state["history"] = state["history"][-_MAX_HISTORY_ITEMS:]
            state["updated_at"] = time.time()
        return jsonify(saved=True, rendered=rendered)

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
                reference_funds = assistant.find_reference_funds(message, funds)
                notes = notes + assistant.strategy_guidance(
                    message,
                    work_profile,
                    picks,
                    market_view,
                )
                conversation_history = previous_messages + [{"role": "user", "text": message}]
                yield _event("profile", {"updated": has_profile})
                yield _event("status", {"state": "streaming"})

                recommend_kwargs = (
                    {"reference_funds": reference_funds} if reference_funds else {}
                )

                def generate_answer(extra_notes: list[str] | None = None) -> str:
                    response_parts = []
                    for chunk in assistant.recommend(
                        client,
                        work_profile,
                        assumptions,
                        picks,
                        notes + (extra_notes or []),
                        market_view,
                        conversation_history,
                        **recommend_kwargs,
                    ):
                        text = getattr(chunk, "text", None) or ""
                        if text:
                            response_parts.append(text)
                    return _clean_generated_answer("".join(response_parts))

                answer = generate_answer()
                normalized_answer = answer.strip().strip("#*`_ \t\r\n").casefold()
                if not answer.strip() or normalized_answer == "formatted answer":
                    logger.warning("Gemini returned an incomplete recommendation")
                    yield _event(
                        "error",
                        {"message": "The assistant returned an incomplete response. Please try again."},
                    )
                    return
                validation_funds = picks + [
                    fund for fund in reference_funds if fund not in picks
                ]
                issues = assistant.generated_answer_issues(
                    answer,
                    work_profile,
                    validation_funds,
                    available_picks=picks,
                )
                if issues:
                    logger.warning(
                        "Retrying a recommendation rejected by validation: %s",
                        ", ".join(issues),
                    )
                    candidate_names = ", ".join(
                        fund["name"] for fund in picks[:5] if fund.get("name")
                    )
                    correction_notes = [
                        "Replace the previous draft completely. Correct its validation issues: "
                        + ", ".join(issues)
                        + ". Use only supplied factsheet values. For SIPs, distinguish a monthly "
                        "installment from cumulative contributions. Make allocation percentages total "
                        "100%, and make any rupee allocation arithmetic match the stated total."
                    ]
                    if picks:
                        correction_notes.append(
                            "The verified shortlist is non-empty: "
                            + candidate_names
                            + ". Do not claim that there are no suitable or available funds."
                        )
                    retry_answer = generate_answer(correction_notes)
                    retry_issues = assistant.generated_answer_issues(
                        retry_answer,
                        work_profile,
                        validation_funds,
                        available_picks=picks,
                    )
                    if not retry_answer.strip() or retry_issues:
                        logger.warning(
                            "Using grounded fallback after retry validation issues: %s",
                            ", ".join(retry_issues) if retry_issues else "empty response",
                        )
                        answer = assistant.verified_fallback_answer(
                            message,
                            picks,
                            reference_funds,
                            profile=work_profile,
                            assumptions=assumptions,
                            market_view=market_view,
                        )
                    else:
                        answer = retry_answer
                allowed_source_ids = {
                    source_id
                    for fund in validation_funds
                    for source_id in fund.get("source_ids", [])
                }
                allowed_source_ids.update(
                    source_id
                    for source_id in assistant.market_source_ids(picks)
                    if source_id in sources
                )
                response_seconds = round(time.perf_counter() - started_at, 1)
                if answer:
                    state["history"].append(
                        {
                            "role": "assistant",
                            "text": answer,
                            "response_seconds": response_seconds,
                            "source_ids": sorted(allowed_source_ids),
                        }
                    )
                    display_text = _SOURCE_PATTERN.sub("", answer)
                    display_text = re.sub(r"\[\s*S\d+\s*\]", "", display_text)
                    yield _event("text", display_text)
                    yield _event(
                        "rendered",
                        _render_answer(answer, sources, allowed_source_ids),
                    )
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
