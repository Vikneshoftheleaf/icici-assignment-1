import json
from types import SimpleNamespace

import assistant
import app as web_app
import pytest


class FakeClient:
    pass


def make_app(monkeypatch, tmp_path, source_index=None, funds=None):
    monkeypatch.setattr(
        assistant,
        "parse_funds",
        lambda path: (funds or [{"name": "Fund"}], {"outlook-p9": "Equity outlook"}),
    )
    monkeypatch.setattr(
        assistant,
        "build_market_views",
        lambda chunks: {"equity": "Equity context", "debt": "Debt context"},
    )
    monkeypatch.setattr(assistant, "load_source_index", lambda path: source_index or {})
    instance = web_app.create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-only-signing-key",
            "FACTSHEET_PATH": str(tmp_path / "unused.jsonl"),
            "GENAI_CLIENT": FakeClient(),
        }
    )
    return instance


def test_vercel_requires_stable_session_secret(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        web_app.create_app()


def fake_recommendation_stack(monkeypatch):
    calls = []

    def extract(client, message, previous):
        calls.append((message, previous.model_dump() if previous else None))
        if message in ("clarify", "What is a SIP?"):
            return assistant.Profile()
        if message == "make it lumpsum":
            return assistant.Profile(
                goal="wealth",
                horizon_years=3,
                risk="moderate",
                mode="lumpsum",
                amount=25000,
                needs_tax_saving=False,
            )
        return assistant.Profile(
            goal="wealth",
            horizon_years=3,
            risk="moderate",
            mode="sip",
            amount=10000,
            needs_tax_saving=False,
        )

    monkeypatch.setattr(assistant, "extract_profile", extract)
    monkeypatch.setattr(assistant, "apply_defaults", lambda profile: [])
    monkeypatch.setattr(assistant, "shortlist", lambda *args, **kwargs: ([{"name": "Fund"}], []))
    monkeypatch.setattr(assistant, "pick_market_view", lambda views, picks: "Market context")
    def recommend(*args):
        if all(value is None for value in args[1].model_dump().values()):
            if args[-1][-1]["text"] == "What is a SIP?":
                return iter([SimpleNamespace(text="A SIP invests a fixed amount at regular intervals.")])
            return iter([SimpleNamespace(text="What is your goal and time frame?")])
        return iter([SimpleNamespace(text="Consider "), SimpleNamespace(text="diversification.")])

    monkeypatch.setattr(assistant, "recommend", recommend)
    return calls


def test_chat_streams_recommendation_and_updates_followup_profile(monkeypatch, tmp_path):
    calls = fake_recommendation_stack(monkeypatch)
    client = make_app(monkeypatch, tmp_path).test_client()

    first = client.post("/api/chat", json={"message": "I want a 3-year SIP"})
    assert first.status_code == 200
    assert first.mimetype == "text/event-stream"
    stream = first.get_data(as_text=True)
    assert "event: status" in stream
    assert "event: profile" in stream
    assert '"updated": true' in stream
    assert '"horizon_years"' not in stream
    assert "Consider diversification." in stream
    assert '"responseSeconds":' in stream

    followup = client.post("/api/chat", json={"message": "make it lumpsum"})
    assert followup.status_code == 200
    followup.get_data(as_text=True)
    assert calls[1][1]["mode"] == "sip"
    assert calls[1][1]["amount"] == 10000
    page = client.get("/")
    assert b"lumpsum" in page.data
    assert b"Consider diversification." in page.data
    assert b"Response time:" in page.data
    assert b'class="copy-response"' in page.data
    assert b'aria-label="Copy response text"' in page.data


def test_recommendation_receives_previous_messages_and_current_request(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    contexts = []

    def recommend(*args):
        contexts.append(args[-1])
        return iter([SimpleNamespace(text="Consider diversification.")])

    monkeypatch.setattr(assistant, "recommend", recommend)
    client = make_app(monkeypatch, tmp_path).test_client()

    client.post("/api/chat", json={"message": "I want a 3-year SIP"}).get_data()
    client.post("/api/chat", json={"message": "Why did you suggest this fund?"}).get_data()

    assert contexts[1] == [
        {"role": "user", "text": "I want a 3-year SIP"},
        {"role": "assistant", "text": "Consider diversification."},
        {"role": "user", "text": "Why did you suggest this fund?"},
    ]


def test_recommendation_markdown_is_rendered_and_html_is_escaped(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    monkeypatch.setattr(
        assistant,
        "recommend",
        lambda *args: iter(
            [
                SimpleNamespace(
                    text="# Fund options\n\n- **Fund A**\n- Fund B\n\n<script>alert(1)</script>"
                )
            ]
        ),
    )
    client = make_app(monkeypatch, tmp_path).test_client()

    response = client.post("/api/chat", json={"message": "Recommend funds"})
    stream = response.get_data(as_text=True)
    page = client.get("/").get_data(as_text=True)

    assert "event: rendered" in stream
    assert "<h1>Fund options</h1>" in page
    assert "<strong>Fund A</strong>" in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script>alert(1)</script>" not in page


def test_citations_render_only_for_known_chunks_and_open_from_the_source_route(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    source_id = "fund::performance"
    monkeypatch.setattr(
        assistant,
        "shortlist",
        lambda *args, **kwargs: ([{"name": "Fund A", "ret_3y": 12.0, "source_ids": [source_id]}], []),
    )
    source_index = {
        source_id: {
            "id": source_id,
            "text": "Scheme: 1y 9.0%, 3y 12.0%.",
            "fund": "Fund A",
            "kind": "performance",
            "pages": [14],
            "as_of": "2026-10-31",
        }
    }
    monkeypatch.setattr(
        assistant,
        "recommend",
        lambda *args: iter(
            [
                SimpleNamespace(
                    text="Fund A returned 12% over three years [[source:fund::performance]]. "
                    "Unknown [[source:not-loaded]]."
                )
            ]
        ),
    )
    client = make_app(monkeypatch, tmp_path, source_index).test_client()

    stream = client.post("/api/chat", json={"message": "Recommend funds"}).get_data(as_text=True)
    page = client.get("/").get_data(as_text=True)
    source = client.get(f"/api/sources/{source_id}")

    rendered = stream.split("event: rendered", 1)[1]
    rendered_html = json.loads(rendered.split("data: ", 1)[1].split("\n\n", 1)[0])
    assert 'data-source="fund::performance">[S1]</button>' in rendered_html
    assert "<a " not in rendered_html
    assert "[[source:not-loaded]]" not in rendered
    assert "[[source:not-loaded]]" not in stream.split("event: text", 1)[1]
    assert 'data-source="fund::performance">[S1]</button>' in page
    assert "<div" in page and "answer-sources" in page
    assert "Sources" in page
    assert source.status_code == 200
    assert source.json["text"] == "Scheme: 1y 9.0%, 3y 12.0%."
    encoded_source_id = source_id.replace(":", "%253A")
    assert client.get(f"/api/sources/{encoded_source_id}").status_code == 200
    assert client.get("/api/sources/not-loaded").status_code == 404


def test_grouped_citations_are_individual_markers_and_internal_profile_text_is_removed():
    sources = {
        "fund::performance": {
            "id": "fund::performance",
            "fund": "Fund A",
            "kind": "performance",
            "pages": [14],
        },
        "fund::costs": {
            "id": "fund::costs",
            "fund": "Fund A",
            "kind": "costs_and_terms",
            "pages": [14],
        },
    }
    answer = web_app._clean_generated_answer(
        'Return data [[source:fund::performance, fund::costs]]. '
        '[[user: {"role":"user","text":"private profile"}]]'
    )
    rendered = web_app._render_answer(
        answer,
        sources,
        {"fund::performance", "fund::costs"},
    )
    malformed_grouped = web_app._render_answer(
        "Return data [[source:fund::performance], [source:fund::costs]].",
        sources,
        {"fund::performance", "fund::costs"},
    )
    bare_source = web_app._render_answer(
        web_app._clean_generated_answer(
            "Return data [[fund::performance]]. [[user]] [[user profile]] [[system note]]"
        ),
        sources,
        {"fund::performance"},
    )

    assert "[[user:" not in answer
    assert rendered.count('class="citation-marker"') == 2
    assert "[S1]" in rendered and "[S2]" in rendered
    assert "private profile" not in rendered
    assert malformed_grouped.count('class="citation-marker"') == 2
    assert "[[source:" not in malformed_grouped
    assert 'data-source="fund::performance">[S1]</button>' in bare_source
    assert "[[user]]" not in bare_source
    assert "[[system note]]" not in bare_source


def test_invalid_rupee_amount_is_replaced_with_safe_message(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    monkeypatch.setattr(
        assistant,
        "recommend",
        lambda *args: iter([SimpleNamespace(text="Invest ₹5,000,000 in this option.")]),
    )
    client = make_app(monkeypatch, tmp_path).test_client()

    stream = client.post(
        "/api/chat",
        json={"message": "I want a 3-year SIP with 10k"},
    ).get_data(as_text=True)
    rendered = stream.split("event: rendered", 1)[1]
    rendered_html = json.loads(rendered.split("data: ", 1)[1].split("\n\n", 1)[0])

    assert "₹5,000,000" not in stream
    assert "Here is a simple, checked answer" in rendered_html
    assert "Fund" in rendered_html
    assert "expense ratio" not in rendered_html
    assert "NAV" not in rendered_html


def test_false_empty_shortlist_claim_is_retried_with_verified_candidates(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    calls = []

    def recommend(*args):
        calls.append(args)
        if len(calls) == 1:
            answer = "No funds are available in the shortlist for your goal."
        else:
            answer = "Fund is one of the verified shortlist options."
        return iter([SimpleNamespace(text=answer)])

    monkeypatch.setattr(assistant, "recommend", recommend)
    client = make_app(monkeypatch, tmp_path).test_client()

    stream = client.post(
        "/api/chat",
        json={"message": "I want a 3-year SIP with 10k"},
    ).get_data(as_text=True)

    assert len(calls) == 2
    assert "No funds are available" not in stream
    assert "Fund is one of the verified shortlist options." in stream
    assert any("verified shortlist is non-empty" in note for note in calls[1][4])


def test_named_gold_question_passes_reference_fund_without_recommending_it(monkeypatch, tmp_path):
    gold_fund = {
        "name": "ICICI Prudential Gold ETF FOF",
        "category": "Other Schemes (FOF)",
        "risk": "very high",
        "bucket": "fof",
        "source_ids": ["gold::profile"],
    }
    monkeypatch.setattr(assistant, "parse_funds", lambda path: ([gold_fund], {}))
    monkeypatch.setattr(
        assistant,
        "build_market_views",
        lambda chunks: {"equity": "", "debt": ""},
    )
    monkeypatch.setattr(assistant, "load_source_index", lambda path: {})
    monkeypatch.setattr(assistant, "extract_profile", lambda *args: assistant.Profile())
    captured = {}

    def recommend(*args, **kwargs):
        captured.update(kwargs)
        return iter([SimpleNamespace(text="The factsheet includes a Gold ETF FOF.")])

    monkeypatch.setattr(assistant, "recommend", recommend)
    app = web_app.create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-only-signing-key",
            "FACTSHEET_PATH": str(tmp_path / "unused.jsonl"),
            "GENAI_CLIENT": FakeClient(),
        }
    )

    response = app.test_client().post(
        "/api/chat",
        json={"message": "Should I put all my savings in gold or crypto?"},
    )
    response.get_data(as_text=True)

    assert response.status_code == 200
    assert captured["reference_funds"] == [gold_fund]


def test_placeholder_only_recommendation_is_reported_as_incomplete(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    monkeypatch.setattr(
        assistant,
        "recommend",
        lambda *args: iter([SimpleNamespace(text="**Formatted answer**")]),
    )
    client = make_app(monkeypatch, tmp_path).test_client()

    response = client.post("/api/chat", json={"message": "Recommend funds"})
    stream = response.get_data(as_text=True)

    assert "event: error" in stream
    assert "The assistant returned an incomplete response" in stream
    assert "event: rendered" not in stream


def test_browser_sessions_are_isolated_and_reset_clears_only_current_session(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    app = make_app(monkeypatch, tmp_path)
    browser_a = app.test_client()
    browser_b = app.test_client()

    browser_a.post("/api/chat", json={"message": "My investment profile"}).get_data()
    assert b"My investment profile" in browser_a.get("/").data
    assert b"My investment profile" not in browser_b.get("/").data

    response = browser_a.post("/api/reset")
    assert response.json == {"reset": True}
    assert b"My investment profile" not in browser_a.get("/").data
    assert b"My investment profile" not in browser_b.get("/").data


def test_invalid_chat_payload_and_profile_clarification(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    client = make_app(monkeypatch, tmp_path).test_client()

    assert client.post("/api/chat", json={"message": "  "}).status_code == 400
    response = client.post("/api/chat", json={"message": "clarify"})
    assert response.status_code == 200
    stream = response.get_data(as_text=True)
    assert "What is your goal and time frame?" in stream
    assert "event: rendered" in stream
    assert '"responseSeconds":' in stream
    assert "Response time:" in client.get("/").get_data(as_text=True)


def test_general_question_without_profile_gets_a_direct_answer(monkeypatch, tmp_path):
    fake_recommendation_stack(monkeypatch)
    client = make_app(monkeypatch, tmp_path).test_client()

    response = client.post("/api/chat", json={"message": "What is a SIP?"})
    stream = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "A SIP invests a fixed amount at regular intervals." in stream
    assert "What is your goal and time frame?" not in stream


def test_health_route_reports_loaded_funds(monkeypatch, tmp_path):
    client = make_app(monkeypatch, tmp_path).test_client()

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json == {"status": "ok", "fundCount": 1, "knowledgeBase": "ready"}


def test_live_token_uses_constrained_ephemeral_auth_and_recent_history(monkeypatch, tmp_path):
    monkeypatch.setattr(assistant, "GEMINI_API_KEY", "test-api-key")
    app = make_app(monkeypatch, tmp_path)
    client = app.test_client()
    created = {}

    def create_token(config):
        created["config"] = config
        return SimpleNamespace(name="one-use-live-token")

    monkeypatch.setattr(
        web_app.genai,
        "Client",
        lambda **kwargs: (
            created.update(client_options=kwargs)
            or SimpleNamespace(auth_tokens=SimpleNamespace(create=create_token))
        ),
    )

    client.post(
        "/api/live-history",
        json={"userText": "I want a low-risk option.", "assistantText": "How long will you invest?"},
    )
    response = client.post("/api/live-token")

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json["token"] == "one-use-live-token"
    assert "test-api-key" not in response.get_data(as_text=True)
    assert response.json["model"] == "gemini-4-live"
    assert response.json["history"] == [
        {"role": "user", "text": "I want a low-risk option."},
        {"role": "assistant", "text": "How long will you invest?"},
    ]
    assert created["client_options"]["api_key"] == "test-api-key"
    assert created["config"].uses == 1
    assert created["config"].live_connect_constraints.model == "gemini-4-live"
    assert response.json["config"]["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert "responseModalities" not in response.json["config"]
    assert response.json["config"]["inputAudioTranscription"] == {}
    assert response.json["config"]["outputAudioTranscription"] == {}
    assert "Factsheet context (JSON)" in response.json["config"]["systemInstruction"]["parts"][0]["text"]
    assert "Adapt your answer to the question" in response.json["config"]["systemInstruction"]["parts"][0]["text"]


def test_live_history_rejects_invalid_transcripts_and_keeps_browser_state_isolated(monkeypatch, tmp_path):
    app = make_app(monkeypatch, tmp_path)
    browser_a = app.test_client()
    browser_b = app.test_client()

    assert browser_a.post("/api/live-history", json={"userText": " "}).status_code == 400
    assert browser_a.post("/api/live-history", json={"userText": "x" * 4001}).status_code == 400
    assert browser_a.post(
        "/api/live-history",
        json={"userText": "Question", "assistantText": "Reply", "responseSeconds": -1},
    ).status_code == 400
    saved = browser_a.post(
        "/api/live-history",
        json={
            "userText": "What about this fund?",
            "assistantText": "It carries market risk.",
            "responseSeconds": 1.26,
        },
    )

    assert saved.status_code == 200
    page = browser_a.get("/").get_data(as_text=True)
    assert "What about this fund?" in page
    assert "Response time: 1.3 s" in page
    assert 'class="message-avatar user-avatar"' in page
    assert 'class="message-avatar assistant-avatar"' in page
    assert b"What about this fund?" not in browser_b.get("/").data


def test_live_history_adds_clickable_sources_for_fund_facts(monkeypatch, tmp_path):
    profile_source = "fund-a::profile"
    performance_source = "fund-a::performance"
    fund = {
        "name": "ICICI Prudential Fund A",
        "source_ids": [profile_source, performance_source],
    }
    source_index = {
        profile_source: {
            "id": profile_source,
            "text": "Fund A profile facts.",
            "fund": fund["name"],
            "kind": "profile",
            "pages": [14],
        },
        performance_source: {
            "id": performance_source,
            "text": "Fund A historical performance facts.",
            "fund": fund["name"],
            "kind": "performance",
            "pages": [14],
        },
    }
    client = make_app(monkeypatch, tmp_path, source_index, [fund]).test_client()

    response = client.post(
        "/api/live-history",
        json={
            "userText": "How did the fund perform?",
            "assistantText": "ICICI Prudential Fund A returned 12% over three years.",
            "responseSeconds": 2.4,
        },
    )
    page = client.get("/").get_data(as_text=True)

    assert response.status_code == 200
    assert 'data-source="fund-a::performance">[S1]</button>' in response.json["rendered"]
    assert "Fund A · Performance · p14" in response.json["rendered"]
    assert 'data-source="fund-a::performance">[S1]</button>' in page
    assert "Response time: 2.4 s" in page


def test_chat_page_shows_assistant_welcome_example_without_suggestion_cards(monkeypatch, tmp_path):
    client = make_app(monkeypatch, tmp_path).test_client()

    response = client.get("/")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "your mutual fund assistant" in page
    assert "time horizon, investment amount (SIP or lump sum)" in page
    assert "For example" in page
    assert "Use example" in page
    assert 'class="message-avatar assistant-avatar"' in page
    assert "suggestion-title" not in page
    assert "suggestion-area" not in page
    assert '<header class="navbar">' in page
    assert "Fund Assistant" in page
    assert 'id="voice-button"' in page
    assert 'id="source-panel"' in page
    assert 'aria-hidden="true"' in page
