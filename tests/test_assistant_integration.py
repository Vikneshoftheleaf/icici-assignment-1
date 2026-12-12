import json

import assistant


def test_existing_fund_pipeline_parses_chunks_and_builds_recommendable_shortlist(tmp_path):
    chunks = [
        {
            "id": "large-cap::profile",
            "text": "[ICICI Prudential Large Cap Fund | Large Cap Fund]\n"
            "ICICI Prudential Large Cap Fund is a Large Cap Fund fund. "
            "Indicative horizon: 5 years & above.",
            "metadata": {
                "doc_type": "fund",
                "kind": "profile",
                "fund": "ICICI Prudential Large Cap Fund",
                "category": "Large Cap Fund",
                "risk": "very high",
                "pages": [14],
                "as_of": "2026-10-31",
            },
        },
        {
            "id": "large-cap::performance",
            "text": "Scheme: 1y 9.0%, 3y 12.0%, 5y 10.0%. "
            "Benchmark: 1y 8.0%, 3y 9.0%.",
            "metadata": {"doc_type": "fund", "kind": "performance"},
        },
        {
            "id": "large-cap::costs",
            "text": "Minimum first investment Rs 5000. Exit load: 1% within 1 year. "
            "Base expense ratio: regular 1.2%, direct 0.6%. Fund size: Rs 100 crore.",
            "metadata": {"doc_type": "fund", "kind": "costs_and_terms"},
        },
        {
            "id": "outlook-p9",
            "text": "[Market view] Equity market outlook details.",
            "metadata": {"doc_type": "market_view"},
        },
    ]
    path = tmp_path / "chunks.jsonl"
    path.write_text(
        "".join(json.dumps(chunk) + "\n" for chunk in chunks),
        encoding="utf-8",
    )

    funds, market_chunks = assistant.parse_funds(str(path))
    views = assistant.build_market_views(market_chunks)
    profile = assistant.Profile(
        goal="wealth",
        horizon_years=5,
        risk="moderate",
        mode="sip",
        amount=10000,
        needs_tax_saving=False,
    )
    picks, notes = assistant.shortlist(profile, funds)

    assert len(funds) == 1
    assert funds[0]["bucket"] == "large_cap"
    assert assistant.compact(funds[0])["as_of"] == "2026-10-31"
    assert picks[0]["name"] == "ICICI Prudential Large Cap Fund"
    assert notes == []
    assert "EQUITY MARKET VIEW" in assistant.pick_market_view(views, picks)


def test_profile_defaults_apply_to_working_copy_values():
    raw = assistant.Profile(horizon_years=3, risk="moderate")
    work = raw.model_copy(deep=True)

    assumptions = assistant.apply_defaults(work)

    assert work.mode == "sip"
    assert assumptions == ["mode: SIP"]
    assert raw.mode is None


def test_recommend_prompt_includes_recent_conversation():
    class CaptureModels:
        prompt = ""
        config = None

        def generate_content_stream(self, **kwargs):
            self.prompt = kwargs["contents"]
            self.config = kwargs["config"]
            return iter(())

    class CaptureClient:
        models = CaptureModels()

    client = CaptureClient()
    history = [
        {"role": "user", "text": "I want a 5-year SIP."},
        {"role": "assistant", "text": "Fund A may fit your stated horizon."},
        {"role": "user", "text": "Why did you suggest it?"},
    ]

    assistant.recommend(
        client,
        assistant.Profile(horizon_years=5, risk="moderate"),
        [],
        [{"name": "Sample fund", "page": 14, "as_of": "2026-10-31", "ret_3y": 12.0}],
        [],
        "",
        history,
    )

    assert "I want a 5-year SIP." in client.models.prompt
    assert "Fund A may fit your stated horizon." in client.models.prompt
    assert "Why did you suggest it?" in client.models.prompt
    assert "2026-10-31" in client.models.prompt
    assert '"page": 14' in client.models.prompt
    assert "Adapt the response structure to the request." in client.models.config.system_instruction
    assert "clean Markdown" in client.models.config.system_instruction
    assert "do not force a fixed count" in client.models.config.system_instruction
