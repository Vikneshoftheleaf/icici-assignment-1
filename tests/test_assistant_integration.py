import json
from types import SimpleNamespace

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
    assert assistant.compact(funds[0])["source_ids"] == [
        "large-cap::profile",
        "large-cap::performance",
        "large-cap::costs",
    ]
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


def test_rupee_and_horizon_parsing_handles_indian_units_without_using_age():
    cases = [
        ("I am 32 and want to invest 10k per month for 12 years", 10_000, 12),
        ("I have ₹5 lakh for 6 months", 500_000, 0.5),
        ("I have Rs 30,00,000 for 3 years", 3_000_000, 3),
        ("I can invest 20,000 every month for retirement in 25 years", 20_000, 25),
        ("1 crore for 1 year", 10_000_000, 1),
    ]
    for prompt, expected_amount, expected_horizon in cases:
        assert assistant.parse_rupee_amount(prompt) == expected_amount
        assert assistant.parse_horizon_years(prompt) == expected_horizon


def test_explicit_profile_values_override_model_and_followup_keeps_prior_fields():
    class Models:
        def generate_content(self, **kwargs):
            return SimpleNamespace(
                parsed=assistant.Profile(
                    amount=5_000_000,
                    horizon_years=6,
                    risk="moderate",
                    mode="sip",
                )
            )

    client = SimpleNamespace(models=Models())
    parsed = assistant.extract_profile(
        client,
        "I have ₹5 lakh for 6 months, and can't afford to lose it.",
        None,
    )
    assert parsed.amount == 500_000
    assert parsed.horizon_years == 0.5
    assert parsed.risk == "low"

    previous = assistant.Profile(amount=10_000, horizon_years=10, risk="moderate", mode="sip")
    followup = assistant.extract_profile(client, "Actually, I need the money in 3 years.", previous)
    assert followup.amount == 10_000
    assert followup.horizon_years == 3
    assert followup.risk == "moderate"
    assert followup.mode == "sip"


def test_emergency_cash_is_marked_immediate_and_restricted_to_liquid_buckets():
    overrides = assistant._explicit_profile_overrides("I may need my emergency fund any time")
    profile = assistant.Profile(
        horizon_years=0.25,
        risk="low",
        needs_immediate_liquidity=overrides["needs_immediate_liquidity"],
    )

    assert profile.needs_immediate_liquidity is True
    assert assistant.allowed_buckets(profile) == {
        "overnight", "liquid", "money_market", "ultra_short"
    }


def test_duration_filter_does_not_relax_for_three_year_goal():
    profile = assistant.Profile(horizon_years=3, risk="low", amount=3_000_000)
    debt_fund = {
        "name": "Corporate Bond Fund",
        "category": "Corporate Bond",
        "risk": "moderate",
        "bucket": "corporate_bond",
        "ret_3y": 6.7,
        "ret_5y": 6.2,
        "ret_1y": 6.0,
        "bench_3y": 6.1,
        "expense_direct": 0.3,
        "min_invest": 100,
        "mod_duration_yrs": 3.57,
    }

    picks, notes = assistant.shortlist(profile, [debt_fund])

    assert picks == []
    assert any("Do not relax" in note for note in notes)


def test_factsheet_shortlist_has_options_for_evaluation_profiles():
    funds, _ = assistant.parse_funds(assistant.FACTSHEET_PATH)
    profiles = [
        assistant.Profile(horizon_years=10, risk="high", mode="lumpsum", amount=200_000),
        assistant.Profile(horizon_years=3, risk="low", mode="lumpsum", amount=3_000_000),
        assistant.Profile(horizon_years=7, risk="moderate", mode="lumpsum", amount=1_000_000),
        assistant.Profile(horizon_years=1, risk="low", mode="lumpsum", amount=10_000_000),
        assistant.Profile(horizon_years=10, risk="low", mode="sip", amount=8_000),
    ]

    for profile in profiles:
        picks, _ = assistant.shortlist(profile, funds)
        assert picks

    high_risk_picks, _ = assistant.shortlist(profiles[0], funds)
    assert all(fund["bucket"] != "thematic" for fund in high_risk_picks)


def test_reference_fund_lookup_includes_gold_but_never_makes_it_a_shortlist_pick():
    funds, _ = assistant.parse_funds(assistant.FACTSHEET_PATH)
    references = assistant.find_reference_funds(
        "Should I put all my savings in gold or crypto?",
        funds,
    )
    gold_funds = [fund for fund in references if "gold" in fund["name"].casefold()]

    assert gold_funds
    assert all(fund["bucket"] == "fof" for fund in gold_funds)
    assert all(fund["bucket"] not in assistant.allowed_buckets(
        assistant.Profile(horizon_years=10, risk="moderate")
    ) for fund in gold_funds)

    small_cap_references = assistant.find_reference_funds(
        "Is ICICI Prudential Small Cap Fund good for 2 years?",
        funds,
    )
    assert any(fund["name"] == "ICICI Prudential Small Cap Fund" for fund in small_cap_references)


def test_generated_answer_rejects_tenfold_rupee_errors_and_invalid_allocation_totals():
    profile = assistant.Profile(amount=500_000)
    assert not assistant.validate_generated_answer("Invest ₹5,000,000.", profile, [])
    assert assistant.validate_generated_answer("Invest ₹5 lakh.", profile, [])
    assert not assistant.validate_generated_answer(
        "Suggested Portfolio Split\nICICI Fund A: 60%\nICICI Fund B: 30%",
        assistant.Profile(amount=3_000_000),
        [],
    )
    assert assistant.validate_generated_answer(
        "Suggested Portfolio Split\nICICI Fund A: 60%\nICICI Fund B: 40%",
        assistant.Profile(amount=3_000_000),
        [],
    )


def test_generated_answer_allows_cumulative_sip_contributions_but_checks_monthly_amount():
    profile = assistant.Profile(mode="sip", horizon_years=10, amount=10_000)

    assert assistant.validate_generated_answer(
        "A ₹10,000 monthly SIP means total contributions of ₹1,20,000 after one year.",
        profile,
        [],
    )
    assert not assistant.validate_generated_answer(
        "A monthly SIP of ₹1,00,000 is suitable for your budget.",
        profile,
        [],
    )


def test_generated_answer_validates_rupee_and_percentage_allocations_together():
    profile = assistant.Profile(mode="sip", horizon_years=10, amount=10_000)

    assert assistant.validate_generated_answer(
        "Suggested Portfolio Split\n"
        "ICICI Fund A: 50% (₹5,000/month)\n"
        "ICICI Fund B: 50% (₹5,000/month)\n"
        "Total: 100%",
        profile,
        [],
    )
    assert not assistant.validate_generated_answer(
        "Suggested Portfolio Split\n"
        "ICICI Fund A: 50% (₹50,000/month)\n"
        "ICICI Fund B: 50% (₹5,000/month)\n"
        "Total: 100%",
        profile,
        [],
    )


def test_generated_answer_rejects_false_empty_shortlist_claims():
    profile = assistant.Profile(mode="lumpsum", horizon_years=7, risk="moderate")
    available = [{"name": "ICICI Prudential Flexi Cap Fund"}]

    issues = assistant.generated_answer_issues(
        "No funds are available in the shortlist for your 7-year goal.",
        profile,
        available,
        available_picks=available,
    )

    assert "claims_no_available_funds" in issues


def test_verified_fallback_uses_shortlist_facts_and_preserves_sip_context():
    profile = assistant.Profile(mode="sip", horizon_years=3, risk="moderate", amount=10_000)
    fund = {
        "name": "ICICI Prudential Fund A",
        "category": "Large Cap",
        "risk": "very high",
        "bucket": "large_cap",
        "ret_3y": 12.5,
        "min_invest": 500,
        "as_of": "2026-10-31",
        "source_ids": [
            "fund-a::profile",
            "fund-a::performance",
            "fund-a::costs_and_terms",
        ],
    }

    answer = assistant.verified_fallback_answer(
        "I want a 3-year SIP.",
        [fund],
        profile=profile,
    )

    assert "3-year time frame" in answer
    assert "₹10,000" in answer
    assert "you can start with ₹500" in answer
    assert "past 3-year result: 12.50% a year" in answer
    assert "[[source:fund-a::performance]]" in answer


def test_fallback_summarizes_exit_load_without_copying_contaminated_table_values():
    noisy_exit_load = (
        "Exit load applies within 7 days on a graded basis. 7 Days 417.9242 "
        "418.2559 15 Days 30 Days (w.e.f. 20th October 2019)."
    )

    assert assistant._exit_load_summary(noisy_exit_load) == (
        "a fee may be charged if you withdraw within 7 days"
    )
    assert assistant._exit_load_summary(
        "NIL if units are redeemed within the limit; 1% in excess within 1 year"
    ) == ""


def test_fallback_uses_latest_evi_zone_for_lumpsum_staging_guidance():
    profile = assistant.Profile(
        mode="lumpsum", horizon_years=7, risk="moderate", amount=1_000_000
    )
    funds = [
        {
            "name": f"ICICI Prudential Fund {label}",
            "category": label,
            "risk": "very high",
            "bucket": bucket,
            "source_ids": [f"fund-{label.casefold()}::profile"],
        }
        for label, bucket in (
            ("Flexi Cap", "flexi"),
            ("Aggressive Hybrid", "aggressive_hybrid"),
            ("Multi Asset", "multi_asset"),
        )
    ]
    market_view = (
        "EVI strategy zones are defined in the factsheet. "
        "The latest EVI index value is reported at 101.4, positioning it in the Amber (Neutral) zone."
    )

    answer = assistant.verified_fallback_answer(
        "How should I enter the market?",
        funds,
        profile=profile,
        market_view=market_view,
    )

    assert "stock prices are in a neutral zone (EVI 101.4 in the Amber zone)" in answer
    assert "equal monthly steps over 3-6 months" in answer
    assert "percentages total 100%" in answer


def test_generated_answer_checks_metrics_without_misreading_dates_or_citations():
    profile = assistant.Profile(amount=5_000)
    fund = {
        "ret_1y": -8.4,
        "ret_3y": 9.79,
        "ret_5y": 7.82,
        "mod_duration_yrs": 3.57,
        "std_dev": 4.2,
        "expense_regular": 1.2,
        "expense_direct": 0.6,
        "min_invest": 5_000,
    }
    answer = (
        "A ₹5,000 monthly SIP. 1-year return -8.40%, 3-year return 9.79%, "
        "and 5-year return 7.82% as of Oct 31, 2026 [S1]. "
        "Modified duration is 3.57 years; standard deviation is 4.2; "
        "direct expense ratio is 0.60%."
    )

    assert assistant.validate_generated_answer(answer, profile, [fund])
    assert not assistant.validate_generated_answer(
        answer.replace("3-year return 9.79%", "3-year return 99.79%"),
        profile,
        [fund],
    )


def test_strategy_requirements_cover_goal_de_risk_and_lumpsum_staging():
    retirement = assistant.Profile(goal="retirement", horizon_years=25, risk="moderate")
    guidance = assistant.strategy_guidance("retirement SIP", retirement, [], "")
    assert any("final 2-3 years" in item for item in guidance)

    lumpsum = assistant.Profile(
        goal="wealth",
        horizon_years=7,
        risk="moderate",
        mode="lumpsum",
        amount=1_000_000,
    )
    picks = [{"bucket": "flexi"}]
    guidance = assistant.strategy_guidance(
        "How should I enter the market?",
        lumpsum,
        picks,
        "EVI 101.4 Amber neutral",
    )
    assert any("staged-entry" in item for item in guidance)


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
    assert "source_ids" in client.models.prompt
    assert "Citation rule" in client.models.prompt
    assert "[[source:CHUNK_ID]]" in client.models.config.system_instruction
    assert "Adapt the response structure to the request." in client.models.config.system_instruction
    assert "clean Markdown" in client.models.config.system_instruction
    assert "do not force a fixed count" in client.models.config.system_instruction
