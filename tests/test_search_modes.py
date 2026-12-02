import json
from datetime import date, timedelta
from types import SimpleNamespace
import math

import pytest

from common import cache, llm
from common.search_mode import CACHE_ONLY, CACHE_PREFERRED, FULL_CATALOGUE, LIVE_REFRESH, CacheMiss, use_mode, use_progress
from tasks import t4_hotels as t4
from tasks import t5_assistant as t5


CHECK_IN = date.today() + timedelta(days=14)
CHECK_OUT = CHECK_IN + timedelta(days=3)
STAMP = "2026-11-30T12:00:00+00:00"


def save(service, url, params, data):
    path = cache._cache_path(service, url, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"retrieved_at": STAMP, "data": data}), encoding="utf-8")


def rate(price=100):
    return {"result": {"currency": "USD", "rates": [{"name": "Agoda.com", "rate": price}]}}


def save_rate(key, guests=2):
    params = {"hotel_key": key, "chk_in": str(CHECK_IN), "chk_out": str(CHECK_OUT), "adults": guests}
    save("xotelo", f"{t4.BASE_URL}/rates", params, rate())


@pytest.fixture
def catalogue(monkeypatch, tmp_path):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected outbound request")

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "llm")
    monkeypatch.setattr(cache.requests.sessions.Session, "request", blocked)
    monkeypatch.setattr(t4, "_top5", lambda month: ([], False))
    monkeypatch.setenv("SERPAPI_KEY", "test-placeholder")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-placeholder")
    hotels = [{"key": f"h{i}", "name": f"Hotel {i}", "geo": {"latitude": 47.61, "longitude": -122.34}}
              for i in range(25)]
    params = {"location_key": t4.LOCATION_KEY, "limit": t4.PAGE_SIZE, "offset": 0}
    save("xotelo", f"{t4.BASE_URL}/list", params, {"result": {"list": hotels, "total_count": len(hotels)}})


def test_strict_cache_only_covers_data_llm_and_hotel_fallback(catalogue):
    save_rate("h0", guests=3)
    with use_mode(CACHE_ONLY):
        with pytest.raises(CacheMiss):
            cache.get_json("serpapi", t4.SERPAPI_URL, {})
        with pytest.raises(CacheMiss):
            llm.chat("system", "uncached message")
        found, meta, _ = t4.search_for_chat(CHECK_IN, 3, 2, 150, mode=CACHE_ONLY)
    assert found.empty
    assert "No cached hotel rates match this stay" in meta["warning"]


def test_cache_preferred_reuses_matching_quote(catalogue):
    save_rate("h1")
    save_rate("h2", guests=3)
    found, meta, _ = t4.search_for_chat(CHECK_IN, 3, 2, 150)
    assert found["hotel_key"].tolist() == ["h1"]
    assert meta["source"] == "cached" and meta["catalogue_size"] == 25


@pytest.mark.parametrize("mode,count", [(CACHE_PREFERRED, t4.CHAT_NEW_RATE_LIMIT), (LIVE_REFRESH, t4.LIVE_LIMIT)])
def test_interactive_request_caps_preserve_exact_stay(catalogue, monkeypatch, mode, count):
    requests_seen = []

    def get(url, params, headers, timeout):
        requests_seen.append(params)
        assert 0 < timeout <= t4.CHAT_REQUEST_TIMEOUT
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=rate)

    monkeypatch.setattr(cache.requests, "get", get)
    monkeypatch.setattr(cache, "_throttle", lambda service: None)
    if mode == LIVE_REFRESH:
        save_rate("h0")
        save_rate("h24")
    found, meta, _ = t4.search_for_chat(CHECK_IN, 3, 2, 150, mode=mode)

    assert len(requests_seen) == count
    assert all((p["chk_in"], p["chk_out"], p["adults"]) == (str(CHECK_IN), str(CHECK_OUT), 2)
               for p in requests_seen)
    assert len(found) == count + (1 if mode == LIVE_REFRESH else 0)
    assert meta["live_retrieved_at"]
    assert bool(meta.get("cached_retrieved_at")) == (mode == LIVE_REFRESH)


def test_cold_search_stops_at_deadline_and_returns_quotes(catalogue, monkeypatch):
    clock = [0.0]
    calls = []

    def get(url, params, headers, timeout):
        calls.append(params["hotel_key"])
        clock[0] += min(7, 2 * timeout + cache.MIN_GAP_SECONDS)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=rate)

    monkeypatch.setattr(t4, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(cache, "_throttle", lambda service: None)
    monkeypatch.setattr(cache.requests, "get", get)
    found, meta, _ = t4.search_for_chat(CHECK_IN, 3, 2, 150)

    assert clock[0] <= t4.CHAT_SEARCH_SECONDS
    expected = min (t4.CHAT_NEW_RATE_LIMIT, math.ceil((t4.CHAT_SEARCH_SECONDS - cache.MIN_GAP_SECONDS) / 7))
    assert len(calls) == len(found) == expected
    assert meta["catalogue_size"] == 25


def test_strict_chat_explains_missing_interpretation_and_returns_cached_tables(catalogue, monkeypatch):
    state = {"hotel_search_mode": CACHE_ONLY}
    reply, _, _ = t5.respond("an uncached question", state)
    assert "no saved interpretation" in reply

    save_rate("h0")
    extracted = {"intent": "hotels", "city": "Seattle", "check_in": str(CHECK_IN), "nights": 3,
                 "guests": 2, "max_price_per_night": 150, "month": CHECK_IN.month}
    monkeypatch.setattr(t5, "chat_json", lambda *args, **kwargs: extracted)
    reply, result, sources = t5.respond("month and budget", state)
    assert "no saved summary" in reply and "Hotel 0" in reply
    assert "1 of 25 catalogue hotels" in reply
    assert result["last_result"]["used_stub"] is False
    assert "cached rates" in sources[0]


def test_full_search_fills_gaps_and_repeats_from_cache(catalogue, monkeypatch):
    save_rate("h0")
    requests_seen = []
    progress = []

    def get(url, params, headers, timeout):
        requests_seen.append(params)
        price = 110 if params["hotel_key"] == "h24" else 175
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: rate(price))

    monkeypatch.setattr(cache.requests, "get", get)
    monkeypatch.setattr(cache, "_throttle", lambda service: None)
    with use_progress(lambda *counts: progress.append(counts)):
        found, meta, _ = t4.search_for_chat(CHECK_IN, 3, 2, 150, mode=FULL_CATALOGUE)

    assert len(requests_seen) == 24
    assert all((p["chk_in"], p["chk_out"], p["adults"]) == (str(CHECK_IN), str(CHECK_OUT), 2)
               for p in requests_seen)
    assert found["hotel_key"].tolist() == ["h0", "h24"]
    assert meta["rate_checks"] == meta["n_hotels"] == 25
    assert progress[0] == (0, 25, 0, 0) and progress[-1] == (25, 25, 25, 2)

    requests_seen.clear()
    repeated, meta, _ = t4.search_for_chat(CHECK_IN, 3, 2, 150, mode=FULL_CATALOGUE)
    assert requests_seen == []
    assert repeated["hotel_key"].tolist() == ["h0", "h24"] and meta["source"] == "cached"


def test_no_budget_match_claim_is_limited_to_returned_quotes(catalogue, monkeypatch):
    save_rate("h0")
    extracted = {"intent": "hotels", "city": "Seattle", "check_in": str(CHECK_IN), "nights": 3,
                 "guests": 2, "max_price_per_night": 50, "month": CHECK_IN.month}
    monkeypatch.setattr(t5, "chat_json", lambda *args, **kwargs: extracted)

    reply, _, _ = t5.respond("find a hotel under 50 dollars", {"hotel_search_mode": CACHE_ONLY})

    assert "Looked up 1 of 25 catalogue hotels" in reply
    assert "The only hotel that returned a quote was above your nightly budget" in reply
