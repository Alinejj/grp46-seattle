import json

import pytest

from common import cache, llm
from common.perf import profile_request, stage, timed


def test_profile_reports_nested_timings_and_separate_counter_deltas(monkeypatch, capsys):
    monkeypatch.setattr(cache, "stats", {"api_calls": 40, "cache_hits": 12})
    monkeypatch.setattr(llm, "stats", {"api_calls": 10, "cache_hits": 8})

    @timed("hotel.rates")
    def rate():
        cache.stats["cache_hits"] += 1

    @profile_request("assistant.request")
    def answer(message):
        rate()
        rate()
        llm.stats["api_calls"] += 1
        return message

    @profile_request("streamlit.render")
    def render():
        return answer("private user prompt")

    assert render() == "private user prompt"
    log = capsys.readouterr().out.strip()
    assert "private user prompt" not in log
    record = json.loads(log.removeprefix("[perf] "))
    assert record["request"] == "streamlit.render"
    assert record["total_ms"] >= 0
    assert record["stages"]["assistant.request"]["calls"] == 1
    assert record["stages"]["hotel.rates"]["calls"] == 2
    assert record["counters"] == {"data_api_calls": 0, "data_cache_hits": 2,
                                  "llm_api_calls": 1, "llm_cache_hits": 0}


def test_profile_logs_error_type_without_exception_message(capsys):
    @profile_request("assistant.request")
    def answer():
        with stage("llm.answer"):
            raise RuntimeError("private exception text")

    with pytest.raises(RuntimeError, match="private exception text"):
        answer()

    log = capsys.readouterr().out.strip()
    assert "private exception text" not in log
    record = json.loads(log.removeprefix("[perf] "))
    assert record["stages"]["llm.answer"]["error_type"] == "RuntimeError"
    assert record["stages"]["assistant.request"]["error_type"] == "RuntimeError"
