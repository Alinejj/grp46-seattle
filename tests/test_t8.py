import pandas as pd
import pytest

from tasks import t8_places as t8


def test_attractions_use_centres_join_neighbourhoods_and_merge_duplicate_tags(monkeypatch):
    response = {
        "elements": [
            {"type": "node", "id": 1, "lat": 47.6205, "lon": -122.3493,
             "tags": {"name": "Space Needle", "tourism": "attraction", "wikipedia": "en:Space Needle"}},
            {"type": "way", "id": 1, "center": {"lat": 47.6206, "lon": -122.3493},
             "tags": {"name": "space needle", "tourism": "attraction", "wikidata": "Q186149"}},
            {"type": "relation", "id": 2, "center": {"lat": 47.6097, "lon": -122.3422},
             "tags": {"name": "Example park", "leisure": "park"}},
            {"type": "way", "id": 3, "tags": {"name": "Missing centre", "tourism": "museum"}},
            {"type": "node", "id": 4, "lat": 47.6101, "lon": -122.2015,
             "tags": {"name": "Outside Seattle", "tourism": "museum"}},
            {"type": "node", "id": 5, "lat": float("nan"), "lon": -122.3493,
             "tags": {"name": "Invalid latitude", "tourism": "gallery"}},
        ],
        "_meta": {"source": "cached", "retrieved_at": "2026-11-29T00:00:00+00:00", "stale": False},
    }

    def get_json(service, url, params, refresh):
        assert (service, url, refresh) == ("overpass", t8.OVERPASS_URL, True)
        assert "out center" in params["data"]
        return response

    monkeypatch.setattr(t8, "MIN_ATTRACTIONS", 2)
    monkeypatch.setattr(t8.cache, "get_json", get_json)
    attractions, meta = t8.load_attractions(refresh=True)

    assert attractions["name"].tolist() == ["Space Needle", "Example park"]
    assert attractions["neighbourhood"].tolist() == ["QUEEN ANNE", "BELLTOWN"]
    assert attractions["category"].tolist() == ["attraction", "park"]
    assert attractions["has_wikipedia"].tolist() == [True, False]
    assert attractions["has_wikidata"].tolist() == [True, False]
    assert meta == {**response["_meta"], "outside_mapped_neighbourhoods": 1}


@pytest.mark.parametrize("payload,error", [
    ({"elements": [], "remark": "timed out"}, "incomplete"),
    ({"elements": []}, "At least 30"),
])
def test_incomplete_attraction_response_is_reported(monkeypatch, payload, error):
    monkeypatch.setattr(t8.cache, "get_json", lambda *args, **kwargs: payload)
    with pytest.raises(RuntimeError, match=error):
        t8.load_attractions()


@pytest.mark.parametrize("month", [7, 12])
def test_selected_month_uses_all_neighbourhoods(month):
    averages = t8.load_incident_averages(month).set_index("neighbourhood")["avg_incidents"]
    actual = pd.read_parquet(t8.INCIDENTS_PARQUET)
    expected = actual[actual["month"] == month].groupby("neighbourhood")["total"].mean()
    pd.testing.assert_series_equal(averages, expected, check_names=False)


def test_omitted_group_counts_as_zero_only_with_citywide_coverage(monkeypatch):
    data = pd.DataFrame({"neighbourhood": ["A", "A", "B"], "year": [2022, 2023, 2024],
                         "month": [7, 7, 7], "total": [5, 10, 6]})
    monkeypatch.setattr(t8.pd, "read_parquet", lambda *args, **kwargs: data)
    averages = t8.load_incident_averages(7).set_index("neighbourhood")["avg_incidents"]
    assert averages.to_dict() == {"A": 5.0, "B": 2.0}
    with pytest.raises(RuntimeError, match="missing citywide incident data"):
        t8.load_incident_averages(12)


def test_attraction_join_keeps_unknown_incidents_missing(monkeypatch):
    attractions = pd.DataFrame({"neighbourhood": ["QUEEN ANNE", "Unknown"]})
    monkeypatch.setattr(t8, "load_attractions", lambda refresh: (attractions, {"source": "cached"}))

    joined, averages, meta = t8.load_attraction_context(7)

    assert len(averages) == 58
    assert joined.loc[0, "area_avg_incidents"] == averages.set_index("neighbourhood").loc["QUEEN ANNE", "avg_incidents"]
    assert pd.isna(joined.loc[1, "area_avg_incidents"])
    assert meta == {"source": "cached"}
