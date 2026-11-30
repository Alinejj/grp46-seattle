import math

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


def test_hotel_context_uses_exact_stay_and_keeps_unpriced_locations(monkeypatch):
    just_outside = math.degrees(1.001 / t8.geo.EARTH_RADIUS_KM)
    catalogue = pd.DataFrame([
        {"hotel_key": "expensive", "hotel": "Priced hotel", "lat": 0.001, "lon": 0},
        {"hotel_key": "cheap", "hotel": "Cached hotel", "lat": 0.002, "lon": 0},
        {"hotel_key": "unpriced", "hotel": "Unpriced hotel", "lat": 0.003, "lon": 0},
        {"hotel_key": "foreign", "hotel": "Non-dollar hotel", "lat": 0.004, "lon": 0},
        {"hotel_key": "outside", "hotel": "Outside hotel", "lat": just_outside, "lon": 0},
    ]).assign(neighbourhood="TEST")
    priced = pd.DataFrame({"hotel_key": ["outside", "foreign", "cheap", "expensive"],
                           "cheapest_price": [40, 60, 130, 180], "cheapest_site": "Example site"})
    timestamp = "2026-11-29T12:30:45+00:00"
    priced.attrs["price_details"] = {
        key: {"price_provider": "xotelo", "price_source": "cached" if key == "cheap" else "live",
              "price_retrieved_at_iso": timestamp, "price_currency": "CAD" if key == "foreign" else "USD",
              "price_stale": key == "cheap"}
        for key in priced["hotel_key"]
    }

    def search(check_in, nights, guests, max_price, live):
        assert (check_in, nights, guests, max_price, live) == ("2026-12-27", 3, 2, None, False)
        return priced, {"source": "live", "check_in": check_in, "nights": nights, "guests": guests}

    monkeypatch.setattr(t8.t4_hotels, "search", search)
    monkeypatch.setattr(t8.t4_hotels, "load_hotels", lambda live: catalogue)
    hotels, meta = t8.load_hotel_context("2026-12-27", 3, 2)
    attractions = pd.DataFrame({"lat": [0, 1], "lon": [0, 1]}, index=[10, 20])
    result = t8.add_nearby_hotels(attractions, hotels)

    assert meta["n_catalogue_hotels"] == 5
    assert meta["n_priced_usd_hotels"] == 3
    assert result.index.tolist() == [10, 20]
    assert result["hotels_within_1km"].tolist() == [4, 0]
    assert result["priced_hotels_within_1km"].tolist() == [2, 0]
    assert result.loc[10, "cheapest_nearby_hotel"] == "Cached hotel"
    assert result.loc[10, "cheapest_nearby_price"] == 130
    assert result.loc[10, "cheapest_nearby_price_source"] == "cached"
    assert result.loc[10, "cheapest_nearby_price_retrieved_at"] == timestamp
    assert result.loc[10, "cheapest_nearby_price_stale"]
    assert pd.isna(result.loc[20, "cheapest_nearby_price"])


@pytest.mark.parametrize("catalogue_available", [True, False])
def test_hotel_context_with_no_rates(monkeypatch, catalogue_available):
    prices = pd.DataFrame()
    prices.attrs["price_details"] = {}
    catalogue = pd.DataFrame()
    if catalogue_available:
        catalogue = pd.DataFrame({"hotel_key": ["h1"], "hotel": ["Hotel"], "lat": [47.6], "lon": [-122.3],
                                  "neighbourhood": ["TEST"]})
    monkeypatch.setattr(t8.t4_hotels, "search", lambda *args, **kwargs: (prices, {"source": "cached"}))
    monkeypatch.setattr(t8.t4_hotels, "load_hotels", lambda live: catalogue)

    hotels, meta = t8.load_hotel_context("2026-12-27", 3, 2)
    result = t8.add_nearby_hotels(pd.DataFrame({"lat": [47.6], "lon": [-122.3]}), hotels)

    assert meta["n_priced_usd_hotels"] == 0
    assert pd.isna(result.loc[0, "cheapest_nearby_price"])
    if catalogue_available:
        assert result.loc[0, "hotels_within_1km"] == 1
        assert result.loc[0, "priced_hotels_within_1km"] == 0
    else:
        assert pd.isna(result.loc[0, "hotels_within_1km"])
        assert pd.isna(result.loc[0, "priced_hotels_within_1km"])


def test_serpapi_context_uses_fallback_locations_and_cached_status(monkeypatch):
    t4 = t8.t4_hotels
    monkeypatch.setenv("SERPAPI_KEY", "test")
    monkeypatch.setattr(t4, "load_hotels", lambda live: pd.DataFrame())
    monkeypatch.setattr(t4, "_top5", lambda month: ([], False))
    monkeypatch.setattr(t4, "last_table", None)
    monkeypatch.setattr(t4, "last_meta", None)
    monkeypatch.setattr(t4.cache, "get_json", lambda *args: {
        "properties": [{"name": "Fallback hotel", "gps_coordinates": {"latitude": 47.6, "longitude": -122.3},
                        "rate_per_night": {"extracted_lowest": 150}}],
        "_meta": {"source": "cached", "retrieved_at": "2026-11-29T12:30:45+00:00", "stale": False},
    })

    hotels, meta = t8.load_hotel_context("2026-12-27", 3, 2)

    assert meta["catalogue_provider"] == "serpapi"
    assert hotels["hotel"].tolist() == ["Fallback hotel"]
    assert hotels["price_provider"].tolist() == ["serpapi"]
    assert hotels["price_source"].tolist() == ["cached"]
