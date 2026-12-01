import json
import math
import sys
from datetime import date

import pandas as pd
import pytest

from common import llm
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


def test_attraction_ranking_applies_weights_and_breaks_ties_by_name():
    attractions = pd.DataFrame({
        "name": ["E", "B", "C", "D", "A"], "osm_type": "node", "osm_id": [1, 2, 3, 4, 5],
        "has_wikipedia_or_wikidata": [True, False, True, False, True],
        "hotels_within_1km": [2, 4, None, 0, 2], "area_avg_incidents": [10, 20, None, 10, 10],
    })

    results = t8.rank_attractions(attractions)

    assert results["name"].tolist() == ["A", "E", "B", "C", "D"]
    assert results["rank"].tolist() == [1, 2, 3, 4, 5]
    assert results["score"].tolist() == [0.825, 0.825, 0.35, 0.35, 0.3]


def test_neighbourhood_ranking_uses_budget_and_distinguishes_unknown_rates():
    areas = pd.DataFrame({"neighbourhood": list("ABCDE"), "avg_incidents": [12, 5, 1, 0, 20]})
    attractions = pd.DataFrame({"neighbourhood": list("AAABDEE")})
    hotels = pd.DataFrame({"neighbourhood": list("AAABCE"), "cheapest_price": [100, 120, 1000, 200, None, 140]})

    results = t8.rank_neighbourhoods(attractions, areas, hotels, 150).set_index("neighbourhood")

    assert results.index.tolist() == ["A", "D", "E", "B", "C"]
    assert results.loc["A", "score"] == 0.85
    assert results.loc["A", "median_price"] == 110
    assert results.loc["A", "hotels_in_budget"] == 2
    assert results.loc["B", "hotels_in_budget"] == 0
    assert pd.isna(results.loc["B", "median_price"])
    assert pd.isna(results.loc["C", "hotels_in_budget"])
    assert results.loc["D", "hotels_in_budget"] == 0
    all_prices = t8.rank_neighbourhoods(attractions, areas, hotels, None).set_index("neighbourhood")
    assert all_prices.loc["A", "hotels_in_budget"] == 3
    assert all_prices.loc["A", "median_price"] == 120


@pytest.mark.parametrize("values", [[4, None, 4], [None, None, None]])
def test_constant_or_missing_factors_do_not_change_scores(values):
    assert t8._normalize(pd.Series(values), lower_is_better=True).tolist() == [0.0, 0.0, 0.0]


def test_reference_stay_uses_the_widest_cached_coverage_for_the_month(monkeypatch, tmp_path):
    monkeypatch.setattr(t8.cache, "CACHE_DIR", tmp_path)
    folder = tmp_path / "xotelo"
    folder.mkdir()
    for index, (check_in, check_out, key, has_rate) in enumerate([
        ("2026-12-12", "2026-12-14", "a", True),
        ("2026-12-27", "2026-12-30", "a", True),
        ("2026-12-27", "2026-12-30", "b", True),
        ("2026-12-27", "2026-12-30", "c", False),
        ("2025-12-27", "2025-12-30", "a", True),
        ("2025-12-27", "2025-12-30", "b", True),
    ]):
        row = {"url": f"{t8.t4_hotels.BASE_URL}/rates",
               "params": {"hotel_key": key, "chk_in": check_in, "chk_out": check_out, "adults": 2},
               "data": {"result": {"currency": "USD", "rates": [{"rate": 100}] if has_rate else []}}}
        (folder / f"{index}.json").write_text(json.dumps(row), encoding="utf-8")

    hotel_keys = {"a", "b", "c"}
    assert t8._cached_reference_stay(12, hotel_keys, date(2026, 11, 30)) == ((date(2026, 12, 27), 3, 2), {"a", "b"})
    assert t8._cached_reference_stay(7, hotel_keys, date(2026, 11, 30)) == (None, set())


@pytest.mark.parametrize("has_reference", [True, False])
def test_places_returns_ranked_tables_with_price_context(monkeypatch, has_reference):
    attractions = pd.DataFrame({"name": [f"Place {i:02}" for i in range(12)], "osm_type": "node",
                                "osm_id": range(12), "neighbourhood": "Area 1", "lat": 47.6, "lon": -122.3,
                                "has_wikipedia_or_wikidata": False, "area_avg_incidents": 10.0})
    areas = pd.DataFrame({"neighbourhood": [f"Area {i}" for i in range(7)], "avg_incidents": 10.0})
    hotels = pd.DataFrame({"hotel_key": ["h1"], "hotel": ["Hotel"], "neighbourhood": ["Area 1"],
                           "lat": [47.6], "lon": [-122.3], "cheapest_price": [99 if has_reference else None]})
    hotel_meta = {"check_in": "2026-12-27", "check_out": "2026-12-30", "nights": 3, "guests": 2} if has_reference else {}
    monkeypatch.setattr(t8, "load_attraction_context", lambda month: (attractions, areas, {"source": "cached"}))
    monkeypatch.setattr(t8, "_reference_hotel_context", lambda month: (hotels, hotel_meta))

    places, neighbourhoods = t8.places(12, 100)

    assert places["name"].tolist() == [f"Place {i:02}" for i in range(10)]
    assert neighbourhoods["rank"].tolist() == [1, 2, 3, 4, 5]
    assert neighbourhoods["neighbourhood"].iloc[0] == "Area 1"
    assert neighbourhoods["nightly_budget_usd"].eq(100).all()
    for result in (places, neighbourhoods):
        assert result.attrs["osm"]["source"] == "cached"
        assert result.attrs["hotels"] == hotel_meta
        if has_reference:
            assert result["hotel_price_basis"].eq("cached reference stay").all()
            assert result["hotel_check_in"].eq("2026-12-27").all()
        else:
            assert result["hotel_price_basis"].eq("unavailable").all()
            assert result["hotel_check_in"].isna().all()


@pytest.fixture
def ranked_tables():
    attractions = pd.DataFrame({"rank": [1], "name": ["Example attraction"], "neighbourhood": ["Example area"],
                                "area_avg_incidents": [16], "osm_id": [99999], "lat": [47.6097]})
    neighbourhoods = pd.DataFrame({"rank": [1], "neighbourhood": ["Example area"], "attractions": [1],
                                   "avg_incidents": [16], "hotels_in_budget": pd.Series([pd.NA], dtype="Int64")})
    attractions.attrs.update(osm={"retrieved_at": "2026-11-29T12:00:00+00:00"}, hotels={})
    return attractions, neighbourhoods


def test_summary_retries_an_unsupported_number(monkeypatch, ranked_tables):
    prompts = []
    replies = iter(["The area averaged 99999 reported incidents.", "The area averaged 16 reported incidents."])

    def chat(system, prompt):
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr(llm, "chat", chat)

    assert t8.summarize_places(*ranked_tables) == "The area averaged 16 reported incidents."
    assert "Example attraction" in prompts[0]
    assert "Example area" in prompts[0]
    assert "99999" not in prompts[0]
    assert "99999" in prompts[1]


@pytest.mark.parametrize("unavailable", [True, False])
def test_export_writes_tables_when_the_summary_is_unavailable(monkeypatch, tmp_path, ranked_tables, unavailable):
    def chat(system, prompt):
        if unavailable:
            raise RuntimeError("model unavailable")
        return "The area averaged 90000 reported incidents."

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(t8, "places", lambda month, budget: ranked_tables)
    monkeypatch.setattr(t8, "OUTPUT_DIR", tmp_path)

    files = t8.export_places(7, 150)

    assert [path.name for path in files] == ["t8_attractions_july.csv", "t8_neighbourhoods_july.csv", "t8_summary_july.md"]
    assert pd.read_csv(files[0])["name"].tolist() == ["Example attraction"]
    assert pd.read_csv(files[1])["neighbourhood"].tolist() == ["Example area"]
    markdown = files[2].read_text(encoding="utf-8")
    assert "A verified LLM summary is unavailable" in markdown
    assert "90000" not in markdown
    assert all(text in markdown for text in ("OpenStreetMap", "Example attraction", "Example area"))


def test_export_command_defaults_to_july_and_december(monkeypatch):
    exported = []

    def export(month, budget):
        exported.append((month, budget))
        return []

    monkeypatch.setattr(sys, "argv", ["t8_places.py", "--budget", "150"])
    monkeypatch.setattr(t8, "export_places", export)

    t8.main()

    assert exported == [(7, 150), (12, 150)]
