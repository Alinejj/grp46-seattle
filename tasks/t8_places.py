"""seattle attractions from openstreetmap and their reported incident counts"""

import pandas as pd

from common import cache, geo
from tasks.t2_outlook import DATA as INCIDENTS_PARQUET

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
SEATTLE_BBOX = "47.49,-122.45,47.74,-122.23"  # south, west, north, east
TOURISM_TYPES = ("museum", "gallery", "viewpoint", "zoo", "aquarium", "theme_park", "attraction")
MIN_ATTRACTIONS = 30
INCIDENT_YEARS = (2022, 2023, 2024)

OVERPASS_QUERY = f"""[out:json][timeout:20][bbox:{SEATTLE_BBOX}];
(
  nwr["tourism"~"^({'|'.join(TOURISM_TYPES)})$"]["name"];
  nwr["leisure"="park"]["name"];
);
out center;"""


def _parse_attraction(element):
    if not isinstance(element, dict):
        return None
    osm_type, osm_id = element.get("type"), element.get("id")
    tags = element.get("tags")
    if osm_type not in ("node", "way", "relation") or type(osm_id) is not int or not isinstance(tags, dict):
        return None

    name, category = tags.get("name"), tags.get("tourism")
    if not isinstance(name, str) or not name.strip():
        return None
    if category not in TOURISM_TYPES:
        if tags.get("leisure") != "park":
            return None
        category = "park"

    point = element if osm_type == "node" else element.get("center")  # ways and relations use a centre
    if not isinstance(point, dict):
        return None
    lat, lon = point.get("lat"), point.get("lon")
    if type(lat) not in (int, float) or type(lon) not in (int, float):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None

    return {"osm_type": osm_type, "osm_id": osm_id, "name": name.strip(), "category": category,
            "lat": lat, "lon": lon, "has_wikipedia": bool(tags.get("wikipedia")),
            "has_wikidata": bool(tags.get("wikidata"))}


def load_attractions(refresh=False):
    """return mapped seattle attractions and overpass response metadata"""
    try:
        response = cache.get_json("overpass", OVERPASS_URL, {"data": OVERPASS_QUERY}, refresh=refresh)
    except RuntimeError as err:
        raise RuntimeError(f"Seattle attractions are unavailable from Overpass. {err}") from None

    elements = response.get("elements")
    if response.get("remark") or not isinstance(elements, list):
        raise RuntimeError("Overpass returned an incomplete attraction response. Try refreshing it.")

    rows, seen_ids, by_name = [], set(), {}
    outside = 0
    for element in elements:
        row = _parse_attraction(element)
        if row is None:
            continue
        osm_key = (row["osm_type"], row["osm_id"])  # osm ids are scoped by type
        if osm_key in seen_ids:
            continue
        seen_ids.add(osm_key)

        row["neighbourhood"] = geo.find_neighbourhood(row["lat"], row["lon"])
        if row["neighbourhood"] is None:
            outside += 1
            continue

        # merge nearby copies of a place mapped as a point and an area
        name_key = " ".join(row["name"].casefold().split())
        same_name = by_name.setdefault(name_key, [])
        duplicate = next((other for other in same_name
                          if geo.haversine_km(row["lat"], row["lon"], other["lat"], other["lon"]) <= 0.1), None)
        if duplicate is not None:
            duplicate["has_wikipedia"] |= row["has_wikipedia"]
            duplicate["has_wikidata"] |= row["has_wikidata"]
            continue
        same_name.append(row)
        rows.append(row)

    if len(rows) < MIN_ATTRACTIONS:
        raise RuntimeError(f"Overpass returned only {len(rows)} valid, mapped Seattle attractions. "
                           f"At least {MIN_ATTRACTIONS} are needed. Try refreshing the response.")

    attractions = pd.DataFrame(rows)
    attractions["has_wikipedia_or_wikidata"] = attractions["has_wikipedia"] | attractions["has_wikidata"]
    return attractions, {**response["_meta"], "outside_mapped_neighbourhoods": outside}


def load_incident_averages(month):
    """return the selected month's average for every task 1 neighbourhood"""
    try:
        month = int(str(month))
    except ValueError:
        raise ValueError("Month must be a whole number from 1 to 12.") from None
    if not 1 <= month <= 12:
        raise ValueError("Month must be a whole number from 1 to 12.")
    if not INCIDENTS_PARQUET.exists():
        raise RuntimeError("The processed Task 1 incident data is missing.")

    data = pd.read_parquet(INCIDENTS_PARQUET, columns=["neighbourhood", "year", "month", "total"])
    data = data[data["year"].isin(INCIDENT_YEARS)]
    selected = data[data["month"] == month]
    if set(selected["year"]) != set(INCIDENT_YEARS) or selected["total"].isna().any():
        raise RuntimeError("The selected month is missing citywide incident data for 2022–2024.")

    # match task 2 by filling omitted groups with zero after checking citywide coverage
    neighbourhoods = sorted(data["neighbourhood"].unique())
    totals = selected.groupby("neighbourhood")["total"].sum().reindex(neighbourhoods, fill_value=0)
    return totals.div(len(INCIDENT_YEARS)).rename("avg_incidents").reset_index()


def load_attraction_context(month, refresh=False):
    """return attractions with incident counts, all neighbourhood averages, and osm metadata"""
    incident_averages = load_incident_averages(month)
    attractions, meta = load_attractions(refresh=refresh)
    attractions = attractions.merge(incident_averages, on="neighbourhood", how="left", validate="many_to_one")
    return attractions.rename(columns={"avg_incidents": "area_avg_incidents"}), incident_averages, meta
