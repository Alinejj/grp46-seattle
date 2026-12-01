"""run the safestay chat and map locally with streamlit"""

from calendar import month_name

import pandas as pd
import streamlit as st

from common.cache import cache_age
from common.perf import profile_request, stage, timed
from common.search_mode import CACHE_ONLY, CACHE_PREFERRED, FULL_CATALOGUE, LIVE_REFRESH, use_progress
from tasks.t5_assistant import respond
from tasks.t8_places import load_places_results

INCIDENT_SOURCE = "Seattle Police Department reported incidents, 2022–2024"
OSM_SOURCE = "© OpenStreetMap contributors (ODbL) via Overpass"
HOTEL_SEARCH_LABELS = {CACHE_PREFERRED: "Cache preferred", CACHE_ONLY: "Cache only",
                       LIVE_REFRESH: "Live refresh", FULL_CATALOGUE: "Search full catalogue"}
ATTRACTION_COLUMNS = {
    "rank": "Rank",
    "name": "Attraction",
    "category": "Category",
    "neighbourhood": "Neighbourhood",
    "area_avg_incidents": "Average reported incidents",
    "hotels_within_1km": "Hotels within 1 km",
    "priced_hotels_within_1km": "Priced hotels within 1 km",
    "cheapest_nearby_hotel": "Lowest-priced nearby hotel",
    "cheapest_nearby_price": "Lowest nightly rate (USD)",
    "cheapest_nearby_price_source": "Rate status",
    "cheapest_nearby_price_retrieved_at": "Rate retrieved at",
}
NEIGHBOURHOOD_COLUMNS = {
    "rank": "Rank",
    "neighbourhood": "Neighbourhood",
    "attractions": "Attractions",
    "avg_incidents": "Average reported incidents",
    "priced_hotels": "Priced hotels",
    "hotels_in_budget": "Hotels within budget",
    "median_price": "Median nightly rate (USD)",
}


@st.cache_data(ttl=300, show_spinner=False)
def map_data(month, budget):
    return load_places_results(month, budget)


def display_message(message):
    with st.chat_message(message["role"]):
        if message.get("plain_text"):
            st.text(message["content"])
        else:
            st.markdown(message["content"])
        for source in message.get("sources", []):
            st.caption(source)


def chat_page():
    st.title("SafeStay chat")
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("assistant_state", {})
    if st.button("New conversation"):
        st.session_state["chat_history"] = []
        st.session_state["assistant_state"] = {}

    modes = list(HOTEL_SEARCH_LABELS)
    selected_mode = st.session_state.get("hotel_search_mode", CACHE_PREFERRED)
    mode = st.sidebar.selectbox(
        "Hotel search mode", modes, index=modes.index(selected_mode), format_func=HOTEL_SEARCH_LABELS.__getitem__,
        key="_hotel_search_mode",
        help="Cache preferred fills a limited number of gaps. Cache only keeps the entire chat turn offline. "
             "Live refresh requests fresh prices for a limited set. Search full catalogue checks every hotel "
             "and reuses quotes for the exact stay.",
    )
    st.session_state["hotel_search_mode"] = mode
    if mode == FULL_CATALOGUE:
        st.sidebar.caption("A full search can take several minutes when rates are missing from the cache.")
    history = st.session_state["chat_history"]
    for message in history:
        display_message(message)

    prompt = st.chat_input("Ask about your Seattle trip")
    if not prompt or not prompt.strip():
        return

    message = {"role": "user", "content": prompt.strip()}
    history.append(message)
    display_message(message)
    state = {**st.session_state["assistant_state"], "hotel_search_mode": mode}
    progress = None

    def update_progress(checked, total, priced, in_budget):
        nonlocal progress
        progress_text = f"Checked {checked} of {total} hotels. {priced} returned quotes."
        if in_budget is not None:
            progress_text += f" {in_budget} within budget."
        if progress is None:
            progress = st.progress(checked / total, text=progress_text)
        else:
            progress.progress(checked / total, text=progress_text)

    with st.spinner("Looking up your trip details…"):
        try:
            with use_progress(update_progress):
                reply, new_state, sources = respond(message["content"], state)
        except Exception:
            reply, new_state, sources = "SafeStay couldn’t answer this request. Please try again.", state, []
        finally:
            if progress is not None:
                progress.empty()

    st.session_state["assistant_state"] = new_state
    response = {"role": "assistant", "content": reply, "sources": sources,
                "plain_text": new_state.get("last_result", {}).get("number_check") == "fail"}
    history.append(response)
    display_message(response)


def hotel_source(hotels, meta):
    timestamps = hotels["price_retrieved_at_iso"].dropna()
    if timestamps.empty:
        return "Hotel locations from Xotelo. Reference rates are unavailable for the selected month."
    retrieved_at, age_hours = cache_age(timestamps.min())
    return (f"Xotelo cached reference stay from {meta['check_in']} to {meta['check_out']} for {meta['guests']} guests "
            f"over {meta['nights']} nights. Oldest displayed rate retrieved {retrieved_at} ({age_hours:.1f} hours old).")


def hotel_rates_table(hotels, source):
    with st.expander("Hotel rate details"):
        priced = hotels.loc[hotels["cheapest_price"].notna()].copy()
        if priced.empty:
            st.info("Reference rates are unavailable for the selected month.")
            st.caption(source)
            return

        priced["retrieved_at"] = priced["price_retrieved_at_iso"].map(lambda stamp: cache_age(stamp)[0])
        priced["age_hours"] = priced["price_retrieved_at_iso"].map(lambda stamp: cache_age(stamp)[1])
        columns = {"hotel": "Hotel", "neighbourhood": "Neighbourhood", "cheapest_price": "Nightly rate (USD)",
                   "cheapest_site": "Booking site", "price_source": "Rate status", "retrieved_at": "Retrieved at",
                   "age_hours": "Age (hours)"}
        priced = priced.sort_values(["cheapest_price", "hotel"])
        st.dataframe(priced[list(columns)].rename(columns=columns), hide_index=True)
        st.caption(source)


@timed("map.render")
def map_page():
    st.title("Explore Seattle")
    month, budget = st.session_state.get("map_selection", (12, 150.0))
    with st.form("map_filters"):
        first, second = st.columns(2)
        selected_month = first.selectbox("Month", range(1, 13), index=month - 1, format_func=month_name.__getitem__)
        selected_budget = second.number_input("Maximum nightly hotel budget (USD)", min_value=0.0, value=budget, step=5.0)
        if st.form_submit_button("Show map"):
            month, budget = selected_month, selected_budget
            st.session_state["map_selection"] = (month, budget)

    try:
        with st.spinner("Loading Seattle attractions and hotel data…"):
            with stage("map.load_results"):
                top_attractions, top_neighbourhoods, attractions, hotels = map_data(month, budget)
    except (OSError, RuntimeError, ValueError):
        st.error("The Seattle map data is unavailable right now. Please try again.")
        return

    markers = pd.concat([attractions[["lat", "lon"]].assign(colour="#c25412"),
                         hotels[["lat", "lon"]].assign(colour="#1859b6")], ignore_index=True)
    st.map(markers, latitude="lat", longitude="lon", color="colour", size=40)
    st.caption(":blue[●] Hotels · :orange[●] Attractions")
    st.caption("© OpenStreetMap contributors")

    osm_time = top_attractions.attrs["osm"]["retrieved_at"]
    price_source = hotel_source(hotels, top_attractions.attrs["hotels"])
    st.subheader(f"Top attractions for {month_name[month]}")
    st.dataframe(top_attractions[list(ATTRACTION_COLUMNS)].rename(columns=ATTRACTION_COLUMNS), hide_index=True)
    st.caption(f"{OSM_SOURCE}, retrieved {osm_time}. {INCIDENT_SOURCE}.")
    st.caption(price_source)

    st.subheader(f"Top neighbourhoods for {month_name[month]}")
    st.dataframe(top_neighbourhoods[list(NEIGHBOURHOOD_COLUMNS)].rename(columns=NEIGHBOURHOOD_COLUMNS), hide_index=True)
    st.caption(f"{OSM_SOURCE}, retrieved {osm_time}. {INCIDENT_SOURCE}.")
    st.caption(price_source)
    hotel_rates_table(hotels, price_source)


@profile_request("streamlit.render")
def main():
    st.set_page_config(page_title="SafeStay Seattle", layout="wide")
    page = st.sidebar.radio("Page", ("Chat", "Map"))
    if page == "Chat":
        chat_page()
    else:
        map_page()


if __name__ == "__main__":
    main()
