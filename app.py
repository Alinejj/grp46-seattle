"""run the safestay chat and map locally with streamlit"""

from calendar import month_name

import pandas as pd
import streamlit as st

from common.cache import cache_age
from tasks.t5_assistant import respond
from tasks.t8_places import load_places_results

INCIDENT_SOURCE = "Seattle Police Department reported incidents, 2022–2024"
OSM_SOURCE = "© OpenStreetMap contributors (ODbL) via Overpass"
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

    refresh_prices = st.sidebar.toggle("Refresh hotel search prices", help="Request live rates for hotel searches.")
    history = st.session_state["chat_history"]
    for message in history:
        display_message(message)

    prompt = st.chat_input("Ask about your Seattle trip")
    if not prompt or not prompt.strip():
        return

    message = {"role": "user", "content": prompt.strip()}
    history.append(message)
    display_message(message)
    state = {**st.session_state["assistant_state"], "refresh_hotel_prices": refresh_prices}
    with st.spinner("Looking up your trip details…"):
        try:
            reply, new_state, sources = respond(message["content"], state)
        except Exception:
            reply, new_state, sources = "SafeStay couldn’t answer this request. Please try again.", state, []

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


def main():
    st.set_page_config(page_title="SafeStay Seattle", layout="wide")
    page = st.sidebar.radio("Page", ("Chat", "Map"))
    if page == "Chat":
        chat_page()
    else:
        map_page()


if __name__ == "__main__":
    main()
