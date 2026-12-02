from calendar import month_abbr, month_name
from datetime import date
from html import escape

import pandas as pd
import pydeck as pdk
import streamlit as st

from common.cache import cache_age
from common.perf import profile_request, stage, timed
from common.search_mode import CACHE_ONLY, CACHE_PREFERRED, LIVE_REFRESH, use_progress
from tasks.t5_assistant import respond
from tasks.t8_places import load_places_results

INCIDENT_SOURCE = "Seattle Police Department reported incidents, 2022–2024"
OSM_SOURCE = "© OpenStreetMap contributors (ODbL) via Overpass"
HOTEL_SEARCH_LABELS = {CACHE_PREFERRED: "Cache preferred", CACHE_ONLY: "Cache only", LIVE_REFRESH: "Live refresh"}
HOTEL_SEARCH_NOTES = {
    CACHE_PREFERRED: "Saved prices first. Looks up a few hotels live only when none of the saved ones fit.",
    CACHE_ONLY: "Never goes online. Everything comes from saved data.",
    LIVE_REFRESH: "Fetches fresh prices for up to 20 hotels for your exact stay, in about a minute.",
}
INTENT_LABELS = {"outlook": "Reported incidents by area", "hotels": "Hotel search", "nearby": "Hotels nearby",
                 "best_month": "Best month to visit", "places": "Places to see"}
CATEGORY_LABELS = {"park": "Park", "viewpoint": "Viewpoint", "museum": "Museum", "gallery": "Gallery",
                   "attraction": "Landmark", "zoo": "Zoo", "aquarium": "Aquarium", "theme_park": "Theme park"}
SUGGESTIONS = [
    "Which neighbourhoods had the most reported incidents in July?",
    "Find me a hotel in Seattle",
    "What's the best month to visit?",
    "Where should I stay for museums in September, under $180 a night?",
]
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

SKYLINE = """
<svg class="ss-skyline" viewBox="0 0 640 200" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
  <path d="M250 200 L395 92 L420 104 L438 96 L560 200 Z" fill="#FFFFFF" opacity="0.10"/>
  <path d="M370 111 L395 92 L420 104 L438 96 L458 113 L440 108 L420 114 L400 106 Z" fill="#FFFFFF" opacity="0.22"/>
  <g fill="#FFFFFF" opacity="0.16">
    <rect x="20" y="150" width="26" height="50"/><rect x="50" y="128" width="20" height="72"/>
    <rect x="74" y="140" width="30" height="60"/><rect x="108" y="112" width="22" height="88"/>
    <rect x="134" y="134" width="28" height="66"/><rect x="452" y="120" width="24" height="80"/>
    <rect x="480" y="98" width="30" height="102"/><rect x="514" y="132" width="22" height="68"/>
    <rect x="540" y="84" width="26" height="116"/><rect x="570" y="116" width="34" height="84"/>
    <rect x="608" y="138" width="24" height="62"/>
  </g>
  <g fill="#FFFFFF" opacity="0.38">
    <rect x="203" y="70" width="5" height="130"/>
    <path d="M196 200 L203 96 L208 96 L215 200 Z" opacity="0.6"/>
    <ellipse cx="205.5" cy="66" rx="26" ry="6"/>
    <rect x="192" y="58" width="27" height="6" rx="2"/>
    <rect x="204.5" y="30" width="2" height="28"/>
  </g>
</svg>
"""

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=Inter:wght@400;500;600&display=swap');

:root {
  --periwinkle: #756AE0; --sky: #3BA3E6; --teal: #0FB7C2; --turquoise: #26D0CE;
  --ink: #1B1D3A; --night: #1C1D3D; --deep-teal: #0A7F88; --deep-violet: #4F45B8;
  --paper: #F4F6FB; --card: #FFFFFF; --line: #E1E5F0; --muted: #5D6478;
}
html, body, [class*="css"], .stMarkdown, .stText, input, textarea, button { font-family: 'Inter', sans-serif; }
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 7rem; max-width: 1240px; }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #FFFFFF 0%, #F1F0FD 55%, #E9F8FA 100%); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] { background: #FFFFFF; border: 1px solid #D6DAEA; border-radius: 10px; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] input { color: var(--ink) !important; -webkit-text-fill-color: var(--ink); }
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill: var(--muted); }
.ss-brand { font-family: 'Fraunces', serif; font-size: 30px; font-weight: 600; line-height: 1.1;
  background: linear-gradient(90deg, #756AE0, #3BA3E6 55%, #0FB7C2); -webkit-background-clip: text; background-clip: text;
  color: transparent !important; -webkit-text-fill-color: transparent; display: inline-block; }
.ss-brand-sub { font-size: 11px; letter-spacing: .18em; text-transform: uppercase; color: var(--deep-teal) !important; margin: 8px 0 22px; }
.ss-side-label { font-size: 11px; letter-spacing: .14em; text-transform: uppercase; color: #8A90A6 !important; margin: 26px 0 8px; }
.ss-side-note { font-size: 13px; line-height: 1.5; color: var(--muted) !important; }
.ss-side-foot { font-size: 12px; line-height: 1.6; color: #7A8197 !important; border-top: 1px solid #DDE1EE; padding-top: 14px; margin-top: 28px; }

/* hero */
.ss-hero { position: relative; overflow: hidden; border-radius: 18px; padding: 34px 40px 36px;
  background: linear-gradient(115deg, #756AE0 0%, #3BA3E6 48%, #0FB7C2 78%, #26D0CE 100%); margin-bottom: 26px; }
.ss-hero-text { position: relative; z-index: 1; max-width: 620px; }
.ss-eyebrow { font-size: 12px; letter-spacing: .18em; text-transform: uppercase; color: rgba(255,255,255,.85); margin-bottom: 12px; }
.ss-hero h1 { font-family: 'Fraunces', serif; font-weight: 600; font-size: 40px; line-height: 1.1; color: #FFFFFF; margin: 0 0 12px; padding: 0; }
.ss-hero p { color: rgba(255,255,255,.92); font-size: 15.5px; line-height: 1.6; margin: 0; }
.ss-skyline { position: absolute; right: 0; bottom: 0; height: 88%; width: 44%; }

/* cards and panels */
.ss-panel { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 20px 22px; margin-bottom: 16px; }
.ss-panel h4 { font-family: 'Fraunces', serif; font-weight: 600; font-size: 19px; color: var(--ink); margin: 0 0 14px; padding: 0; }
.ss-row { display: flex; justify-content: space-between; gap: 12px; padding: 9px 0; border-bottom: 1px solid #ECEFF6; font-size: 14px; }
.ss-row:last-child { border-bottom: none; }
.ss-row span:first-child { color: var(--muted); }
.ss-row span:last-child { color: var(--ink); font-weight: 600; text-align: right; }
.ss-row .empty { color: #A9AEBE !important; font-weight: 400 !important; }
.ss-small { font-size: 12.5px; color: var(--muted); line-height: 1.55; }

/* chat */
[data-testid="stChatMessage"] { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 14px 18px; margin-bottom: 12px; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { background: #E8F8F8; border-color: #C4ECEC; }
[data-testid="stChatMessageAvatarCustom"] { background: var(--periwinkle); border: none; border-radius: 10px; }
[data-testid="stChatMessageAvatarCustom"] span { color: #FFFFFF !important; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageAvatarCustom"] { background: var(--teal); }
[data-testid="stChatInput"] { border-radius: 14px; border: 1px solid var(--line); background: var(--card); }
.ss-sources { margin-top: 12px; padding-top: 10px; border-top: 1px dashed #D9DEEA; }
.ss-sources-label { font-size: 10.5px; letter-spacing: .14em; text-transform: uppercase; color: #8A90A6; margin-bottom: 6px; }
.ss-source { display: block; font-size: 12.5px; color: #4E5570; line-height: 1.5; padding-left: 12px; position: relative; }
.ss-source:before { content: ""; position: absolute; left: 0; top: 8px; width: 5px; height: 5px; border-radius: 50%; background: var(--teal); }
.ss-label { font-size: 11px; letter-spacing: .14em; text-transform: uppercase; color: #8A90A6; margin: 6px 0 10px; }
.ss-welcome { font-family: 'Fraunces', serif; font-size: 22px; color: var(--ink); margin: 4px 0 6px; }

/* buttons */
.stButton > button { border-radius: 999px; border: 1px solid var(--line); background: var(--card); color: var(--ink);
  font-size: 13.5px; text-align: left; justify-content: flex-start; padding: 8px 16px; }
.stButton > button > div { justify-content: flex-start; width: 100%; }
.stButton > button[kind="primary"] > div { justify-content: center; }
.stButton > button .stMarkdownEllipsis, .stButton > button p { white-space: normal; overflow: visible; text-overflow: clip; text-align: left; }
.stButton > button:hover { border-color: var(--periwinkle); color: var(--deep-violet); }
.stButton > button[kind="primary"] { background: linear-gradient(90deg, #756AE0, #3BA3E6); color: #FFFFFF; border: none; justify-content: center; margin-top: 8px; }
.stButton > button[kind="primary"]:hover { background: linear-gradient(90deg, #4F45B8, #0FB7C2); color: #FFFFFF; }
[data-testid="stFormSubmitButton"] > button { background: linear-gradient(90deg, #756AE0, #3BA3E6); color: #fff; border: none; border-radius: 999px; padding: 8px 22px; }

/* map page */
.ss-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 20px; }
.ss-stat { background: var(--card); border: 1px solid var(--line); border-top: 4px solid var(--sky); border-radius: 14px; padding: 16px 18px; }
.ss-stat b { display: block; font-family: 'Fraunces', serif; font-weight: 600; font-size: 28px; color: var(--ink); line-height: 1.1; }
.ss-stat span { font-size: 12.5px; color: var(--muted); }
.ss-legend { display: flex; gap: 18px; font-size: 13px; color: var(--muted); margin: 8px 0 26px; flex-wrap: wrap; }
.ss-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }
.ss-section { font-family: 'Fraunces', serif; font-weight: 600; font-size: 24px; color: var(--ink); margin: 6px 0 14px; }
.ss-item { display: grid; grid-template-columns: 34px 1fr auto; gap: 12px; align-items: start; background: var(--card);
  border: 1px solid var(--line); border-radius: 12px; padding: 12px 16px; margin-bottom: 8px; }
.ss-rank { font-family: 'Fraunces', serif; font-size: 20px; color: var(--periwinkle); line-height: 1.2; }
.ss-name { font-weight: 600; color: var(--ink); font-size: 15px; }
.ss-meta { font-size: 12.5px; color: var(--muted); margin-top: 2px; line-height: 1.5; }
.ss-price { text-align: right; font-size: 12px; color: var(--muted); max-width: 170px; line-height: 1.4; }
.ss-price b { display: block; font-size: 16px; color: var(--deep-teal); }
.ss-tag { display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #EEEDFC; color: #4F45B8; margin-right: 6px; }
[data-testid="stExpander"] { background: var(--card); border-radius: 12px; }
</style>
"""


def nice_name(name):
    """CAPITOL HILL -> Capitol Hill, keeping short codes like SLU in capitals"""
    if not isinstance(name, str):
        return "—"
    words = name.title().split("/")
    return "/".join("SLU" if word.upper() == "SLU" else word for word in words)


def money(value):
    return f"${value:,.0f}" if pd.notna(value) else "—"


def hero(eyebrow, title, text):
    st.markdown(f"""<div class="ss-hero"><div class="ss-hero-text"><div class="ss-eyebrow">{eyebrow}</div>
<h1>{title}</h1><p>{text}</p></div>{SKYLINE}</div>""", unsafe_allow_html=True)


@st.cache_data(ttl=300, show_spinner=False)
def map_data(month, budget):
    return load_places_results(month, budget)


def display_message(message):
    avatar = ":material/person:" if message["role"] == "user" else ":material/explore:"
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("plain_text"):
            st.text(message["content"])
        else:
            st.markdown(message["content"])
        sources = message.get("sources", [])
        if sources:
            items = "".join(f'<span class="ss-source">{escape(source)}</span>' for source in sources)
            st.markdown(f'<div class="ss-sources"><div class="ss-sources-label">Sources</div>{items}</div>',
                        unsafe_allow_html=True)


def trip_panel(collected):
    """the details the assistant has collected so far"""
    def row(label, value):
        shown = escape(str(value)) if value not in (None, "", []) else '<span class="empty">Not given yet</span>'
        return f'<div class="ss-row"><span>{label}</span><span>{shown}</span></div>'

    check_in = collected.get("check_in")
    if check_in:
        check_in = date.fromisoformat(check_in).strftime("%a %d %b %Y")
    budget = collected.get("max_price_per_night")
    month = collected.get("month")
    rows = "".join([
        row("Looking for", INTENT_LABELS.get(collected.get("intent"))),
        row("Check-in", check_in),
        row("Nights", collected.get("nights")),
        row("Guests", collected.get("guests")),
        row("Budget per night", f"${budget:,.0f}" if budget else None),
        row("Month", month_name[month] if month else None),
        row("Hotel", collected.get("hotel_name")),
    ])
    st.markdown(f'<div class="ss-panel"><h4>Your trip so far</h4>{rows}</div>', unsafe_allow_html=True)


def queue_prompt(text):
    st.session_state["queued_prompt"] = text


def chat_page(mode):
    hero("Seattle, Washington · Trip desk", "Plan your Seattle stay on real data.",
         "Ask in plain English. Answers come from three years of police reports, hotel prices from "
         "30 booking sites and 627 places to see, and every number is checked against the data.")
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("assistant_state", {})

    main, side = st.columns([2.2, 1], gap="large")
    history = st.session_state["chat_history"]
    with main:
        if not history:
            st.markdown('<div class="ss-welcome">Where would you like to start?</div>'
                        '<div class="ss-small">Pick a question on the right, or type your own below. '
                        'If something is missing, like your dates or budget, SafeStay will ask.</div>',
                        unsafe_allow_html=True)
        for message in history:
            display_message(message)

    prompt = st.chat_input("Ask about hotels, neighbourhoods, the best month or places to see")
    if not prompt:
        prompt = st.session_state.pop("queued_prompt", None)

    if prompt and prompt.strip():
        message = {"role": "user", "content": prompt.strip()}
        history.append(message)
        state = {**st.session_state["assistant_state"], "hotel_search_mode": mode}
        with main:
            display_message(message)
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

            with st.spinner("Checking the data…"):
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

    with side:
        trip_panel(st.session_state["assistant_state"].get("collected", {}))
        st.markdown('<div class="ss-label">Try asking</div>', unsafe_allow_html=True)
        for i, suggestion in enumerate(SUGGESTIONS):
            st.button(suggestion, key=f"suggest_{i}", on_click=queue_prompt, args=(suggestion,),
                      use_container_width=True)
        if st.button("Start a new conversation", key="new_chat", type="primary", use_container_width=True):
            st.session_state["chat_history"] = []
            st.session_state["assistant_state"] = {}
            st.rerun()


def hotel_source(hotels, meta):
    timestamps = hotels["price_retrieved_at_iso"].dropna()
    if timestamps.empty:
        return "Hotel locations from Xotelo. Reference rates are unavailable for the selected month."
    retrieved_at, age_hours = cache_age(timestamps.min())
    return (f"Xotelo cached reference stay from {meta['check_in']} to {meta['check_out']} for {meta['guests']} guests "
            f"over {meta['nights']} nights. Oldest displayed rate retrieved {retrieved_at} ({age_hours:.1f} hours old).")


def hotel_rates_table(hotels, source):
    with st.expander("All hotel rates for this month"):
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


def map_layers(attractions, hotels):
    places = attractions.assign(
        title=attractions["name"],
        subtitle=attractions["category"].map(lambda c: CATEGORY_LABELS.get(c, str(c).title())) + " · "
        + attractions["neighbourhood"].map(nice_name),
        detail="Attraction",
    )
    stays = hotels.assign(
        title=hotels["hotel"],
        subtitle=hotels["neighbourhood"].map(nice_name),
        detail=hotels["cheapest_price"].map(lambda p: f"From {money(p)} a night" if pd.notna(p) else "No rate for this month"),
    )
    common = {"get_position": "[lon, lat]", "pickable": True, "radius_min_pixels": 4, "radius_max_pixels": 12,
              "stroked": True, "get_line_color": [255, 255, 255], "line_width_min_pixels": 1}
    return [
        pdk.Layer("ScatterplotLayer", places[["lat", "lon", "title", "subtitle", "detail"]],
                  get_fill_color=[117, 106, 224, 220], get_radius=70, **common),
        pdk.Layer("ScatterplotLayer", stays[["lat", "lon", "title", "subtitle", "detail"]],
                  get_fill_color=[15, 183, 194, 230], get_radius=80, **common),
    ]


def attraction_list(top_attractions):
    items = []
    for _, row in top_attractions.iterrows():
        category = CATEGORY_LABELS.get(row["category"], str(row["category"]).title())
        price = (f'<b>{money(row["cheapest_nearby_price"])}</b>{escape(str(row["cheapest_nearby_hotel"]))}'
                 if pd.notna(row.get("cheapest_nearby_price")) else "<b>—</b>no priced hotel")
        items.append(
            f'<div class="ss-item"><div class="ss-rank">{int(row["rank"])}</div><div>'
            f'<div class="ss-name">{escape(str(row["name"]))}</div>'
            f'<div class="ss-meta"><span class="ss-tag">{category}</span>{escape(nice_name(row["neighbourhood"]))}'
            f' · {int(row["hotels_within_1km"])} hotels within 1 km · {row["area_avg_incidents"]:.1f} reported incidents</div>'
            f'</div><div class="ss-price">{price}</div></div>')
    st.markdown("".join(items), unsafe_allow_html=True)


def neighbourhood_list(top_neighbourhoods):
    items = []
    for _, row in top_neighbourhoods.iterrows():
        in_budget = int(row["hotels_in_budget"]) if pd.notna(row["hotels_in_budget"]) else 0
        items.append(
            f'<div class="ss-item"><div class="ss-rank">{int(row["rank"])}</div><div>'
            f'<div class="ss-name">{escape(nice_name(row["neighbourhood"]))}</div>'
            f'<div class="ss-meta">{int(row["attractions"])} attractions · {row["avg_incidents"]:.1f} reported incidents'
            f' · {in_budget} hotels within budget</div></div>'
            f'<div class="ss-price"><b>{money(row["median_price"])}</b>'
            f'{"median rate" if pd.notna(row["median_price"]) else "no rates in budget"}</div></div>')
    st.markdown("".join(items), unsafe_allow_html=True)


@timed("map.render")
def map_page():
    hero("Seattle, Washington · City map", "Where to go, and where to stay.",
         "Attractions from OpenStreetMap and the hotels around them, ranked for the month you travel. "
         "Reported incidents count for under a third of any score.")
    month, budget = st.session_state.get("map_selection", (12, 150.0))
    with st.form("map_filters", border=False):
        first, second, third = st.columns([1.2, 1.2, 0.6], vertical_alignment="bottom")
        selected_month = first.selectbox("Month", range(1, 13), index=month - 1, format_func=month_name.__getitem__)
        selected_budget = second.number_input("Nightly hotel budget (USD)", min_value=0.0, value=budget, step=5.0)
        if third.form_submit_button("Show map"):
            month, budget = selected_month, selected_budget
            st.session_state["map_selection"] = (month, budget)

    try:
        with st.spinner("Loading Seattle attractions and hotel data…"):
            with stage("map.load_results"):
                top_attractions, top_neighbourhoods, attractions, hotels = map_data(month, budget)
    except (OSError, RuntimeError, ValueError):
        st.error("The Seattle map data is unavailable right now. Please try again.")
        return

    meta = top_attractions.attrs["hotels"]
    priced = hotels["cheapest_price"].notna()
    if priced.any():
        check_in, check_out = date.fromisoformat(meta["check_in"]), date.fromisoformat(meta["check_out"])
        budget_stat = (f'<b>{int(hotels.loc[priced, "cheapest_price"].le(budget).sum())} of {int(priced.sum())}</b>'
                       f'<span>priced hotels at or under {money(budget)} a night</span>')
        stay_stat = (f'<b>{month_abbr[check_in.month]} {check_in.day}–{check_out.day}</b>'
                     f'<span>reference stay for {month_name[month]} prices</span>')
    else:
        budget_stat = f'<b>—</b><span>no saved hotel prices for {month_name[month]}</span>'
        stay_stat = '<b>—</b><span>no reference stay saved</span>'
    st.markdown(f"""<div class="ss-stats">
<div class="ss-stat"><b>{len(attractions)}</b><span>attractions mapped</span></div>
<div class="ss-stat"><b>{len(hotels)}</b><span>hotels mapped</span></div>
<div class="ss-stat">{budget_stat}</div>
<div class="ss-stat">{stay_stat}</div>
</div>""", unsafe_allow_html=True)
    if not priced.any():
        st.info(f"There are no saved hotel prices for {month_name[month]} yet, so hotel prices are left out of this "
                "ranking. Xotelo only has prices for stays up to about 11 months ahead. Ask the trip desk about a "
                f"stay in {month_name[month]} to fetch them.")

    deck = pdk.Deck(layers=map_layers(attractions, hotels), map_style=None,
                    initial_view_state=pdk.ViewState(latitude=47.618, longitude=-122.335, zoom=11.2),
                    tooltip={"html": "<b>{title}</b><br/>{subtitle}<br/>{detail}",
                             "style": {"backgroundColor": "#1C1D3D", "color": "#FFFFFF", "fontSize": "12px"}})
    st.pydeck_chart(deck)
    st.markdown('<div class="ss-legend"><span><i class="ss-dot" style="background:#756AE0"></i>Attractions</span>'
                '<span><i class="ss-dot" style="background:#0FB7C2"></i>Hotels</span>'
                '<span>Hover a dot for details · © OpenStreetMap contributors</span></div>', unsafe_allow_html=True)

    osm_time = top_attractions.attrs["osm"]["retrieved_at"]
    price_source = hotel_source(hotels, meta)
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown(f'<div class="ss-section">Top attractions in {month_name[month]}</div>', unsafe_allow_html=True)
        attraction_list(top_attractions)
    with right:
        st.markdown(f'<div class="ss-section">Top neighbourhoods to stay in</div>', unsafe_allow_html=True)
        neighbourhood_list(top_neighbourhoods)
    st.caption(f"{OSM_SOURCE}, retrieved {osm_time}. {INCIDENT_SOURCE}.")
    st.caption(price_source)

    with st.expander("Full ranking tables"):
        st.dataframe(top_attractions[list(ATTRACTION_COLUMNS)].rename(columns=ATTRACTION_COLUMNS), hide_index=True)
        st.dataframe(top_neighbourhoods[list(NEIGHBOURHOOD_COLUMNS)].rename(columns=NEIGHBOURHOOD_COLUMNS),
                     hide_index=True)
    hotel_rates_table(hotels, price_source)


def sidebar():
    with st.sidebar:
        st.markdown('<div class="ss-brand">SafeStay</div><div class="ss-brand-sub">Seattle trip desk</div>',
                    unsafe_allow_html=True)
        page = st.radio("Page", ("Trip desk", "City map"), label_visibility="collapsed")
        st.markdown('<div class="ss-side-label">Hotel prices</div>', unsafe_allow_html=True)
        modes = list(HOTEL_SEARCH_LABELS)
        selected = st.session_state.get("hotel_search_mode", CACHE_PREFERRED)
        if selected not in modes:
            selected = CACHE_PREFERRED
        mode = st.selectbox("Hotel search mode", modes, index=modes.index(selected),
                            format_func=HOTEL_SEARCH_LABELS.__getitem__, key="_hotel_search_mode",
                            label_visibility="collapsed")
        st.session_state["hotel_search_mode"] = mode
        st.markdown(f'<div class="ss-side-note">{HOTEL_SEARCH_NOTES[mode]}</div>'
                    '<div class="ss-side-foot">Reported incidents: Seattle Police Department, 2022–2024.<br>'
                    'Hotel prices: Xotelo, with retrieval times on every answer.<br>'
                    'Places: © OpenStreetMap contributors.<br>'
                    'Reported incidents are not the same as risk to a visitor.</div>', unsafe_allow_html=True)
    return page, mode


@profile_request("streamlit.render")
def main():
    st.set_page_config(page_title="SafeStay Seattle", page_icon=":material/explore:", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)
    page, mode = sidebar()
    if page == "Trip desk":
        chat_page(mode)
    else:
        map_page()


if __name__ == "__main__":
    main()