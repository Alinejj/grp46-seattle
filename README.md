# SafeStay: an LLM-assisted trip planner for Seattle

CS4371 Group Project 2 · Group 46 · Seattle

SafeStay helps a traveller plan a stay in Seattle. It answers plain-English questions about reported
incidents by neighbourhood, hotel prices and nearby alternatives, the best month to visit, and places
to see. The answers come from Seattle Police Department incident data (2022–2024, processed with
Spark), Xotelo hotel prices, the Homework 2/4 temperature data and OpenStreetMap. An LLM reads each
request and writes each answer, and every number in an answer is checked against our data before it
is shown.

| Member | Built |
|---|---|
| Raisa Reza | Task 1 (incident ingestion and Spark pipeline), Task 2 (monthly outlook) |
| Laasya | shared cache and geo code, Task 4 (hotels), Task 6 (best month) |
| Aline | LLM client and number check, Task 3 (LLM vs data), Task 5 assistant, Task 7 (evaluation) |
| Orvin | Task 8 (places), Streamlit web app, search modes and timing |

## Setup

Python 3.11 or newer. From the repo root (keep the repo outside OneDrive):

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell says scripts are disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**macOS / Linux / WSL**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Only Task 1 uses Spark (see the Task 1 notes below). Every other task, the assistant and the web app
run without Spark.

### API keys

Copy `.env.example` to `.env` and fill in your keys. Keys are only ever read from the environment.
They are never in the code, never shown in the app, and `.env` is gitignored. All of these services
are free and need no card.

| Variable | Used for | Required? | Get it from |
|---|---|---|---|
| `GROQ_API_KEY` | main LLM (`openai/gpt-oss-120b`): reading requests, writing answers | yes | console.groq.com |
| `GEMINI_API_KEY` | second model for Task 3 (`gemini-3.5-flash`) | only to rerun Task 3 | aistudio.google.com (personal Google account) |
| `OPENROUTER_API_KEY` | backup LLM if Groq fails | optional | openrouter.ai |
| `SOCRATA_APP_TOKEN` | incident download without throttling | optional | data.seattle.gov |
| `SERPAPI_KEY` | backup hotel prices if Xotelo is down | optional | serpapi.com |

With the submitted cache, the app and the assistant answer the requests we ran without any API calls.

## Running the web app

```bash
streamlit run app.py
```

It opens at http://localhost:8501 and has two pages, picked in the sidebar.

- **Chat:** ask a question in plain English, for example *"Cheapest hotel for 3 nights from
  December 27, 2 adults, under $150"* or *"What are the best places to visit in July?"*. The
  assistant asks follow-up questions when a detail is missing, declines other cities and topics, and
  lists its sources under every answer. **New conversation** starts again.
- **Map:** pick a month and a nightly budget to see Task 4 hotels and Task 8 attractions on the map,
  with the top 10 places and the top 5 neighbourhoods as tables below it.

The sidebar's **Hotel search mode** controls how hotel prices are found:

| Mode | What it does |
|---|---|
| Cache preferred (default) | uses cached prices and fills a limited number of gaps |
| Cache only | answers entirely offline, from the cache |
| Live refresh | fetches fresh prices for a limited set of hotels |
| Search full catalogue | checks every hotel for the exact stay; can take several minutes for new dates |

To chat in the terminal instead: `python -m tasks.t5_assistant` (type `new` to start over, `quit` to exit).

## Running each task

Run every command from the repo root.

| Task | Command | Writes |
|---|---|---|
| 1. Incident data | `python -m tasks.t1_ingest` then `python -m tasks.t1_spark` | `outputs/neighbourhood_month.parquet`, `outputs/t1_summary.txt` |
| 2. Monthly outlook | `python -m tasks.t2_outlook` | `outputs/t2_outlook_<month>.csv`, `outputs/t2_summary_<month>.md` (July, December) |
| 3. LLM vs data | `python -m tasks.t3_llm_vs_data` then `python -m tasks.t3_llm_vs_data compare` | `outputs/t3_llm_answers.json`, `outputs/t3_comparison.csv`, `outputs/t3_metrics.txt` |
| 4. Hotels | `python -m tasks.t4_hotels` | `outputs/t4_hotels.csv`, `outputs/t4_nearby.csv` |
| 5. Assistant | `streamlit run app.py` | `outputs/t5_transcripts.md` |
| 6. Best month | `python -m tasks.t6_best_months` | `outputs/t6_best_months.csv` |
| 7. Evaluation | `python -m tests.t7_evaluate` (add `--fresh` to force new LLM calls) | `outputs/t7_evaluation.csv` |
| 8. Places | `python -m tasks.t8_places` (options: `--month 7 --month 12 --budget 200`) | `outputs/t8_attractions_<month>.csv`, `outputs/t8_neighbourhoods_<month>.csv`, `outputs/t8_summary_<month>.md` |

Automated tests for the cache, geo code, hotel search, search modes and Task 8:
```bash
python -m pytest tests
```

### Task 1 notes (Spark)

`tasks/t1_ingest.py` downloads every SPD incident with an `offense_date` in 2022–2024 from
`data.seattle.gov/resource/tazs-3rd5.json`, in pages of 5,000, and saves them as Parquet files in
`data/raw/` (253,651 records, 51 files). `tasks/t1_spark.py` cleans them and aggregates by
neighbourhood, year and month:

| Cleaning step | Rows left | Removed |
|---|---:|---:|
| Original records | 253,651 | – |
| Remove duplicates (`offense_id`) | 253,651 | 0 |
| Remove missing dates | 253,651 | 0 |
| Remove invalid neighbourhoods (`-`, `UNKNOWN`, `OOJ`, ...) | 251,310 | 2,341 |
| Remove missing or invalid coordinates | 216,974 | 34,336 |
| Remove points outside every Seattle neighbourhood | 216,743 | 231 |
| Exclude `NOT_A_CRIME` | 201,572 | 15,171 |

Category mapping from `nibrs_crime_against_category`: `PERSON` → persons, `PROPERTY` → property,
everything else (`SOCIETY`, `ANY`, `-`) → other, and `NOT_A_CRIME` is excluded. The result has 2,079
rows for 58 neighbourhoods with the columns
`neighbourhood, year, month, total, persons, property, other, top3_offences`.

Spark needs Java (Spark 3.5 supports Java 8, 11 and 17). On Windows, Spark also needs Hadoop's
`winutils.exe`. If that's missing, run Task 1 in Docker from the repo root instead:
```powershell
docker run --rm -v "${PWD}:/app" -w /app --entrypoint python <spark-image> -m tasks.t1_spark
```
Any image with Python, Java and `pyspark==3.5.3` works. We used a local image from Group Project 1.

You don't need to rerun Task 1: `outputs/neighbourhood_month.parquet` is included, and every other
task reads it with pandas.

## How the code fits together

```
common/
  cache.py        cached GET for every data API: throttle, retry, stale fallback, retrieval time
  geo.py          ray-casting point-in-polygon and haversine distance
  llm.py          LLM client: Groq / Gemini / OpenRouter, temperature 0, every reply cached
  numcheck.py     checks every number in an LLM answer appears in the data it was given
  search_mode.py  hotel search modes used by the app
  perf.py         request timing (printed as [perf] lines)
tasks/
  t1_ingest.py, t1_spark.py     Task 1
  t2_outlook.py                 Task 2
  t3_llm_vs_data.py             Task 3
  t4_hotels.py                  Task 4
  t5_assistant.py               Task 5 assistant (the app calls respond())
  t6_best_months.py             Task 6
  t8_places.py                  Task 8
  stubs.py                      labelled placeholder data, used only if real data fails to load
tests/          Task 7 evaluation (t7_*) and automated tests (test_*)
scripts/        compare_names.py: checks incident and boundary neighbourhood names match
app.py          Streamlit web app
data/           city_temperature.csv, geo/mcpp.geojson
outputs/        every output file named in Tasks 1–8
cache/          every API response with its retrieval time
```

The assistant calls each task through one function:

| Task | Function | Returns |
|---|---|---|
| 2 | `t2_outlook.outlook(month)` | 15 rows: top 5 by incidents, top 5 by seasonal rise, bottom 5 |
| 4 | `t4_hotels.search(check_in, nights, guests, max_price, live=...)` | (hotels table, meta with source, retrieval time, age and any service warning) |
| 4 | `t4_hotels.nearby_by_name(hotel_name, check_in, nights, guests, km=2)` | (hotels within 2 km, meta) |
| 6 | `t6_best_months.best_months()` | 12 months, ranked |
| 8 | `t8_places.places(month, budget)` | (top 10 attractions, top 5 neighbourhoods) |

Each answer goes through the same steps. The LLM reads the request as JSON, code validates every
field, and the assistant asks a follow-up, declines or runs the matching function. The LLM then writes
the answer from the results only, and the number check either accepts it, retries once, or falls back
to showing the table. A service warning always appears above the answer and the sources below it.
If a task ever falls back to `stubs.py`, its answer says **STUB DATA**. That only happens if a real
data file fails to load, usually because `pyarrow` is missing.

## The cache

Every API response is saved under `cache/` with the time it was retrieved, so a request is never
sent twice and the system can still answer when a service is down.

| Folder | Holds |
|---|---|
| `cache/llm/` | every Groq, Gemini and OpenRouter reply |
| `cache/xotelo/` | the hotel list and nightly rates per stay |
| `cache/serpapi/` | the backup hotel prices |
| `cache/overpass/` | OpenStreetMap attractions |
| `cache/socrata/` | small incident queries |

The raw incident pages (about 198 MB, all 253,651 records) are **not included in the submission**,
as the spec requires. `outputs/neighbourhood_month.parquet` already holds the processed table that
every other task reads. To rebuild it, run `python -m tasks.t1_ingest` (it downloads the pages again),
then `python -m tasks.t1_spark`.

## Seattle data notes

- Incidents: dataset `tazs-3rd5`. The date field is `offense_date`, the neighbourhood field is
  `neighborhood`, and `nibrs_crime_against_category` gives the category.
- 2022–2024 has 58 real neighbourhoods. All 58 match the SPD boundary file's names exactly, so no
  mapping is needed (`outputs/name_comparison.txt`).
- Nine neighbourhood-months have no incidents, so they have no row in the table. Averages over months
  treat them as zero and divide by all 36 months.
- `city_temperature.csv`: Seattle has 1,827 daily readings for 2020–2024, with no -99 placeholders.

## Results at a glance

**Task 3: can an LLM alone be trusted?** (`outputs/t3_metrics.txt`)

| Mode | Model | Rank correlation | Real top 5 found | Median % error |
|---|---|---|---|---|
| no data | Groq gpt-oss-120b | 0.387 | 2/5 | 83.3% |
| no data | Gemini 3.5 Flash | 0.808 | 3/5 | 107.3% |
| with data | Groq gpt-oss-120b | 0.939 | 5/5 | 0.6% |
| with data | Gemini 3.5 Flash | 0.979 | 5/5 | 0.4% |

From memory, the models get the rough order of busy areas partly right, but not the numbers, which
is why every answer is written from our data.

**Task 7: evaluation** (`outputs/t7_evaluation.csv`): 25 requests (10 from Appendix B, 12 of our own,
3 held out). All fields were extracted correctly, every follow-up, decline and answer was right, and
13/13 answers passed the number check on the first try.

## How long things take

| What | Time |
|---|---|
| An answer that only needs cached data | under a second |
| An answer that needs a new LLM call | 2–3 seconds |
| A hotel search for dates nobody has searched yet | several minutes (each hotel's price is fetched separately, one call per second) |
| Task 7 evaluation from cache | under a minute |

During a long hotel fetch, the terminal may print nothing for a while. That's normal. If Ctrl+C
doesn't stop a run in VS Code, use the trash icon on the terminal panel. Before a demo, run the
hotel searches you plan to show once, so they answer from the cache.

## Rules the system follows

- Every number shown to a user comes from our data or an API response. Hotel prices show when they
  were retrieved and whether they are live or cached.
- Answers talk about "reported incidents", never about safety or danger. Reported incidents measure
  what was reported to the police, not the risk to a visitor. No demographic fields are used anywhere.
- The system finds and compares prices only. It makes no reservations and takes no payment details.
- No LLM agent frameworks (LangChain, LlamaIndex and similar) are used. Every LLM call is a plain
  HTTPS request.

## Data sources

- Seattle Police Department crime data via Seattle Open Data (`data.seattle.gov`, dataset `tazs-3rd5`)
- SPD Micro Community Policing Plan neighbourhood boundaries (`data/geo/mcpp.geojson`)
- Hotel prices from Xotelo, with SerpApi Google Hotels as a backup
- Attractions © OpenStreetMap contributors (ODbL), via the Overpass API
- `data/city_temperature.csv`, from Homework 2 and 4