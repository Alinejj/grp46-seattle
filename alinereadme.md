# SafeStay: Group 46 (Seattle), CS4371 Group Project 2

An LLM-assisted trip planner for Seattle. It combines SPD incident data (Spark), hotel prices (Xotelo),
temperatures (Homework 2/4), OpenStreetMap attractions, and an LLM that answers plain-English requests.
Due **December 5, 2026, 11:59 pm**.

## Setup

### 1. Clone and create a virtual environment

Run these from the repo root (the folder that contains `.git`). Keep the repo **outside OneDrive**.

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell says scripts are disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**WSL / Mac / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create and activate the venv in the same kind of terminal. A Windows venv won't work in WSL, and the reverse.
In VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → pick `.venv`.

If you add a package, run `pip freeze > requirements.txt` and commit it.

### 2. API keys

Copy `.env.example` to `.env` and fill in the keys you need. **Never commit `.env`, and never paste a key
into code, chat, or a screenshot.** A key found in the repo costs 10 marks.

| Variable | Who needs it | Where to get it (free, no card) |
|---|---|---|
| `GROQ_API_KEY` | Everyone running the assistant or LLM summaries | console.groq.com → API Keys |
| `GEMINI_API_KEY` | Member 3 (Task 3) | aistudio.google.com → Get API key (use a personal Gmail; UTD accounts are blocked) |
| `OPENROUTER_API_KEY` | Optional backup if Groq is down | openrouter.ai → Keys |
| `SOCRATA_APP_TOKEN` | Member 1 (incident download) | data.seattle.gov → sign up → Developer Settings |
| `SERPAPI_KEY` | Member 2 (hotel backup) | serpapi.com free account |

Check your keys load:
```bash
python -c "from dotenv import load_dotenv; import os; load_dotenv(); print('groq', bool(os.getenv('GROQ_API_KEY')))"
```

## Repo layout

```
common/
  llm.py          LLM client: Groq / Gemini / OpenRouter, temperature 0, every reply cached  (Member 3, done)
  numcheck.py     checks every number in an LLM answer appears in the data sent             (Member 3, done)
  cache.py        cached GET for every other API: throttle, retry, stale fallback            (Member 2, done)
  geo.py          ray-casting point-in-polygon + haversine                                  (Member 2, done)
tasks/
  t1_ingest.py, t1_spark.py     incident download + Spark cleaning and monthly aggregation  (Member 1, done)
  t2_outlook.py                 monthly neighbourhood outlook                               (Member 1, done)
  t3_llm_vs_data.py             LLM claims vs real data                                     (Member 3, done)
  t4_hotels.py                  hotel search, nearby, SerpApi fallback                      (Member 2, done)
  t5_assistant.py               the chat assistant's brain                                  (Member 3, done)
  t6_best_months.py             best month to visit                                         (Member 2, done)
  t8_places.py                  attractions + best neighbourhoods                           (Member 4, todo)
  stubs.py                      FAKE placeholder data, now only used for Task 8. Delete once t8_places.py is in
tests/
  t7_test_set.json, t7_evaluate.py   Task 7 evaluation                                      (Member 3, done)
  test_cache.py, test_geo.py, test_t4.py                                                    (Member 2)
scripts/compare_names.py        MCPP vs incident neighbourhood name check                   (Member 2)
app.py                          Streamlit web app                                           (Member 4, todo)
cache/     every API response with its retrieval time (goes in the final ZIP)
outputs/   every t*_ output file the spec names
data/      city_temperature.csv, geo/mcpp.geojson (data/raw/ is gitignored)
```

## Function contracts: please match these names exactly

The assistant (`tasks/t5_assistant.py`) imports these. Until a function exists, it falls back to
`tasks/stubs.py`, and its answers say **STUB DATA** in the sources. Column names inside the DataFrames
are up to you, because the LLM reads whatever comes back. Look at `tasks/stubs.py` for example shapes.

| Member | File | Function | Returns | Status |
|---|---|---|---|---|
| 1 | `tasks/t2_outlook.py` | `outlook(month)` | DataFrame: top 5 by incidents, top 5 by seasonal rise, bottom 5, with persons/property split | in, working |
| 2 | `tasks/t4_hotels.py` | `search(check_in, nights, guests, max_price, live=True)` | `(DataFrame, meta)`, where meta has `source` (live / cached / serpapi), `retrieved_at`, `age_hours`, and `warning` when Xotelo is down | in, working |
| 2 | `tasks/t4_hotels.py` | `nearby_by_name(hotel_name, check_in, nights, guests, km=2)` | `(DataFrame, meta)`: hotels within km, cheapest first. Finds the hotel by name, and raises `ValueError` with the closest names if it can't | in, working |
| 2 | `tasks/t6_best_months.py` | `best_months()` | DataFrame, 12 rows | in, working |
| 4 | `tasks/t8_places.py` | `places(month, budget)` | `(top10_attractions DataFrame, top5_neighbourhoods DataFrame)`; budget may be `None` | **still on stub** |

How the assistant uses what comes back:
- `meta["warning"]` is always shown to the user above the answer, so a Xotelo outage is never hidden.
- A `ValueError` message is shown to the user as is, so make it readable, e.g. "couldn't find a hotel called X. Closest: ...".
- An empty table gets a plain "no results" reply, with no LLM call.
- Set `df.attrs["..._from_stub"] = True` (or `meta["top5_from_stub"]`) if your function falls back to fake data, and the answer gets the STUB label.

Don't run heavy work (Spark, downloads) at import time. Put it under `if __name__ == "__main__":`
or inside functions, or the assistant will trigger it on every import.

Member 1's Task 1 output: `outputs/neighbourhood_month.parquet` with columns
`neighbourhood, year, month, total, persons, property, other, top3_offences`.
Tasks 3 and 6 read it, so please keep those names. Reading it needs `pip install pyarrow`.

## Using the shared LLM code

```python
from common.llm import chat, chat_json
from common.numcheck import check

text = chat(system_prompt, user_message)                                  # Groq gpt-oss-120b, cached
data = chat_json(system_prompt, user_message, required_keys=["summary"])  # parsed + validated JSON
passed, bad_numbers = check(text, rows_you_sent)                          # Task 2 / 8 number check
```
- Responses are cached in `cache/llm/`, so an identical request never calls the API twice.
- `check()` accepts a DataFrame or a list of dicts. Pass exactly the rows you put in the prompt.
  If the prompt itself mentions a number (like "top 5"), add it: `check(text, rows, extra_allowed=[5])`.
- Ask the LLM to write numbers as digits, never as words. Spelled-out numbers aren't checked.

## Seattle data notes

- Incidents: `data.seattle.gov/resource/tazs-3rd5.json`. The date field is `offense_date`, the neighbourhood
  field is `neighborhood`, and `nibrs_crime_against_category` gives PERSON / PROPERTY / SOCIETY directly.
- 2022–2024 has **58 real neighbourhoods** plus junk values to drop: `-`, `UNKNOWN`, `OOJ` (and `FK ERROR` in older years).
- All 58 incident neighbourhood names match the SPD MCPP GeoJSON names exactly, so no mapping is needed
  (checked by Member 2, see `outputs/name_comparison.txt`).
- `city_temperature.csv`: Seattle has 1,827 daily rows for 2020–2024, with no -99 placeholders.

## How to run what exists

```bash
python -m common.llm                              # smoke test: Groq, cache, Gemini, JSON
python -m common.numcheck                         # number-check self-test
python -m tasks.t3_llm_vs_data                    # Task 3 part A: ask both models without data
python -m tasks.t3_llm_vs_data compare            # Task 3 part B on the real Task 1 table (needs pyarrow)
python -m tasks.t5_assistant                      # chat with the assistant in the terminal
python -m tests.t7_evaluate                       # Task 7 evaluation (add --fresh to force new LLM calls)
```

## How long things take (measured Nov 29 on a laptop)

| What | Time | Why |
|---|---|---|
| A normal assistant answer (incidents, best month, decline) | a few seconds | one or two LLM calls, or none if cached |
| Hotel search for dates nobody has searched yet | **3–4 minutes** | fetches about 80 hotels from Xotelo, one per second |
| Hotel search for the same dates again | about 3 minutes if some hotels came back with no price, a few seconds if all were priced | hotels with no price are fetched again on every search |
| Task 3 `compare` (with-data run) | 30–60 seconds | two LLM calls with all 58 neighbourhoods |
| Task 7 evaluation, first run on new hotel dates | about 30 minutes | five hotel cases, each fetching new dates |
| Task 7 evaluation, rerun from cache | under a minute | everything comes from cache |

Tips:
- During a long hotel fetch the terminal prints nothing. That's normal. Lines like `[t4] no rates for ...` mean Xotelo is failing for those hotels.
- If Ctrl+C doesn't stop it, use the trash icon on the VS Code terminal panel.
- **For the demo,** run every hotel search you plan to show beforehand, so the answers come from cache.

## Member 3 results (real data, Nov 29)

**Task 3** (`outputs/t3_metrics.txt`):

| Mode | Model | Rank correlation (rating) | Real top 5 found | Median % error |
|---|---|---|---|---|
| no data | Groq gpt-oss-120b | 0.387 | 2/5 | 83.3% |
| no data | Gemini 3.5 Flash | 0.808 | 3/5 | 107.3% |
| with data | Groq gpt-oss-120b | 0.939 | 5/5 | 0.6% |
| with data | Gemini 3.5 Flash | 0.979 | 5/5 | 0.4% |

From memory, the LLMs get the rough order of busy areas partly right, but not the numbers. With the data
in the prompt, both are almost exact. That's why the assistant always answers from our data.

**Task 7** (`outputs/t7_evaluation.csv`, 25 requests: 10 from Appendix B, 12 of our own, 3 held out):
100% of fields correct, every follow-up, decline and answer right, and 13/13 answers passed the number
check on the first try. The first run (`outputs/t7_evaluation_run1.csv`) had one failure, fixed since.

## Team rules (from the spec)

- Every API call goes through a cache, saved with its retrieval time. Wait at least 1 s between calls to the same service.
- No LangChain, LlamaIndex, CrewAI, AutoGen or similar. No paid services or sign-ups that ask for a card.
- Say "reported incidents", never "dangerous" or "safe". Never use demographic fields.
- Every number shown to a user comes from our data or an API. Prices show when they were retrieved.

## Member 1 — Tasks 1 and 2: Seattle Incident Analysis

### Task 1A — Incident Data Ingestion

**Implementation:** `tasks/t1_ingest.py`

**Data source:** Seattle Police Department incident records from the Seattle Open Data Socrata API.

API endpoint:
https://data.seattle.gov/resource/tazs-3rd5.json

**Date range:** January 1, 2022 through December 31, 2024.

The ingestion script:
1. Requests incident records using the Socrata API.
2. Filters records using `offense_date` to include only 2022–2024.
3. Retrieves records in pages of up to 5,000 using `$limit` and `$offset`.
4. Uses `common.cache.get_json()` to cache API responses and avoid unnecessary repeated downloads.
5. Saves the downloaded records as Parquet files under `data/raw/`.

**Actual ingestion results:**
- Records downloaded: 253,651
- Parquet files created: 51
- Batch size: 5,000 records
- Files: `data/raw/incidents_0000.parquet` through `data/raw/incidents_0050.parquet`

**Run from the repository root:**

```powershell
py -3.11 -m tasks.t1_ingest
```

The raw Parquet files are excluded from GitHub. The cached API responses are stored in `cache/socrata/`.

### Task 1B — Spark Cleaning and Monthly Aggregation

**Implementation:** `tasks/t1_spark.py`

The script reads the downloaded incident records and applies these cleaning stages:

1. Remove duplicate incident records.
2. Remove records with missing incident dates.
3. Remove records with invalid neighbourhood names.
4. Remove records with missing, zero, or invalid latitude/longitude.
5. Exclude coordinates outside the mapped Seattle neighbourhood boundaries using `common.geo`.
6. Exclude `NOT_A_CRIME` records.
7. Categorize valid incidents and aggregate by neighbourhood, year, and month.

**Incident-category mapping:**
- `PERSON` → `persons`
- `PROPERTY` → `property`
- `SOCIETY`, `ANY`, `-`, and other remaining categories → `other`
- `NOT_A_CRIME` → excluded

**Actual cleaning results:**

| Cleaning stage | Records remaining | Removed at this stage |
|---|---:|---:|
| Original records | 253,651 | — |
| Remove duplicates | 253,651 | 0 |
| Remove missing dates | 253,651 | 0 |
| Remove invalid neighbourhoods | 251,310 | 2,341 |
| Remove invalid coordinates | 216,974 | 34,336 |
| Remove locations outside mapped Seattle | 216,743 | 231 |
| Exclude `NOT_A_CRIME` | 201,572 | 15,171 |

**Final dataset:**
- 201,572 cleaned incident records
- 58 neighbourhoods
- 2,079 neighbourhood-month rows
- Years covered: 2022, 2023, 2024

**Output:** `outputs/neighbourhood_month.parquet`

**Output columns:**
- `neighbourhood`
- `year`
- `month`
- `total`
- `persons`
- `property`
- `other`
- `top3_offences`

The output includes monthly incident totals, category counts, and the top three offences for each neighbourhood-month combination.

**Cleaning summary:** `outputs/t1_summary.txt`

#### Running Task 1 with Docker

Task 1 was successfully executed using the existing `groupproj1-spark-ready` Docker image because the Windows Spark environment encountered a missing Hadoop `winutils.exe` dependency.

Start Docker Desktop and run the following command from the repository root in PowerShell:

```powershell
docker run --rm -v "${PWD}:/app" -w /app --entrypoint python groupproj1-spark-ready -m tasks.t1_spark
```

This command assumes:
- Docker Desktop is running in Linux container mode.
- The `groupproj1-spark-ready` image is already available locally.
- The downloaded Parquet files exist in `data/raw/`.

The Docker image was used for local development and is not included in this repository.

#### Verify the final Task 1 dataset

```powershell
py -3.11 -c "import pandas as pd; df=pd.read_parquet('outputs/neighbourhood_month.parquet'); print('Rows:',len(df)); print('Neighbourhoods:',df['neighbourhood'].nunique()); print('Total incidents:',df['total'].sum()); print('Category total:',df[['persons','property','other']].sum().sum())"
```

**Verified results:**

```text
Rows: 2079
Neighbourhoods: 58
Total incidents: 201572
Category total: 201572
```

The total incident count matches the combined category counts.

### Task 2 — Monthly Neighbourhood Outlook

**Implementation:** `tasks/t2_outlook.py`

**Function:** `outlook(month)`

The function accepts an integer month from 1 through 12 and returns a pandas DataFrame containing exactly 15 rows.

It uses the completed Task 1 Parquet dataset to create three lists:

1. **`most`** — five neighbourhoods with the highest average reported incidents for the selected month.
2. **`largest_rise`** — five neighbourhoods with the highest seasonal incident ratios for the selected month.
3. **`fewest`** — five neighbourhoods with the lowest average reported incidents for the selected month.

The lists are calculated using the 2022–2024 data.

**Calculation methods:**

- `avg_incidents`: Mean monthly incident count for the selected calendar month across 2022, 2023, and 2024.
- `share_pct`: Neighbourhood's selected-month average divided by the sum of all neighbourhood selected-month averages, multiplied by 100.
- `seasonal_ratio`: Neighbourhood's selected-month average divided by its average across all months and years.
- `persons`: Average number of person-category incidents for the selected month across the three years.
- `property`: Average number of property-category incidents for the selected month across the three years.

Missing neighbourhood-month combinations are treated as zero incidents when calculating the averages.

**Output columns:**

```text
list, neighbourhood, avg_incidents, share_pct,
seasonal_ratio, persons, property
```

A neighbourhood may appear in multiple lists because each list measures a different characteristic.

#### Run the outlook function for any month

Run from the repository root:

```powershell
py -3.11 -c "from tasks.t2_outlook import outlook; print(outlook(4).to_string(index=False))"
```

Replace `4` with any integer from `1` to `12`.

The function raises a `ValueError` for months outside this range.

#### LLM-generated summaries and numerical verification

Task 2 uses the existing shared modules:

- `common.llm.chat()` for AI-written incident outlook summaries.
- `common.numcheck.check()` to reject summaries containing unsupported numerical values.

The LLM receives the calculated 15-row outlook table and instructions to use only the supplied data. Numerical values must be copied without rounding.

If numerical verification fails, the unsupported summary is omitted rather than published.

All LLM API responses are cached under `cache/llm/`.

The Groq API key is loaded using `GROQ_API_KEY` from the local `.env` file. The `.env` file must not be committed to GitHub.

#### Generate the required July and December outputs

Run from the repository root:

```powershell
py -3.11 -m tasks.t2_outlook
```

This executes:

```python
save_outlook(7, "july")
save_outlook(12, "december")
```

**Generated files:**

| File | Contents |
|---|---|
| `outputs/t2_outlook_july.csv` | July neighbourhood rankings and statistics |
| `outputs/t2_summary_july.md` | July AI-written summary and rankings table |
| `outputs/t2_outlook_december.csv` | December neighbourhood rankings and statistics |
| `outputs/t2_summary_december.md` | December AI-written summary and rankings table |

Both months were successfully generated with:

```text
Numerical verification: True
```

#### Task 2 testing

The function was tested for July, December, and April.

Each test returned:
- Exactly 15 rows
- Five `most` neighbourhoods
- Five `largest_rise` neighbourhoods
- Five `fewest` neighbourhoods

**Test any month using:**

```powershell
py -3.11 -c "from tasks.t2_outlook import outlook; df=outlook(4); print('Rows:',len(df)); print('Lists:',df['list'].value_counts().to_dict()); print('Month test: PASSED' if len(df)==15 and df['list'].value_counts().eq(5).all() else 'Month test: FAILED')"
```

**Verified April test:**

```text
Rows: 15
Lists: {'most': 5, 'largest_rise': 5, 'fewest': 5}
Month test: PASSED
```

#### Integration with Task 5 assistant

The team's `tasks/t5_assistant.py` imports `outlook()` from `tasks/t2_outlook.py`.

The assistant falls back to `tasks/stubs.py` only if the real function is unavailable.

**Integration test:**

```powershell
py -3.11 -c "from tasks.t5_assistant import _task; fn, stub = _task('t2_outlook', 'outlook'); print('Using stub:', stub); print('Rows:', len(fn(4)))"
```

**Verified output:**

```text
Using stub: False
Rows: 15
```

This confirms that the assistant loads the real Task 2 implementation instead of the placeholder.

### Member 1 — Files and Dependencies

**Python implementations:**
- `tasks/t1_ingest.py`
- `tasks/t1_spark.py`
- `tasks/t2_outlook.py`

**Final outputs:**
- `outputs/neighbourhood_month.parquet/`
- `outputs/t1_summary.txt`
- `outputs/t2_outlook_july.csv`
- `outputs/t2_summary_july.md`
- `outputs/t2_outlook_december.csv`
- `outputs/t2_summary_december.md`

**API caches:**
- `cache/socrata/`
- `cache/llm/`

**Required Python packages include:**
- `pandas`
- `pyarrow`
- `pyspark==3.5.3`
- `python-dotenv`
- `requests`
- `tabulate`

Install project dependencies from the repository root:

```powershell
py -3.11 -m pip install -r requirements.txt
```

The completed Task 1 and Task 2 implementations and outputs were committed and pushed to the team GitHub repository.

**Note:** All incident counts refer to reported incidents in the SPD dataset. These figures should not be interpreted as definitive measures of neighbourhood safety.

---

---

## How Teammates Can Use Member 1's Tasks 1 and 2

Member 1 has completed the Seattle incident data ingestion, Spark processing, and monthly neighbourhood outlook functions.

The processed data and scripts are already available in the team's GitHub repository. Teammates do not need to download the original 253,651 incident records or rerun Spark to use Task 2.

### Step 1 — Get the latest project files

Open PowerShell in your existing `grp46-seattle` repository and run:

```powershell
git pull origin main
```

If you have not cloned the repository yet:

```powershell
git clone https://github.com/Alinejj/grp46-seattle.git
cd grp46-seattle
```

If Git reports conflicting local changes, resolve those before pulling. Do not discard teammates' work.

### Step 2 — Install the dependencies

From the repository root, use Python 3.11:

```powershell
py -3.11 -m pip install -r requirements.txt
```

The important packages for Member 1's functions are pandas, pyarrow, python-dotenv, requests, tabulate, and PySpark.

### Step 3 — Verify the processed incident dataset

The processed data is already committed at:

`outputs/neighbourhood_month.parquet/`

You can read it with pandas:

```powershell
py -3.11 -c "import pandas as pd; df=pd.read_parquet('outputs/neighbourhood_month.parquet'); print(df.head().to_string(index=False)); print('Total incidents:', df['total'].sum())"
```

Expected total:

```text
Total incidents: 201572
```

This dataset covers 58 Seattle neighbourhoods from 2022 through 2024.

### Step 4 — Use the Task 2 outlook function

Import `outlook` from `tasks.t2_outlook`.

For example, to see July:

```powershell
py -3.11 -c "from tasks.t2_outlook import outlook; print(outlook(7).to_string(index=False))"
```

For December:

```powershell
py -3.11 -c "from tasks.t2_outlook import outlook; print(outlook(12).to_string(index=False))"
```

For September:

```powershell
py -3.11 -c "from tasks.t2_outlook import outlook; print(outlook(9).to_string(index=False))"
```

The month argument accepts any integer from 1 to 12.

Each call returns a pandas DataFrame with exactly 15 rows:
- 5 neighbourhoods with the most reported incidents
- 5 neighbourhoods with the largest seasonal ratios
- 5 neighbourhoods with the fewest reported incidents

The returned DataFrame contains:
`list`, `neighbourhood`, `avg_incidents`, `share_pct`, `seasonal_ratio`, `persons`, and `property`.

### Step 5 — Call Task 2 from another Python file

Other teammates can use the function directly:

```python
from tasks.t2_outlook import outlook

month = 7
incidents = outlook(month)

print(incidents)
```

The function returns real incident statistics and does not make an LLM API call.

### Step 6 — Use Task 2 with the team's assistant

`tasks/t5_assistant.py` already imports the real Task 2 function.

The relevant integration is:

```python
fn, used_stub = _task("t2_outlook", "outlook")
tables = {"neighbourhood_outlook": fn(req["month"])}
```

To confirm that the real implementation is being used:

```powershell
py -3.11 -c "from tasks.t5_assistant import _task; fn, stub = _task('t2_outlook', 'outlook'); print('Using stub:', stub); print('Rows:', len(fn(4)))"
```

Expected output:

```text
Using stub: False
Rows: 15
```

`Using stub: False` confirms the assistant is loading Member 1's implementation rather than the placeholder data.

### Step 7 — View the pre-generated July and December results

These four files are already in the repository:

- `outputs/t2_outlook_july.csv`
- `outputs/t2_summary_july.md`
- `outputs/t2_outlook_december.csv`
- `outputs/t2_summary_december.md`

The CSV files contain the calculated rankings and statistics.

The Markdown files contain the LLM-generated summaries and neighbourhood ranking tables.

Teammates can read these files without configuring an API key.

### Step 8 — Regenerate the LLM summaries (only if needed)

To generate new July and December summaries, configure a Groq API key in a local `.env` file:

```text
GROQ_API_KEY=your_personal_key_here
```

Do not commit `.env` or share API keys.

Then run:

```powershell
py -3.11 -m tasks.t2_outlook
```

This regenerates the July and December CSV and Markdown files.

The script checks the LLM summaries against the calculated data using `common.numcheck.check()`.

A successful run prints:

```text
Numerical verification: True
```

for both months.

If verification fails, the unsupported AI-written summary is omitted. The underlying CSV calculations remain available.

### Important Notes for Teammates

- Use `outlook(month)` when you need incident rankings for any calendar month.
- Use `outputs/neighbourhood_month.parquet/` when you need the complete processed incident statistics.
- Do not use `tasks/stubs.py` for real Task 2 results.
- Do not rerun the full Task 1 ingestion unless you specifically need to regenerate the source dataset.
- Task 1 regeneration requires the raw Parquet files, which are not included in GitHub.
- The existing Docker image `groupproj1-spark-ready` was used in Member 1's local development environment and may not be available on other machines.
- All statistics describe reported incidents, not definitive neighbourhood safety.

