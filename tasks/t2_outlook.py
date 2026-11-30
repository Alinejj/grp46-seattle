
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs" / "neighbourhood_month.parquet"


def outlook(month):
    month = int(month)

    if month < 1 or month > 12:
        raise ValueError("Month must be between 1 and 12.")

    df = pd.read_parquet(DATA)

    neighbourhoods = sorted(df["neighbourhood"].unique())

    index = pd.MultiIndex.from_product(
        [neighbourhoods, [2022, 2023, 2024], range(1, 13)],
        names=["neighbourhood", "year", "month"]
    )

    monthly = df.set_index(
        ["neighbourhood", "year", "month"]
    )[["total", "persons", "property", "other"]]

    monthly = monthly.reindex(index, fill_value=0).reset_index()

    baseline = monthly.groupby("neighbourhood")["total"].mean()

    selected = monthly[monthly["month"] == month]

    averages = selected.groupby("neighbourhood")[
        ["total", "persons", "property"]
    ].mean()

    city_average = averages["total"].sum()

    averages["seasonal_ratio"] = (
        averages["total"] / baseline
    )

    averages["share_pct"] = (
        averages["total"] / city_average * 100
    )

    most = averages.sort_values(
        ["total", "seasonal_ratio"],
        ascending=[False, False]
    ).head(5)

    largest_rise = averages.sort_values(
        ["seasonal_ratio", "total"],
        ascending=[False, False]
    ).head(5)

    fewest = averages.sort_values(
        ["total", "seasonal_ratio"],
        ascending=[True, True]
    ).head(5)

    rows = []

    for list_name, group in [
        ("most", most),
        ("largest_rise", largest_rise),
        ("fewest", fewest)
    ]:
        for neighbourhood, row in group.iterrows():
            rows.append({
                "list": list_name,
                "neighbourhood": neighbourhood,
                "avg_incidents": round(row["total"], 2),
                "share_pct": round(row["share_pct"], 2),
                "seasonal_ratio": round(row["seasonal_ratio"], 2),
                "persons": round(row["persons"], 2),
                "property": round(row["property"], 2)
            })

    return pd.DataFrame(rows)


def save_outlook(month, filename):
    from common.llm import chat
    from common.numcheck import check

    df = outlook(month)

    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)

    csv_path = output / f"t2_outlook_{filename}.csv"
    md_path = output / f"t2_summary_{filename}.md"

    df.to_csv(csv_path, index=False)

    system = (
        "You are writing a factual Seattle neighbourhood incident "
        "outlook for travellers. Use only the supplied table. "
        "Say 'reported incidents'. Never describe an area as safe, "
        "risky, low-risk or dangerous, and never tell travellers "
        "to avoid or watch out for any area. "
        "Do not invent numbers or make unsupported safety claims. "
        "Keep the summary concise. Use the same neighbourhood names "
        "as the table. Copy every number exactly as shown, "
        "including decimal places. Never round numbers."
    )

    user = (
        f"Write a short reported-incident outlook for month {month}. "
        "Explain the neighbourhoods with the most reported incidents, "
        "the largest seasonal increases, and the fewest reported incidents. "
        "Use only these CSV results:\n\n"
        + df.to_csv(index=False)
    )

    summary = chat(system, user)

    passed, invalid_numbers = check(
        summary, df, extra_allowed=[month, 5, 15]
    )

    if not passed:
        print("LLM summary rejected:", invalid_numbers)
        summary = (
            "AI-written summary omitted because numerical "
            "verification did not pass."
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Seattle Incident Outlook - {filename.title()}\n\n")
        f.write(summary)
        f.write("\n\n## Neighbourhood Rankings\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")

    print("Created:", csv_path)
    print("Created:", md_path)
    print("Numerical verification:", passed)


if __name__ == "__main__":
    save_outlook(7, "july")
    save_outlook(12, "december")
