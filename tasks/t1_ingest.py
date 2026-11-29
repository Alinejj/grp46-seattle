
import argparse
import os
from pathlib import Path

import pandas as pd

from common.cache import get_json

URL = "https://data.seattle.gov/resource/tazs-3rd5.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw")
    parser.add_argument("--page-size", type=int, default=5000)
    parser.add_argument("--max-pages", type=int, default=0)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    headers = {}
    token = os.environ.get("SOCRATA_APP_TOKEN")

    if token:
        headers["X-App-Token"] = token

    offset = 0
    page = 0
    total = 0

    while True:
        params = {
            "$where": (
                "offense_date >= '2022-01-01T00:00:00' "
                "AND offense_date < '2025-01-01T00:00:00'"
            ),
            "$order": "offense_id ASC",
            "$limit": args.page_size,
            "$offset": offset,
        }

        result = get_json(
            "socrata",
            URL,
            params,
            headers=headers
        )

        records = result["items"]

        if not records:
            break

        df = pd.DataFrame(records)
        filename = output / f"incidents_{page:04d}.parquet"
        df.to_parquet(filename, index=False)

        total += len(records)
        page += 1

        print(f"Page {page}: {len(records)} records")
        print(f"Total downloaded: {total}")

        if len(records) < args.page_size:
            break

        if args.max_pages and page >= args.max_pages:
            break

        offset += args.page_size

    print(f"Finished. Downloaded {total} records.")


if __name__ == "__main__":
    main()
