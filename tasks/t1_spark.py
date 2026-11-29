
import argparse
import json
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import BooleanType
from pyspark.sql.window import Window

from common.geo import find_neighbourhood

os.environ["PYSPARK_PYTHON"] = sys.executable

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/incidents_*.parquet")
    parser.add_argument("--output", default="outputs/neighbourhood_month.parquet")
    parser.add_argument("--summary", default="outputs/t1_summary.txt")
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("SafeStayTask1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    notes = []

    def record(label, df):
        count = df.count()
        notes.append((label, count))
        print(f"{label}: {count}")
        return df

    try:
        df = spark.read.parquet(args.input)
        df = record("Original records", df)

        df = df.dropDuplicates(["offense_id"])
        df = record("After removing duplicates", df)

        df = df.withColumn(
            "date", F.to_timestamp("offense_date")
        )
        df = df.filter(F.col("date").isNotNull())
        df = record("After removing missing dates", df)

        geo_path = ROOT / "data/geo/mcpp.geojson"
        geo = json.loads(geo_path.read_text(encoding="utf-8"))
        valid_names = [
            feature["properties"]["neighborhood"]
            for feature in geo["features"]
        ]

        df = df.filter(F.col("neighborhood").isin(valid_names))
        df = record("After removing invalid neighborhoods", df)

        df = df.withColumn("lat", F.col("latitude").cast("double"))
        df = df.withColumn("lon", F.col("longitude").cast("double"))

        df = df.filter(
            F.col("lat").isNotNull()
            & F.col("lon").isNotNull()
            & (F.col("lat") != 0)
            & (F.col("lon") != 0)
            & F.col("lat").between(-90, 90)
            & F.col("lon").between(-180, 180)
        )
        df = record("After removing invalid coordinates", df)

        inside_seattle = F.udf(
            lambda lat, lon: find_neighbourhood(lat, lon) is not None,
            BooleanType()
        )

        df = df.filter(inside_seattle("lat", "lon"))
        df = record("After removing locations outside mapped Seattle", df)

        df = df.filter(
            F.col("nibrs_crime_against_category") != "NOT_A_CRIME"
        )
        df = record("After excluding NOT_A_CRIME", df)

        df = df.withColumn(
            "category",
            F.when(
                F.col("nibrs_crime_against_category") == "PERSON",
                "persons"
            ).when(
                F.col("nibrs_crime_against_category") == "PROPERTY",
                "property"
            ).otherwise("other")
        )

        df = df.withColumn("year", F.year("date"))
        df = df.withColumn("month", F.month("date"))

        keys = ["neighborhood", "year", "month"]

        monthly = df.groupBy(*keys).agg(
            F.count("*").alias("total"),
            F.sum(F.when(F.col("category") == "persons", 1)
                  .otherwise(0)).alias("persons"),
            F.sum(F.when(F.col("category") == "property", 1)
                  .otherwise(0)).alias("property"),
            F.sum(F.when(F.col("category") == "other", 1)
                  .otherwise(0)).alias("other")
        )

        offenses = df.groupBy(
            *keys, "offense_sub_category"
        ).count()

        ranking = Window.partitionBy(*keys).orderBy(
            F.desc("count"), F.asc("offense_sub_category")
        )

        top = offenses.withColumn(
            "rank", F.row_number().over(ranking)
        ).filter(F.col("rank") <= 3)

        top = top.groupBy(*keys).agg(
            F.expr(
                "concat_ws(' | ', transform("
                "sort_array(collect_list("
                "named_struct('rank', rank, 'offense', offense_sub_category)"
                ")), x -> x.offense))"
            ).alias("top3_offences")
        )

        result = monthly.join(top, keys, "left").withColumnRenamed(
            "neighborhood", "neighbourhood"
        )

        result = result.select(
            "neighbourhood", "year", "month", "total",
            "persons", "property", "other", "top3_offences"
        )

        output = ROOT / args.output
        summary = ROOT / args.summary

        output.parent.mkdir(parents=True, exist_ok=True)
        summary.parent.mkdir(parents=True, exist_ok=True)

        result.write.mode("overwrite").parquet(str(output))

        lines = []
        for i, (label, count) in enumerate(notes):
            lines.append(f"{label}: {count}")
            if i > 0:
                removed = notes[i - 1][1] - count
                lines.append(f"Removed in this step: {removed}")

        lines.append(f"Neighborhoods: {df.select('neighborhood').distinct().count()}")
        lines.append("Date range: 2022-01-01 to 2024-12-31")
        lines.append("Category mapping:")
        lines.append("PERSON -> persons")
        lines.append("PROPERTY -> property")
        lines.append("SOCIETY, ANY, -, and other remaining values -> other")
        lines.append("NOT_A_CRIME -> excluded")

        summary.write_text("\n".join(lines), encoding="utf-8")

        print("Finished cleaning and aggregation.")
        print("Output:", output)
        print("Summary:", summary)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
