import pandas as pd
import os

FILE = "data/traffic_data_2024.csv"
OUTPUT = "outputs/sensor_summary.csv"
CHUNK_SIZE = 100_000

# Check dataset file
if not os.path.exists(FILE):
    print("ERROR: Dataset file not found!")
    raise SystemExit

stats = {}
chunk_number = 0

print("Scanning traffic dataset...")
print("Please wait. Do not close CMD.\n")

try:
    for chunk in pd.read_csv(
        FILE,
        usecols=[
            "sensor_id",
            "entry_date",
            "traffic_intensity",
            "read_error",
            "is_interpolated"
        ],
        chunksize=CHUNK_SIZE,
        engine="python",
        on_bad_lines="skip"
    ):

        chunk_number += 1

        # Convert date column
        chunk["entry_date"] = pd.to_datetime(
            chunk["entry_date"],
            errors="coerce"
        )

        # Prepare error and interpolation columns
        chunk["read_error"] = (
            chunk["read_error"]
            .fillna("N")
            .astype(str)
            .str.strip()
        )

        chunk["is_interpolated"] = pd.to_numeric(
            chunk["is_interpolated"],
            errors="coerce"
        ).fillna(0)

        chunk["error_count"] = (
            chunk["read_error"] != "N"
        ).astype(int)

        # Group records by sensor
        grouped = chunk.groupby("sensor_id").agg(
            records=("entry_date", "count"),
            start_date=("entry_date", "min"),
            end_date=("entry_date", "max"),
            errors=("error_count", "sum"),
            interpolated=("is_interpolated", "sum")
        )

        # Combine results from each chunk
        for sensor, row in grouped.iterrows():

            if sensor not in stats:
                stats[sensor] = row.to_dict()

            else:
                old = stats[sensor]

                old["records"] += row["records"]

                if pd.notna(row["start_date"]):
                    if (
                        pd.isna(old["start_date"])
                        or row["start_date"] < old["start_date"]
                    ):
                        old["start_date"] = row["start_date"]

                if pd.notna(row["end_date"]):
                    if (
                        pd.isna(old["end_date"])
                        or row["end_date"] > old["end_date"]
                    ):
                        old["end_date"] = row["end_date"]

                old["errors"] += row["errors"]
                old["interpolated"] += row["interpolated"]

        print(
            f"Processed chunks: {chunk_number} | "
            f"Sensors found: {len(stats)}"
        )

    # Create final summary
    if not stats:
        print("ERROR: No valid sensor records found!")
        raise SystemExit

    result = pd.DataFrame.from_dict(
        stats,
        orient="index"
    )

    result.index.name = "sensor_id"

    result = result.sort_values(
        "records",
        ascending=False
    )

    # Save output
    os.makedirs("outputs", exist_ok=True)

    result.to_csv(OUTPUT)

    print("\nTOP 10 SENSORS:")
    print(result.head(10).to_string())

    print("\nSaved:", OUTPUT)
    print("Dataset scanning completed!")

except Exception as e:
    print("\nERROR OCCURRED:")
    print(type(e).__name__, ":", e)