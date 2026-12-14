import pandas as pd
import os

FILE = "data/traffic_data_2024.csv"
OUTPUT = "data/sensor_11281.csv"

SENSOR_ID = 11281
CHUNK_SIZE = 100_000

first_chunk = True
total_rows = 0

print("Extracting Sensor 11281 data...")

for chunk in pd.read_csv(
    FILE,
    usecols=[
        "sensor_id",
        "entry_date",
        "traffic_intensity",
        "sensor_occupancy",
        "avg_speed",
        "is_interpolated"
    ],
    chunksize=CHUNK_SIZE,
    on_bad_lines="skip"
):
    selected = chunk[chunk["sensor_id"] == SENSOR_ID]

    if not selected.empty:
        selected.to_csv(
            OUTPUT,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        total_rows += len(selected)
        first_chunk = False

    print("Rows extracted:", total_rows)

print("\nExtraction completed!")
print("Total records:", total_rows)
print("Saved file:", OUTPUT)