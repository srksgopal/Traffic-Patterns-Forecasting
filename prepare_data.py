import pandas as pd

FILE = "data/sensor_11281.csv"
OUTPUT = "data/traffic_cleaned.csv"

df = pd.read_csv(FILE)

# Convert date into datetime format
df["entry_date"] = pd.to_datetime(df["entry_date"])

# Sort records chronologically
df = df.sort_values("entry_date")

# Check duplicate dates
print("Duplicate dates:", df["entry_date"].duplicated().sum())

# Save prepared dataset
df.to_csv(OUTPUT, index=False)

print("\nData preparation completed!")
print("Total records:", len(df))
print("Date range:", df["entry_date"].min(), "to", df["entry_date"].max())
print("Saved:", OUTPUT)