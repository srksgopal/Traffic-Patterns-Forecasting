import pandas as pd

FILE = "data/traffic_cleaned.csv"
OUTPUT = "data/traffic_features.csv"

df = pd.read_csv(FILE)

df["entry_date"] = pd.to_datetime(df["entry_date"])
df = df.sort_values("entry_date").reset_index(drop=True)

# Time-based features
df["hour"] = df["entry_date"].dt.hour
df["day_of_week"] = df["entry_date"].dt.dayofweek
df["month"] = df["entry_date"].dt.month
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Previous traffic values
df["lag_1"] = df["traffic_intensity"].shift(1)
df["lag_2"] = df["traffic_intensity"].shift(2)
df["lag_4"] = df["traffic_intensity"].shift(4)
df["lag_96"] = df["traffic_intensity"].shift(96)

# Rolling average using past readings only
df["rolling_mean_4"] = (
    df["traffic_intensity"].shift(1).rolling(4).mean()
)

# Remove rows without complete lag history
df = df.dropna().reset_index(drop=True)

df.to_csv(OUTPUT, index=False)

print("Feature engineering completed!")
print("Total records:", len(df))
print("Features:", df.columns.tolist())
print("Saved:", OUTPUT)