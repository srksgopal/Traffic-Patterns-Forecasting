import pandas as pd

FILE = "data/sensor_11281.csv"

df = pd.read_csv(FILE)

print("SENSOR ID: 11281")
print("TOTAL RECORDS:", len(df))

print("\nCOLUMN DETAILS:")
print(df.dtypes)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nTRAFFIC INTENSITY:")
print(df["traffic_intensity"].describe())

print("\nINTERPOLATED VALUES:")
print(df["is_interpolated"].value_counts(dropna=False))

print("\nFIRST 5 RECORDS:")
print(df.head().to_string(index=False))