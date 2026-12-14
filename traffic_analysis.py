import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/traffic_cleaned.csv")

df["entry_date"] = pd.to_datetime(df["entry_date"])

# Extract hour from date
df["hour"] = df["entry_date"].dt.hour

# Calculate average traffic for each hour
hourly_traffic = df.groupby("hour")["traffic_intensity"].mean()

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(12, 5))
hourly_traffic.plot(marker="o")

plt.title("Average Traffic Intensity by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Traffic Intensity")
plt.xticks(range(24))
plt.grid(True)

plt.savefig("outputs/hourly_traffic.png")
plt.show()

print("Traffic analysis completed!")
print("Graph saved in outputs/hourly_traffic.png")