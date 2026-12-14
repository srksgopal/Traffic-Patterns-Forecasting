import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset and trained model
df = pd.read_csv("data/traffic_features.csv")
model = joblib.load("models/traffic_model.pkl")

features = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_96",
    "rolling_mean_4"
]

# Same chronological test split
split = int(len(df) * 0.8)
test = df.iloc[split:]

X_test = test[features]
y_test = test["traffic_intensity"]

# Predict traffic
predictions = model.predict(X_test)

# Compare actual and predicted
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

os.makedirs("outputs", exist_ok=True)

comparison.to_csv(
    "outputs/predictions.csv",
    index=False
)

# Plot first 500 test readings
plt.figure(figsize=(14, 6))

plt.plot(
    y_test.values[:500],
    label="Actual Traffic"
)

plt.plot(
    predictions[:500],
    label="Predicted Traffic"
)

plt.title("Actual vs Predicted Traffic Intensity")
plt.xlabel("Time Intervals (15 Minutes)")
plt.ylabel("Traffic Intensity")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png")
plt.show()

print("Evaluation completed!")
print("Graph saved in outputs/actual_vs_predicted.png")
print("Predictions saved in outputs/predictions.csv")