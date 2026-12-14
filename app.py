import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Traffic Forecasting",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Traffic Patterns Forecasting")
st.caption("Time Series Forecasting | Sensor 11281 | 2024")

# Load Data and Model
df = pd.read_csv("data/traffic_features.csv")
df["entry_date"] = pd.to_datetime(df["entry_date"])

model = joblib.load("models/traffic_model.pkl")

features = [
    "hour", "day_of_week", "month", "is_weekend",
    "lag_1", "lag_2", "lag_4", "lag_96",
    "rolling_mean_4"
]

# Dataset Information
with st.expander("📁 Dataset Information"):
    st.write("**Project:** Traffic Patterns Forecasting")
    st.write("**Sensor ID:** 11281")
    st.write("**Dataset Year:** 2024")
    st.write("**Data Interval:** Every 15 Minutes")
    st.write("**Processed Records:** 35,040")
    st.write("**Target Variable:** Traffic Intensity")

# Model Performance
col1, col2, col3 = st.columns(3)

col1.metric("Total Records", "35,040")
col2.metric("MAE", "45.55")
col3.metric("R² Score", "0.9585")

st.divider()

# Traffic Intensity Statistics
st.subheader("🚦 Traffic Intensity Statistics")

stat1, stat2, stat3 = st.columns(3)

stat1.metric(
    "Average Traffic",
    f"{df['traffic_intensity'].mean():.2f}"
)

stat2.metric(
    "Maximum Traffic",
    f"{df['traffic_intensity'].max()}"
)

stat3.metric(
    "Minimum Traffic",
    f"{df['traffic_intensity'].min()}"
)

st.divider()

# Average Traffic by Hour
st.subheader("📊 Average Traffic by Hour")

df["hour"] = df["entry_date"].dt.hour

hourly = df.groupby("hour")["traffic_intensity"].mean()

st.line_chart(hourly)

# Daily Traffic Trend
st.subheader("📅 Daily Traffic Trend (2024)")

daily_traffic = (
    df.set_index("entry_date")
    .resample("D")["traffic_intensity"]
    .mean()
)

st.line_chart(daily_traffic)

# Monthly Traffic Analysis
st.subheader("📆 Monthly Traffic Analysis (2024)")

month_names = {
    1: "January", 2: "February", 3: "March",
    4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September",
    10: "October", 11: "November", 12: "December"
}

monthly_traffic = (
    df.groupby(df["entry_date"].dt.month)["traffic_intensity"]
    .mean()
)

monthly_traffic.index = monthly_traffic.index.map(month_names)

st.bar_chart(monthly_traffic)

# Best and Worst Traffic Month
st.subheader("🏆 Best & Worst Traffic Month")

highest_month = monthly_traffic.idxmax()
lowest_month = monthly_traffic.idxmin()

best_col, worst_col = st.columns(2)

best_col.metric(
    "Highest Traffic Month",
    highest_month,
    f"{monthly_traffic.max():.2f} Average Traffic"
)

worst_col.metric(
    "Lowest Traffic Month",
    lowest_month,
    f"{monthly_traffic.min():.2f} Average Traffic"
)

# Weekday vs Weekend Comparison
st.subheader("📊 Weekday vs Weekend Traffic")

df["Day Type"] = df["is_weekend"].map({
    0: "Weekday",
    1: "Weekend"
})

day_comparison = (
    df.groupby("Day Type")["traffic_intensity"]
    .mean()
    .reindex(["Weekday", "Weekend"])
)

st.bar_chart(day_comparison)

# Traffic Congestion Analysis
st.subheader("🚦 Traffic Congestion Analysis")

df["Congestion Level"] = pd.cut(
    df["traffic_intensity"],
    bins=[-1, 300, 700, float("inf")],
    labels=["Low", "Medium", "High"]
)

congestion_counts = (
    df["Congestion Level"]
    .value_counts()
    .reindex(["Low", "Medium", "High"], fill_value=0)
)

st.bar_chart(congestion_counts)

# Traffic Congestion Percentage
st.subheader("📈 Traffic Congestion Percentage")

congestion_percentage = (
    congestion_counts / congestion_counts.sum() * 100
)

pct1, pct2, pct3 = st.columns(3)

pct1.metric("Low Traffic", f"{congestion_percentage['Low']:.2f}%")
pct2.metric("Medium Traffic", f"{congestion_percentage['Medium']:.2f}%")
pct3.metric("High Traffic", f"{congestion_percentage['High']:.2f}%")

# Actual vs Predicted Traffic
st.subheader("🤖 Actual vs Predicted Traffic")

split = int(len(df) * 0.8)
test = df.iloc[split:]

predictions = model.predict(test[features])

comparison = pd.DataFrame({
    "Actual": test["traffic_intensity"].values[:500],
    "Predicted": predictions[:500]
})

st.line_chart(comparison)

# Recent Traffic Records
st.subheader("🚗 Recent Traffic Records")

st.dataframe(
    df[["entry_date", "traffic_intensity"]].tail(10),
    use_container_width=True
)

# Next Interval Prediction
st.subheader("🔮 Next Interval Prediction (Based on 2024 Data)")

latest = df.iloc[-1]

next_time = latest["entry_date"] + pd.Timedelta(minutes=15)

next_input = pd.DataFrame([{
    "hour": next_time.hour,
    "day_of_week": next_time.dayofweek,
    "month": next_time.month,
    "is_weekend": int(next_time.dayofweek >= 5),
    "lag_1": latest["traffic_intensity"],
    "lag_2": latest["lag_1"],
    "lag_4": latest["lag_2"],
    "lag_96": latest["lag_96"],
    "rolling_mean_4": latest["rolling_mean_4"]
}])

prediction = model.predict(next_input)[0]

st.metric(
    "Predicted Traffic Intensity",
    f"{max(0, prediction):.2f}"
)

st.caption(
    f"Prediction based on latest available record: {next_time}"
)

# Traffic Pattern Insights
st.subheader("💡 Traffic Pattern Insights")

insight1, insight2 = st.columns(2)

insight1.info(
    f"October recorded the highest average traffic "
    f"intensity of {monthly_traffic.max():.2f}."
)

insight2.info(
    f"August recorded the lowest average traffic "
    f"intensity of {monthly_traffic.min():.2f}."
)

busiest_hour = hourly.idxmax()
quietest_hour = hourly.idxmin()

insight3, insight4 = st.columns(2)

insight3.info(
    f"Peak traffic hour: {busiest_hour}:00."
)

insight4.info(
    f"Lowest traffic hour: {quietest_hour}:00."
)

insight5, insight6 = st.columns(2)

insight5.info(
    f"Medium traffic is the most common congestion "
    f"category ({congestion_percentage['Medium']:.2f}%)."
)

insight6.info(
    f"Weekday average traffic: "
    f"{day_comparison['Weekday']:.2f} | "
    f"Weekend average traffic: "
    f"{day_comparison['Weekend']:.2f}."
)

st.success("Traffic forecasting dashboard loaded successfully!")