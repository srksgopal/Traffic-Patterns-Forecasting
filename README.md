**# Traffic Patterns Forecasting**



**A Machine Learning project for analyzing and forecasting traffic patterns using Python, Random Forest and Streamlit.**



**## Project Overview**



**This project analyzes historical traffic data collected from road sensors and uses Machine Learning to understand traffic patterns and predict future traffic intensity.**



**## Objectives**



**- Analyze historical traffic data.**

**- Identify hourly, daily and monthly traffic patterns.**

**- Study weekday and weekend traffic differences.**

**- Analyze traffic congestion levels.**

**- Predict traffic intensity using a Random Forest model.**

**- Display results through an interactive Streamlit dashboard.**



**## Dataset Information**



**- Sensor ID: 11281**

**- Year: 2024**

**- Data interval: 15 minutes**

**- Processed records: 35,040**

**- Target variable: Traffic Intensity**



**The original dataset is not included because of its large file size.**



**## Technologies Used**



**- Python**

**- Pandas**

**- NumPy**

**- Matplotlib**

**- Seaborn**

**- Scikit-learn**

**- Streamlit**

**- Joblib**



**## Machine Learning Model**



**Algorithm: Random Forest Regressor**



**The dataset was divided chronologically into 80% training data and 20% testing data.**



**### Model Evaluation**



**| Metric | Result |**

**|---|---:|**

**| MAE | 45.55 |**

**| RMSE | 62.74 |**

**| R² Score | 0.9585 |**



**## Project Structure**



**- app.py – Streamlit dashboard**

**- train\_model.py – Model training**

**- evaluate\_model.py – Model evaluation**

**- create\_features.py – Feature engineering**

**- prepare\_data.py – Data preparation**

**- extract\_sensor.py – Sensor data extraction**

**- inspect\_dataset.py – Dataset inspection**

**- verify\_sensor.py – Data verification**

**- traffic\_analysis.py – Traffic analysis**

**- data/ – Processed datasets**

**- models/ – Trained model**

**- outputs/ – Graphs and prediction results**



**## Installation**



**Install the required libraries:**



&#x20;   **pip install -r requirements.txt**



**## Run the Dashboard**



&#x20;   **python -m streamlit run app.py**



**## Important Note**



**The dashboard uses historical 2024 data. Its next-interval prediction is based on the final available historical record and does not represent live traffic data.**



**## Author**



**Gopal Dey**



**BCA – Usha Martin University**

