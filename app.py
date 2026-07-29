import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime

st.set_page_config(page_title="ER Demand Forecasting", layout="wide")

st.title("🏥 Hospital ER Demand Forecasting Dashboard")
st.markdown("Predicting daily emergency room patient volume using Time Series analysis.")

# --- Mock Data Generation (For Demonstration Purposes) ---
# In a real scenario, you would load from `data/` and use `src/forecast.py`
@st.cache_data
def generate_mock_data():
    dates = pd.date_range(start="2023-01-01", end=datetime.date.today(), freq='D')
    # Baseline + weekly seasonality + some random noise
    base_volume = 120
    seasonality = np.sin(np.arange(len(dates)) * (2 * np.pi / 7)) * 30
    noise = np.random.normal(0, 10, len(dates))
    volume = base_volume + seasonality + noise
    
    df = pd.DataFrame({'Date': dates, 'Patient_Volume': volume.astype(int)})
    df.set_index('Date', inplace=True)
    return df

st.sidebar.header("Controls")
forecast_days = st.sidebar.slider("Days to Forecast", min_value=7, max_value=60, value=30)

st.subheader("Historical Data")
df = generate_mock_data()
st.line_chart(df['Patient_Volume'])

st.subheader(f"Forecast for the next {forecast_days} days")
st.info("In a full implementation, this will call `src/forecast.py` to run the SARIMA model. Showing a mock forecast for demonstration.")

# Mock forecast
last_date = df.index[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')
future_seasonality = np.sin(np.arange(len(df), len(df) + forecast_days) * (2 * np.pi / 7)) * 30
future_volume = 120 + future_seasonality
forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted_Volume': future_volume.astype(int)})
forecast_df.set_index('Date', inplace=True)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df.index[-60:], df['Patient_Volume'].iloc[-60:], label="Historical (Last 60 Days)", color="blue")
ax.plot(forecast_df.index, forecast_df['Predicted_Volume'], label="Forecast", color="red", linestyle="--")
ax.legend()
ax.set_title("Patient Volume Forecast")
ax.set_ylabel("Number of Patients")
st.pyplot(fig)

st.success("Dashboard successfully loaded! Your Streamlit app is working.")
