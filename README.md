# Hospital ER Demand Forecasting (Time Series)

This project uses Time Series analysis to predict daily Emergency Room (ER) patient volume. Predicting patient demand helps hospital administrators optimize nurse and doctor staffing schedules to prevent understaffing or overstaffing.

## Project Structure
- `data/`: Contains the historical patient volume datasets.
- `notebooks/`: Jupyter notebooks containing Exploratory Data Analysis (EDA) and initial model training.
- `src/`: Python source code for training and running the models.
- `app.py`: A Streamlit dashboard to interactively visualize the forecasts.

## Getting Started

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Dashboard:**
   ```bash
   streamlit run app.py
   ```
