import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings("ignore")

class ERDemandForecaster:
    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
        """
        Initialize the forecasting model.
        Default is a SARIMA model expecting weekly seasonality (7 days).
        """
        self.order = order
        self.seasonal_order = seasonal_order
        self.model_fit = None

    def train(self, timeseries_data):
        """
        Train the SARIMA model on historical data.
        :param timeseries_data: A pandas Series with a DatetimeIndex
        """
        print("Training model...")
        model = SARIMAX(timeseries_data, 
                        order=self.order, 
                        seasonal_order=self.seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False)
        self.model_fit = model.fit(disp=False)
        print("Model training complete.")

    def predict(self, steps=30):
        """
        Predict the future 'steps' days.
        :param steps: Number of future periods to forecast.
        """
        if self.model_fit is None:
            raise ValueError("Model has not been trained yet!")
        
        forecast = self.model_fit.get_forecast(steps=steps)
        predicted_mean = forecast.predicted_mean
        conf_int = forecast.conf_int()
        
        return predicted_mean, conf_int

if __name__ == "__main__":
    # Example usage:
    # df = pd.read_csv('../data/er_data.csv', parse_dates=True, index_col='Date')
    # forecaster = ERDemandForecaster()
    # forecaster.train(df['Patient_Volume'])
    # predictions, confidence_intervals = forecaster.predict(steps=7)
    # print(predictions)
    pass
