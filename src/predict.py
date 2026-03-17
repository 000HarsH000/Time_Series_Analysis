import pickle
import pandas as pd
import warnings
warnings.filterwarnings("ignore")


# PATH CONFIGURATION
MODEL_PATH = "models/model.pkl"
OUTPUT_PATH = "data/predictions.csv"
FORECAST_STEPS = 12   # number of weeks to forecast


# LOADING MODEL
def load_model(path):
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model


# FORECASTING
def generate_forecast(fitted_model, steps):
    forecast_res = fitted_model.get_forecast(steps=steps)
    forecast_mean = forecast_res.predicted_mean
    conf_int = forecast_res.conf_int(alpha=0.05)
    return forecast_mean, conf_int
    

# MAIN PIPELINE
def main():
    print("Loading trained model...")
    fitted_model = load_model(MODEL_PATH)

    print(f"Generating forecast for next {FORECAST_STEPS} weeks...")
    forecast_mean, conf_int = generate_forecast(fitted_model, FORECAST_STEPS)

    forecast_df = pd.DataFrame({
        "Date": forecast_mean.index,
        "Forecast": forecast_mean.values,
        "Lower_95_CI": conf_int.iloc[:, 0].values,
        "Upper_95_CI": conf_int.iloc[:, 1].values
    })

    print("\nForecast results:")
    print(forecast_df)

    forecast_df.to_csv(OUTPUT_PATH, index=False)
    print("\nPredictions saved to predictions.csv")


if __name__ == "__main__":
    main()
