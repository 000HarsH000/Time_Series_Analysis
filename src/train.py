import os
import pickle
import warnings
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings("ignore")


# PATH CONFIGURATION
DATA_PATH = "data/train.csv" 
MODEL_PATH = "models/model.pkl"

# SARIMA orders
ORDER = (1, 0, 1)
SEASONAL_ORDER = (1, 1, 0, 52)

# LOADING DATA
def load_data(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    ts = (
        df.groupby("Date")["Weekly_Sales"]
          .sum()
          .asfreq("W-FRI")
          .ffill()
    )
    return ts


# TRAINING MODEL
def train_model(ts):
    model = SARIMAX(
        ts,
        order=ORDER,
        seasonal_order=SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit()
    return results


# SAVING MODEL
def save_model(fitted_model, ts, path):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)

    model_data = {
        "params": fitted_model.params,
        "order": fitted_model.model.order,
        "seasonal_order": fitted_model.model.seasonal_order,
        "last_values": ts.iloc[-52:] 
    }

    with open(path, "wb") as f:
        pickle.dump(model_data, f)


# MAIN PIPELINE
def main():
    print("Loading data...")
    ts = load_data(DATA_PATH)

    print("Training SARIMA model...")
    fitted_model = train_model(ts)

    print("Training completed successfully.")
    print(fitted_model.summary())

    with open("models/model_summary.txt", "w") as f:
        f.write(fitted_model.summary().as_text())

    print("Saving model...")
    save_model(fitted_model, ts, MODEL_PATH)


if __name__ == "__main__":
    main()
