import pickle
import warnings
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Annotated
from statsmodels.tsa.statespace.sarimax import SARIMAX
from contextlib import asynccontextmanager

warnings.filterwarnings("ignore")

MODEL_PATH = "models/model.pkl"

# GLOBAL STORAGE
model_data = {}


# Lifespan handler (replaces on_event)
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_data

    print("Loading model...")
    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)

    yield  # app runs here

    print("Shutting down...")


# FASTAPI APP
app = FastAPI(
    title="Weekly Sales Forecast API",
    description="Forecast weekly sales using a trained SARIMA model",
    version="2.0.0",
    lifespan=lifespan
)


# REQUEST SCHEMA
class ForecastRequest(BaseModel):
    steps: Annotated[int, Field(gt=0, lt=52)]
    confidence: float = Field(default=0.95, gt=0.5, lt=0.99)


# FORECAST ENDPOINT
@app.post("/forecast")
def forecast(request: ForecastRequest):

    if not model_data:
        return {"error": "Model not loaded"}

    # Rebuild model
    model = SARIMAX(
        model_data["last_values"],
        order=model_data["order"],
        seasonal_order=model_data["seasonal_order"],
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.filter(model_data["params"])

    forecast_res = fitted_model.get_forecast(steps=request.steps)
    forecast_mean = forecast_res.predicted_mean
    conf_int = forecast_res.conf_int(alpha=1 - request.confidence)

    # Format response
    response = []
    for i in range(len(forecast_mean)):
        response.append({
            "date": str(forecast_mean.index[i]),
            "forecast": float(forecast_mean.values[i]),
            "lower": float(conf_int.iloc[i, 0]),
            "upper": float(conf_int.iloc[i, 1])
        })

    return response