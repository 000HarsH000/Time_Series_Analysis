import streamlit as st
import pandas as pd
import requests

# FASTAPI ENDPOINT
API_URL = "http://localhost:8000/forecast"

st.set_page_config(
    page_title="Weekly Sales Forecast",
    layout="centered"
)

st.title("Weekly Sales Forecast")
st.write("Forecast future weekly sales using a trained SARIMA model.")

# USER INPUT
steps = st.slider(
    "Select number of weeks to forecast",
    min_value=1,
    max_value=51,
    value=12
)

# BUTTON
if st.button("Generate Forecast"):
    payload = {"steps": steps}

    try:
        response = requests.post(API_URL, json=payload)

        if response.status_code == 200:
            data = response.json()
            df = pd.DataFrame(data)

            st.success("Forecast generated successfully!")

            # Display table
            st.subheader("Forecast Data")
            st.dataframe(df)

            # Plot
            st.subheader(" Forecast Plot")
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")

            st.line_chart(
                df[["forecast", "lower", "upper"]]
)

        else:
            st.error(f"API Error: {response.status_code}")
            st.text(response.text)

    except requests.exceptions.ConnectionError:
        st.error("❌ Could not connect to FastAPI server. Make sure it is running.")
