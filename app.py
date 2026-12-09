import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Εκπαίδευση του μοντέλου από το day.csv (γίνεται μία φορά, όταν ξεκινά η εφαρμογή)
@st.cache_resource
def load_model():
    df = pd.read_csv("day.csv")
    features = [
        "season", "yr", "mnth", "holiday", "weekday", "workingday",
        "weathersit", "temp", "atemp", "hum", "windspeed"
    ]
    model = LinearRegression()
    model.fit(df[features], df["cnt"])
    return model

model = load_model()

# App title
st.title("Bike Sharing Demand Prediction")

# Introduction
st.write(
    "This application predicts the number of bike rentals "
    "based on weather and calendar conditions."
)

st.header("Enter the prediction features")

# Input features
season = st.selectbox("Season", [1, 2, 3, 4])
yr = st.selectbox("Year", [0, 1])
mnth = st.selectbox("Month", list(range(1, 13)))
holiday = st.selectbox("Holiday", [0, 1])
weekday = st.selectbox("Weekday", list(range(7)))
workingday = st.selectbox("Working Day", [0, 1])
weathersit = st.selectbox("Weather Situation", [1, 2, 3, 4])

temp = st.number_input("Temperature", min_value=0.0, max_value=1.0, value=0.5)
atemp = st.number_input("Feels-like Temperature", min_value=0.0, max_value=1.0, value=0.5)
hum = st.number_input("Humidity", min_value=0.0, max_value=1.0, value=0.5)
windspeed = st.number_input("Windspeed", min_value=0.0, max_value=1.0, value=0.2)

# Create input DataFrame
yr = 1
input_data = pd.DataFrame([{
    "season": season,
    "yr": yr,
    "mnth": mnth,
    "holiday": holiday,
    "weekday": weekday,
    "workingday": workingday,
    "weathersit": weathersit,
    "temp": temp,
    "atemp": atemp,
    "hum": hum,
    "windspeed": windspeed
}])

# Make prediction
if st.button("Predict Bike Rentals"):
    prediction = model.predict(input_data)
    st.success(f"Predicted bike rentals: {prediction[0]:.0f}")
