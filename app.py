import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime


st.set_page_config(
    page_title="Smart Traffic Signal Optimizer",
    page_icon="🚦",
    layout="wide"
)


# loading all the artifacts which was made from our previous notebook

@st.cache_resource
def load_model_and_thresholds():
    model = joblib.load(r"S:\Source Code\Projects\Traffic_management\main_project\traffic_app\model.pkl") # Change these locations according to the place where model & thresholds are built
    low_th, high_th = joblib.load(r"S:\Source Code\Projects\Traffic_management\main_project\traffic_app\thresholds.pkl")
    return model, low_th, high_th

model, low_th, high_th = load_model_and_thresholds()


st.title("🚦 Smart Traffic Signal Optimization System")
st.caption(
    "An ML-powered system that predicts traffic congestion and "
    "recommends adaptive signal timings in real time."
)
st.divider()
st.write("Predict traffic congestion and optimize signal timing using ML")
left_col, right_col = st.columns([1.2, 1])

# user side bar
with st.sidebar:
    st.header("🧾 Input Conditions")

    date_time = st.datetime_input(
        "Date & Time",
        value=datetime.now()
    )

    st.subheader("🌡 Weather Measurements")
    temp = st.slider("Temperature (K)", 250, 320, 290)
    rain_1h = st.slider("Rain (mm)", 0.0, 10.0, 0.0)
    snow_1h = st.slider("Snow (mm)", 0.0, 10.0, 0.0)
    clouds_all = st.slider("Cloud Cover (%)", 0, 100, 40)

    is_rain = int(rain_1h > 0)

    st.subheader("📅 Calendar Flags")
    is_holiday = st.checkbox("Holiday")

    st.subheader("🌦 Weather Condition (One-Hot)")
    weather_clear = st.checkbox("Clear", value=True)
    weather_clouds = st.checkbox("Clouds")
    weather_rain = st.checkbox("Rain")
    weather_snow = st.checkbox("Snow")
    weather_mist = st.checkbox("Mist")
    weather_fog = st.checkbox("Fog")
    weather_haze = st.checkbox("Haze")
    weather_smoke = st.checkbox("Smoke")
    weather_thunderstorm = st.checkbox("Thunderstorm")
    weather_drizzle = st.checkbox("Drizzle")
    weather_squall = st.checkbox("Squall")


weather_flags = [
    weather_clear, weather_clouds, weather_rain, weather_snow,
    weather_mist, weather_fog, weather_haze,
    weather_smoke, weather_thunderstorm, weather_drizzle, weather_squall
]

if sum(weather_flags) != 1:
    st.sidebar.warning("Please select exactly ONE weather condition.")


# Feature construction 
hour = date_time.hour
day = date_time.day
month = date_time.month
year = date_time.year
is_weekend = int(date_time.weekday() >= 5)
is_peak_hour = int(hour in [7,8,9,16,17,18])



# handles lag features, this is a demo, comment is out before running
lag_1h = st.sidebar.number_input("Traffic 1 hour ago", 0, 8000, 4000)
lag_3h = st.sidebar.number_input("Traffic 3 hours ago", 0, 8000, 3800)
lag_24h = st.sidebar.number_input("Traffic 24 hours ago", 0, 8000, 3600)

roll_mean_3h = (lag_1h + lag_3h) / 2
roll_mean_24h = lag_24h

# Building input dataFrame
input_df = pd.DataFrame({
    "temp": [temp],
    "rain_1h": [rain_1h],
    "snow_1h": [snow_1h],
    "clouds_all": [clouds_all],
    "year": [year],
    "month": [month],
    "day": [day],
    "hour": [hour],
    "is_weekend": [is_weekend],
    "is_peak_hour": [is_peak_hour],
    "lag_1h": [lag_1h],
    "lag_3h": [lag_3h],
    "lag_24h": [lag_24h],
    "roll_mean_3h": [roll_mean_3h],
    "roll_mean_24h": [roll_mean_24h],
    "is_holiday": [int(is_holiday)],
    "is_rain": [is_rain],

    "weather_main_Clear": [int(weather_clear)],
    "weather_main_Clouds": [int(weather_clouds)],
    "weather_main_Rain": [int(weather_rain)],
    "weather_main_Snow": [int(weather_snow)],
    "weather_main_Mist": [int(weather_mist)],
    "weather_main_Fog": [int(weather_fog)],
    "weather_main_Haze": [int(weather_haze)],
    "weather_main_Smoke": [int(weather_smoke)],
    "weather_main_Thunderstorm": [int(weather_thunderstorm)],
    "weather_main_Drizzle": [int(weather_drizzle)],
    "weather_main_Squall": [int(weather_squall)],
})





# encoding weather & Align columns 
# weather_encoded = encoder.transform(input_df[['weather_main']])
# weather_cols = encoder.get_feature_names_out(['weather_main'])

# weather_df = pd.DataFrame(weather_encoded, columns=weather_cols)

# input_df = pd.concat(
#     [input_df.drop(columns=['weather_main']), weather_df],
#     axis=1
# )

# Prediction + Congestion level
input_df = input_df[model.feature_names_in_]
predicted_volume = int(model.predict(input_df)[0])

if predicted_volume < low_th:
    congestion = "Low"
elif predicted_volume > high_th:
    congestion = "High"
else:
    congestion = "Medium"

# Streamlit metric system 
with right_col:
    st.subheader("📊 Prediction Results")

    c1, c2 = st.columns(2)
    c1.metric("Predicted Traffic Volume", f"{predicted_volume:,}")
    c2.metric("Congestion Level", congestion)

    st.divider()

# timing logic + display 
# Signal optimization logic

def optimize_signal(predicted_volume, is_peak):
    base_green = 60

    if predicted_volume < low_th:
        green = 40
    elif predicted_volume > high_th:
        green = 90
    else:
        green = base_green

    if is_peak:
        green = min(95, green + 10)

    red = 120 - green
    return green, red

green, red = optimize_signal(predicted_volume, is_peak_hour)

green, red = optimize_signal(predicted_volume, is_peak_hour)

with right_col:
    st.subheader("🚦 Signal Timing Recommendation")

    c1, c2 = st.columns(2)
    c1.success(f"🟢 Green Time\n{green} seconds")
    c2.error(f"🔴 Red Time\n{red} seconds")
    st.divider()

with right_col:
    st.subheader("🧠 What Influenced This Prediction?")

    importances = model.feature_importances_
    feature_names = model.feature_names_in_

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(10)

    st.bar_chart(fi_df.set_index("Feature"))


# Traffic Trend Chart
with right_col:
    st.subheader("📈 Traffic Trend (Last 24h vs Predicted)")

    # simulate last 24h traffic using lag inputs
    past_hours = ["-24h", "-3h", "-1h", "Now"]
    traffic_values = [lag_24h, lag_3h, lag_1h, predicted_volume]

    trend_df = pd.DataFrame({
        "Time": past_hours,
        "Traffic Volume": traffic_values
    })

    st.line_chart(trend_df.set_index("Time"))





with right_col:
    if congestion == "High":
        st.info(
            "High congestion detected. Green time has been increased "
            "to reduce queue buildup and improve throughput."
        )
    elif congestion == "Low":
        st.info(
            "Low traffic conditions detected. Green time has been reduced "
            "to minimize unnecessary waiting."
        )
    else:
        st.info(
            "Moderate traffic conditions detected. Default signal timing applied."
        )
st.divider()
st.caption("Built with Python • scikit-learn • Streamlit")

