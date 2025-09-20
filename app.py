import streamlit as st
import numpy as np
import joblib
from keras.models import load_model

# ----------------- Sidebar -----------------
st.sidebar.title("ℹ️ About")
st.sidebar.markdown("""
**Energy Consumption Prediction App**  

Enter your home & environment features to predict appliance energy usage using **Machine Learning (Random Forest)** and **Deep Learning (Neural Network)** models.  
""")
st.sidebar.info("Made with ❤️ using Streamlit")

# ----------------- Load Models -----------------
scaler = joblib.load("models/scaler.pkl")
rf_model = joblib.load("models/rf_model.pkl")
dl_model = load_model("models/dl_model.h5")

# ----------------- App Title -----------------
st.title("🏠 Energy Consumption Prediction")
st.markdown("---")
st.write("Adjust the inputs below and predict energy consumption instantly.")

# ----------------- Input Sections -----------------
st.header("🛋️ Room Features")
col1, col2 = st.columns(2)
with col1:
    T1 = st.number_input("Kitchen Temperature (°C)", value=20.0)
    RH_1 = st.number_input("Kitchen Humidity (%)", value=40.0)
    lights = st.selectbox("Lights (on/off)", [0, 1], index=0)
with col2:
    hour = st.slider("Hour of the day", 0, 23, 12)
    day = st.slider("Day of the month", 1, 31, 15)
    month = st.slider("Month", 1, 12, 6)

st.header("🌦️ Environment Features")
col3, col4 = st.columns(2)
with col3:
    T_out = st.number_input("Outside Temperature (°C)", value=6.6)
    RH_out = st.number_input("Outside Humidity (%)", value=92.0)
    Windspeed = st.number_input("Windspeed (m/s)", value=7.0)
with col4:
    Visibility = st.number_input("Visibility (m)", value=63.0)
    Press_mm_hg = st.number_input("Pressure (mm Hg)", value=733.5)
    Tdewpoint = st.number_input("Dew Point (°C)", value=5.3)

# ----------------- Feature Preparation -----------------
features = np.array([[T1, RH_1, lights, hour, day, month,
                      T_out, RH_out, Windspeed, Visibility,
                      Press_mm_hg, Tdewpoint]])
features_scaled = scaler.transform(features)

# ----------------- Prediction Tabs -----------------
st.markdown("---")
tabs = st.tabs(["🔮 Machine Learning (RF)", "🤖 Deep Learning (NN)"])

with tabs[0]:
    if st.button("Run ML Prediction"):
        pred_rf = rf_model.predict(features_scaled)[0]
        st.metric("ML Predicted Energy Consumption", f"{pred_rf:.2f} Wh")

with tabs[1]:
    if st.button("Run DL Prediction"):
        pred_dl = dl_model.predict(features_scaled)[0][0]
        st.metric("DL Predicted Energy Consumption", f"{pred_dl:.2f} Wh")

# ----------------- Footer -----------------
st.markdown("---")
st.caption("Created by **Your Name** • Powered by Streamlit • 2025")
