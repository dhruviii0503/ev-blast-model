import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("lr_ev blast.pkl")   # Make sure file name is correct

st.title("EV Battery Failure Prediction")

# ---- User Inputs ----
Battery_Type = st.number_input("Battery_Type")
Poor_Cell_Design = st.number_input("Poor_Cell_Design")
External_Abuse = st.number_input("External_Abuse")
Poor_Battery_Design = st.number_input("Poor_Battery_Design")
Short_Circuits = st.number_input("Short_Circuits")
Temperature = st.number_input("Temperature")
Overcharge_Overdischarge = st.number_input("Overcharge_Overdischarge")
Battery_Maintenance = st.number_input("Battery_Maintenance")
Battery_Health = st.number_input("Battery_Health")

# ---- Create DataFrame ----
input_data = pd.DataFrame({
    "Battery_Type": [Battery_Type],
    "Poor_Cell_Design": [Poor_Cell_Design],
    "External_Abuse": [External_Abuse],
    "Poor_Battery_Design": [Poor_Battery_Design],
    "Short_Circuits": [Short_Circuits],
    "Temperature": [Temperature],
    "Overcharge_Overdischarge": [Overcharge_Overdischarge],
    "Battery_Maintenance": [Battery_Maintenance],
    "Battery_Health": [Battery_Health]
})

# ---- Prediction ----
if st.button("Predict"):

    try:
        # Ensure column order matches training
        input_data = input_data[model.feature_names_in_]

        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.error("⚠️ High Risk of Battery Failure")
        else:
            st.success("✅ Battery is Safe")

    except Exception as e:
        st.error("Feature mismatch error.")
        st.write("Model expects:", model.feature_names_in_)
        st.write("But received:", input_data.columns)
