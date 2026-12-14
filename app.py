
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Industrial IoT Anomaly Detection",
    page_icon="🏭",
    layout="centered"
)

# Application title
st.title("🏭 Industrial IoT Anomaly Detection")
st.markdown("""
### AI-Based Predictive Maintenance System

This application uses a Random Forest machine learning
model to analyse industrial machine sensor readings
and predict potential machine failures.

**Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset

**Model:** Random Forest Classifier
""")

st.write(
    "Enter machine sensor readings to predict "
    "whether the machine is likely to fail."
)

st.divider()

# Machine sensor inputs
st.subheader("Machine Sensor Readings")

machine_type = st.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temperature = st.number_input(
    "Air Temperature (K)",
    min_value=250.0,
    max_value=350.0,
    value=300.0
)

process_temperature = st.number_input(
    "Process Temperature (K)",
    min_value=250.0,
    max_value=400.0,
    value=310.0
)

rotational_speed = st.number_input(
    "Rotational Speed (rpm)",
    min_value=0,
    max_value=5000,
    value=1500
)

torque = st.number_input(
    "Torque (Nm)",
    min_value=0.0,
    max_value=100.0,
    value=40.0
)

tool_wear = st.number_input(
    "Tool Wear (min)",
    min_value=0,
    max_value=300,
    value=100
)
# Failure alert threshold
threshold = st.slider(
    "Failure Alert Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.3,
    step=0.05
)
# Prediction button
if st.button("Predict Machine Condition"):

    input_data = pd.DataFrame([{
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type_H": int(machine_type == "H"),
        "Type_L": int(machine_type == "L"),
        "Type_M": int(machine_type == "M")
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    st.subheader("Sensor Readings Summary")

summary = pd.DataFrame({
    "Sensor": [
        "Machine Type",
        "Air Temperature (K)",
        "Process Temperature (K)",
        "Rotational Speed (rpm)",
        "Torque (Nm)",
        "Tool Wear (min)"
    ],
    "Value": [
        machine_type,
        air_temperature,
        process_temperature,
        rotational_speed,
        torque,
        tool_wear
    ]
})

st.table(summary)

    if probability >= threshold:
        st.error("⚠️ Machine Failure Predicted")
    else:
        st.success("✅ No Machine Failure Predicted")

    st.write(
    f"Estimated failure probability: {probability * 100:.2f}%"
)

st.progress(float(probability))

st.write(
    f"Selected alert threshold: {threshold * 100:.0f}%"
)
    
   
    st.caption(
        "This is a model prediction using a synthetic dataset, "
        "not a live industrial monitoring system."
    )
