"""Streamlit demo for the synthetic diabetes classification project."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    metadata = json.loads((PROJECT_DIR / "diabetes_model_metadata.json").read_text())
    model = joblib.load(PROJECT_DIR / "diabetes_model.joblib")
    return model, metadata["prepared_input_columns"]


st.set_page_config(page_title="Diabetes Classification Demo")
st.title("Diabetes Classification Demo")
st.caption("CDS 4003 student prototype trained on synthetic data. Use sample profiles only.")

try:
    model, columns = load_model()
except FileNotFoundError:
    st.error("Place diabetes_model.joblib and diabetes_model_metadata.json beside app.py.")
    st.stop()

defaults = {
    "age": 50, "alcohol_consumption_per_week": 1,
    "physical_activity_minutes_per_week": 150, "diet_score": 6.0,
    "sleep_hours_per_day": 7.0, "screen_time_hours_per_day": 4.0,
    "bmi": 27.0, "waist_to_hip_ratio": 0.85, "systolic_bp": 120,
    "diastolic_bp": 80, "heart_rate": 72, "glucose_fasting": 100,
    "glucose_postprandial": 130, "hba1c": 5.5,
}
history = {"family_history_diabetes", "hypertension_history", "cardiovascular_history"}
with st.form("profile"):
    values = {}
    for column in columns:
        label = "HbA1c (%)" if column == "hba1c" else column.replace("_", " ").capitalize()
        if column == "smoking_status":
            values[column] = st.selectbox(label, ["Never", "Former", "Current"])
        elif column in history:
            values[column] = int(st.checkbox(label))
        elif column in defaults:
            minimum = 0.1 if column == "screen_time_hours_per_day" else type(defaults[column])(0)
            values[column] = st.number_input(label, min_value=minimum, value=defaults[column])
    submitted = st.form_submit_button("Predict sample class")

if submitted:
    if values["systolic_bp"] < values["diastolic_bp"]:
        st.error("Systolic blood pressure must be at least as high as diastolic pressure.")
        st.stop()
    values["pulse_pressure"] = values["systolic_bp"] - values["diastolic_bp"]
    values["activity_to_screen_ratio"] = (
        values["physical_activity_minutes_per_week"] / (values["screen_time_hours_per_day"] * 7 * 60)
    )
    sample = pd.DataFrame([values], columns=columns)
    prediction = model.predict(sample)[0]
    result = "Diabetes-positive class" if prediction == 1 else "Diabetes-negative class"
    st.subheader(result)
    st.caption("Decision Tree output for a fictional sample profile.")
