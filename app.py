"""Compact Streamlit demo for the CDS 4003 Decision Tree project."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
GROUPS = (
    ("Profile", (
        ("age", "Age"), ("bmi", "BMI"), ("waist_to_hip_ratio", "Waist-to-hip ratio"),
        ("smoking_status", "Smoking status"), ("alcohol_consumption_per_week", "Alcohol / week"),
    )),
    ("Daily habits", (
        ("physical_activity_minutes_per_week", "Activity (min/week)"), ("diet_score", "Diet score"),
        ("sleep_hours_per_day", "Sleep (hours/day)"), ("screen_time_hours_per_day", "Screen time (hours/day)"),
    )),
    ("Measurements", (
        ("systolic_bp", "Systolic BP"), ("diastolic_bp", "Diastolic BP"), ("heart_rate", "Heart rate"),
        ("glucose_fasting", "Fasting glucose"), ("glucose_postprandial", "Post-meal glucose"),
    )),
    ("Lab & history", (
        ("hba1c", "HbA1c (%)"), ("family_history_diabetes", "Diabetes family history"),
        ("hypertension_history", "Hypertension history"), ("cardiovascular_history", "Cardiovascular history"),
    )),
)
SAMPLE_A = {
    "age": 50, "bmi": 27.0, "waist_to_hip_ratio": 0.85,
    "smoking_status": "Never", "alcohol_consumption_per_week": 1,
    "physical_activity_minutes_per_week": 150, "diet_score": 6.0,
    "sleep_hours_per_day": 7.0, "screen_time_hours_per_day": 4.0,
    "systolic_bp": 120, "diastolic_bp": 80, "heart_rate": 72,
    "glucose_fasting": 100, "glucose_postprandial": 130, "hba1c": 5.5,
    "family_history_diabetes": False, "hypertension_history": False,
    "cardiovascular_history": False,
}
SAMPLE_B = {
    **SAMPLE_A, "age": 58, "bmi": 30.5, "waist_to_hip_ratio": 0.89,
    "alcohol_consumption_per_week": 0, "physical_activity_minutes_per_week": 215,
    "diet_score": 5.7, "sleep_hours_per_day": 7.9, "screen_time_hours_per_day": 7.9,
    "systolic_bp": 134, "diastolic_bp": 78, "heart_rate": 68,
    "glucose_fasting": 136, "glucose_postprandial": 236, "hba1c": 8.18,
}


@st.cache_resource
def load_model():
    metadata = json.loads((PROJECT_DIR / "diabetes_model_metadata.json").read_text())
    return joblib.load(PROJECT_DIR / "diabetes_model.joblib"), metadata["prepared_input_columns"]


def load_profile(profile):
    st.session_state.update(profile)
    st.session_state.pop("prediction", None)


def predict_profile(profile, model, columns):
    values = dict(profile)
    values["pulse_pressure"] = values["systolic_bp"] - values["diastolic_bp"]
    values["activity_to_screen_ratio"] = (
        values["physical_activity_minutes_per_week"] / (values["screen_time_hours_per_day"] * 7 * 60)
    )
    return int(model.predict(pd.DataFrame([values], columns=columns))[0])


def main():
    st.set_page_config(page_title="Diabetes Classification Demo", layout="wide")
    st.markdown(
        """
<style>
[data-testid="stAppViewContainer"] {background: #f3f7fc;}
.block-container {max-width: 1580px; padding: 4.5rem clamp(1rem, 3vw, 3rem) 1.5rem;}
.demo-banner {
    background: linear-gradient(115deg, #112844, #1c4e75);
    border-radius: 16px; padding: 1.1rem 1.4rem; margin-bottom: .45rem;
}
.demo-banner h1 {color: white; font-size: clamp(1.45rem, 3vw, 2rem); padding: 0; margin: 0;}
.demo-banner p {color: #dceefe; margin: .35rem 0 0;}
[data-testid="stForm"] {
    background: white; border: 1px solid #d6e3f0;
    border-radius: 14px; padding: 1.2rem 1.4rem;
}
[data-testid="stForm"] [data-testid="stVerticalBlock"] {gap: .55rem;}
.group-title {
    background: #eaf3fc; color: #194568; border-radius: 8px;
    font-weight: 700; padding: .45rem .65rem; margin-bottom: .8rem;
}
[data-testid="stForm"] [data-testid="stWidgetLabel"] p,
[data-testid="stForm"] [data-testid="stCheckbox"] p {color: #243e58;}
[data-testid="stFormSubmitButton"] button {
    background: #195e96; border-color: #195e96; color: white; border-radius: 8px;
}
.result-card {
    border: 1px solid #d2dfed; background: #f4f8fd; color: #23425f;
    border-radius: 8px; padding: .55rem .85rem; font-weight: 600;
}
.result-card.negative {background: #eaf7f0; border-color: #b7dfca; color: #155541;}
.result-card.positive {background: #fff2e8; border-color: #eec9ad; color: #7a4426;}
.result-card.error {background: #fff0f0; border-color: #efc1c1; color: #812f2f;}
</style>
<header class="demo-banner">
<h1>Diabetes Classification Demo</h1>
<p>Decision Tree · CDS 4003 student prototype · Use fictional profiles only.</p>
</header>
        """,
        unsafe_allow_html=True,
    )
    try:
        model, columns = load_model()
    except FileNotFoundError:
        st.error("Place both model export files beside app.py.")
        st.stop()

    if "age" not in st.session_state:
        load_profile(SAMPLE_A)
    left, right, _ = st.columns([1, 1, 2], gap="medium")
    left.button("Load sample A", on_click=load_profile, args=(SAMPLE_A,))
    right.button("Load sample B", on_click=load_profile, args=(SAMPLE_B,))

    with st.form("sample_profile"):
        for group, (heading, fields) in zip(st.columns(4, gap="medium"), GROUPS):
            with group:
                st.markdown(f'<div class="group-title">{heading}</div>', unsafe_allow_html=True)
                for key, label in fields:
                    default = SAMPLE_A[key]
                    if key == "smoking_status":
                        st.selectbox(label, ["Never", "Former", "Current"], key=key)
                    elif isinstance(default, bool):
                        st.checkbox(label, key=key)
                    else:
                        minimum = 0.1 if key == "screen_time_hours_per_day" else type(default)(0)
                        st.number_input(label, min_value=minimum, value=None, key=key)
        action, result = st.columns([1.5, 4.5], gap="small")
        with action:
            submitted = st.form_submit_button("Predict sample class", type="primary")
        with result:
            result_panel = st.empty()

    error = None
    if submitted:
        st.session_state.pop("prediction", None)
        profile = {key: st.session_state[key] for key in SAMPLE_A}
        if any(value is None for value in profile.values()):
            error = "Complete all fields before predicting."
        elif profile["systolic_bp"] < profile["diastolic_bp"]:
            error = "Systolic BP must be at least as high as diastolic BP."
        else:
            st.session_state["prediction"] = predict_profile(profile, model, columns)

    prediction = st.session_state.get("prediction")
    if error:
        style, message = "error", error
    elif prediction == 1:
        style, message = "positive", "Prediction · Diabetes-positive class"
    elif prediction == 0:
        style, message = "negative", "Prediction · Diabetes-negative class"
    else:
        style, message = "", "Select Predict sample class to see the result."

    result_panel.markdown(
        f'<div class="result-card {style}">{message}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()


