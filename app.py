import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent

GROUPS = {
    "Profile": {
        "age": "Age",
        "bmi": "BMI",
        "waist_to_hip_ratio": "Waist-to-hip ratio",
        "smoking_status": "Smoking status",
        "alcohol_consumption_per_week": "Alcohol per week",
    },
    "Daily habits": {
        "physical_activity_minutes_per_week": "Activity (min/week)",
        "diet_score": "Diet score",
        "sleep_hours_per_day": "Sleep (hours/day)",
        "screen_time_hours_per_day": "Screen time (hours/day)",
    },
    "Measurements": {
        "systolic_bp": "Systolic BP",
        "diastolic_bp": "Diastolic BP",
        "heart_rate": "Heart rate",
        "glucose_fasting": "Fasting glucose",
        "glucose_postprandial": "Post-meal glucose",
    },
    "Lab & history": {
        "hba1c": "HbA1c (%)",
        "family_history_diabetes": "Diabetes family history",
        "hypertension_history": "Hypertension history",
        "cardiovascular_history": "Cardiovascular history",
    },
}

SAMPLE_A = {
    "age": 50,
    "bmi": 27.0,
    "waist_to_hip_ratio": 0.85,
    "smoking_status": "Never",
    "alcohol_consumption_per_week": 1,
    "physical_activity_minutes_per_week": 150,
    "diet_score": 6.0,
    "sleep_hours_per_day": 7.0,
    "screen_time_hours_per_day": 4.0,
    "systolic_bp": 120,
    "diastolic_bp": 80,
    "heart_rate": 72,
    "glucose_fasting": 100,
    "glucose_postprandial": 130,
    "hba1c": 5.5,
    "family_history_diabetes": False,
    "hypertension_history": False,
    "cardiovascular_history": False,
}

SAMPLE_B = {
    **SAMPLE_A,
    "age": 58,
    "bmi": 30.5,
    "waist_to_hip_ratio": 0.89,
    "alcohol_consumption_per_week": 0,
    "physical_activity_minutes_per_week": 215,
    "diet_score": 5.7,
    "sleep_hours_per_day": 7.9,
    "screen_time_hours_per_day": 7.9,
    "systolic_bp": 134,
    "diastolic_bp": 78,
    "heart_rate": 68,
    "glucose_fasting": 136,
    "glucose_postprandial": 236,
    "hba1c": 8.18,
}

STYLES = """
<style>
[data-testid="stAppViewContainer"] {
    background: #f3f7fc;
    color: #152b43;
}
.block-container {
    max-width: 1260px;
    padding-top: 4.3rem;
    padding-bottom: 1rem;
}
.demo-banner {
    background: linear-gradient(115deg, #112844, #1c4e75);
    border-radius: 16px;
    padding: 1rem 1.4rem;
    color: #fff;
    margin-bottom: .45rem;
}
.demo-banner h1 {
    color: #fff;
    font-size: clamp(1.45rem, 3vw, 2rem);
    letter-spacing: -.03em;
    margin: 0;
    padding: 0;
}
.demo-banner p {
    color: #dceefe;
    margin: .25rem 0 0;
    font-size: .9rem;
}
[data-testid="stForm"] {
    background: #fff;
    border: 1px solid #d6e3f0;
    border-radius: 14px;
    padding: .85rem 1rem;
}
[data-testid="stForm"] [data-testid="stVerticalBlock"] {
    gap: .35rem;
}
[data-testid="stForm"] [data-testid="stWidgetLabel"] p,
[data-testid="stForm"] [data-testid="stCheckbox"] p {
    color: #243e58;
    font-size: .85rem;
}
.group-title {
    background: #eaf3fc;
    border-radius: 7px;
    color: #194568;
    font-size: .87rem;
    font-weight: 700;
    padding: .38rem .65rem;
}
[data-testid="stFormSubmitButton"] button {
    background: #195e96;
    border-color: #195e96;
    color: #fff;
    border-radius: 8px;
}
.result-card {
    border: 1px solid #d2dfed;
    background: #f4f8fd;
    border-radius: 8px;
    padding: .55rem .85rem;
    color: #23425f;
    font-weight: 600;
}
.result-card.negative {
    background: #eaf7f0;
    border-color: #b7dfca;
    color: #155541;
}
.result-card.positive {
    background: #fff2e8;
    border-color: #eec9ad;
    color: #7a4426;
}
.result-card.error {
    background: #fff0f0;
    border-color: #efc1c1;
    color: #812f2f;
}
</style>
"""


@st.cache_resource
def load_model():
    metadata = json.loads(
        (APP_DIR / "diabetes_model_metadata.json").read_text(encoding="utf-8")
    )
    model = joblib.load(APP_DIR / "diabetes_model.joblib")
    return model, metadata["prepared_input_columns"]


def load_profile(profile):
    st.session_state.update(profile)
    st.session_state.pop("prediction", None)


def predict_profile(profile, model, columns):
    values = dict(profile)
    values["pulse_pressure"] = values["systolic_bp"] - values["diastolic_bp"]
    weekly_screen_minutes = values["screen_time_hours_per_day"] * 7 * 60
    values["activity_to_screen_ratio"] = (
        values["physical_activity_minutes_per_week"] / weekly_screen_minutes
    )
    sample = pd.DataFrame([values], columns=columns)
    return int(model.predict(sample)[0])


def render_field(key, label):
    default = SAMPLE_A[key]
    if key == "smoking_status":
        st.selectbox(label, ["Never", "Former", "Current"], key=key)
    elif isinstance(default, bool):
        st.checkbox(label, key=key)
    else:
        minimum = 0.1 if key == "screen_time_hours_per_day" else type(default)(0)
        st.number_input(label, min_value=minimum, value=None, key=key)


def main():
    st.set_page_config(page_title="Diabetes Classification Demo", layout="wide")

    banner = (
        '<header class="demo-banner">'
        '<h1>Diabetes Classification Demo</h1>'
        '<p>Decision Tree · CDS 4003 student prototype · Use fictional profiles only.</p>'
        '</header>'
    )
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown(banner, unsafe_allow_html=True)

    try:
        model, columns = load_model()
    except FileNotFoundError:
        st.error("Place diabetes_model.joblib and diabetes_model_metadata.json beside app.py.")
        st.stop()

    if "age" not in st.session_state:
        load_profile(SAMPLE_A)

    sample_a, sample_b, _ = st.columns([1.3, 1.3, 5])
    sample_a.button("Load sample A", on_click=load_profile, args=(SAMPLE_A,))
    sample_b.button("Load sample B", on_click=load_profile, args=(SAMPLE_B,))

    with st.form("sample_profile"):
        for column, (heading, fields) in zip(st.columns(4), GROUPS.items()):
            with column:
                st.markdown(
                    f'<div class="group-title">{heading}</div>',
                    unsafe_allow_html=True,
                )
                for key, label in fields.items():
                    render_field(key, label)

        action, result_column = st.columns([1.5, 4.5])
        with action:
            submitted = st.form_submit_button("Predict sample class", type="primary")
        with result_column:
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
