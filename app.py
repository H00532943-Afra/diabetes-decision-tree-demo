"""CDS 4003 Diabetes Classification Demo."""

import json
from pathlib import Path
from textwrap import dedent

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_URL = (
    "https://www.kaggle.com/datasets/"
    "mohankrishnathalla/diabetes-health-indicators-dataset"
)
REPOSITORY_URL = (
    "https://github.com/H00532943-Afra/diabetes-decision-tree-demo"
)

GROUPS = (
    ("Profile", (
        ("age", "Age"),
        ("bmi", "BMI"),
        ("waist_to_hip_ratio", "Waist-to-hip ratio"),
        ("smoking_status", "Smoking status"),
        ("alcohol_consumption_per_week", "Alcohol per week"),
    )),
    ("Daily habits", (
        ("physical_activity_minutes_per_week", "Activity (min/week)"),
        ("diet_score", "Diet score"),
        ("sleep_hours_per_day", "Sleep (hours/day)"),
        ("screen_time_hours_per_day", "Screen time (hours/day)"),
    )),
    ("Measurements", (
        ("systolic_bp", "Systolic BP"),
        ("diastolic_bp", "Diastolic BP"),
        ("heart_rate", "Heart rate"),
        ("glucose_fasting", "Fasting glucose"),
        ("glucose_postprandial", "Post-meal glucose"),
    )),
    ("Lab & history", (
        ("hba1c", "HbA1c (%)"),
        ("family_history_diabetes", "Diabetes family history"),
        ("hypertension_history", "Hypertension history"),
        ("cardiovascular_history", "Cardiovascular history"),
    )),
)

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

MODEL_RESULTS = pd.DataFrame(
    [
        ("Decision Tree", 95.21, 95.72, 96.36, 96.04),
        ("KNN", 90.29, 92.57, 91.20, 91.88),
        ("Logistic Regression", 86.13, 87.58, 89.69, 88.62),
    ],
    columns=["Model", "Accuracy", "Precision", "Recall", "F1"],
).set_index("Model")

FEATURE_IMPORTANCE = pd.Series(
    {
        "HbA1c": 71.6086,
        "Fasting glucose": 4.3538,
        "BMI": 2.2135,
        "Weekly physical activity": 1.9983,
        "Post-meal glucose": 1.9033,
        "Diet score": 1.8522,
        "Heart rate": 1.6838,
        "Pulse pressure": 1.6830,
        "Diastolic BP": 1.6542,
        "Activity-to-screen ratio": 1.6166,
    },
    name="Feature importance (%)",
)


@st.cache_resource
def load_model():
    metadata_path = PROJECT_DIR / "diabetes_model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = joblib.load(PROJECT_DIR / "diabetes_model.joblib")
    return model, metadata["prepared_input_columns"]


def load_profile(profile):
    st.session_state.update(profile)
    st.session_state.pop("submitted_result", None)


def prepare_profile(profile):
    values = dict(profile)
    values["pulse_pressure"] = profile["systolic_bp"] - profile["diastolic_bp"]

    weekly_screen_minutes = profile["screen_time_hours_per_day"] * 7 * 60
    values["activity_to_screen_ratio"] = (
        profile["physical_activity_minutes_per_week"] / weekly_screen_minutes
    )
    return values


def render_header():
    st.markdown(
        dedent("""
            <style>
            .block-container {
                max-width: 1720px;
                padding: 2.5rem clamp(1rem, 3vw, 3rem) 1rem;
            }
            .demo-banner {
                background: linear-gradient(115deg, #112942, #195479);
                border-radius: 18px;
                padding: 1rem 1.4rem;
            }
            .demo-banner h1 {
                color: #fff;
                font-size: clamp(1.6rem, 3vw, 2.45rem);
                margin: 0;
                padding: 0;
            }
            .demo-banner p {
                color: #deedf8;
                margin: .3rem 0 0;
            }
            .form-heading {
                background: #e8f2fb;
                color: #163e5b;
                border-radius: 8px;
                padding: .5rem .7rem;
                font-weight: 700;
            }
            [data-testid="stForm"] [data-testid="stVerticalBlock"] {
                gap: .7rem;
            }
            </style>
            <div class="demo-banner">
                <h1>Diabetes Classification Demo</h1>
                <p>Decision Tree · CDS 4003 student project · Use fictional profiles only.</p>
            </div>
        """).strip(),
        unsafe_allow_html=True,
    )


def render_predict():
    if "age" not in st.session_state:
        load_profile(SAMPLE_A)

    sample_a, sample_b, _ = st.columns([1, 1, 5])
    sample_a.button("Load sample A", on_click=load_profile, args=(SAMPLE_A,))
    sample_b.button("Load sample B", on_click=load_profile, args=(SAMPLE_B,))

    with st.form("sample_profile"):
        for column, (heading, fields) in zip(st.columns(4), GROUPS):
            with column:
                st.markdown(
                    f'<div class="form-heading">{heading}</div>',
                    unsafe_allow_html=True,
                )
                for key, label in fields:
                    default = SAMPLE_A[key]
                    if key == "smoking_status":
                        st.selectbox(label, ["Never", "Former", "Current"], key=key)
                    elif isinstance(default, bool):
                        st.checkbox(label, key=key)
                    else:
                        minimum = (
                            0.1 if key == "screen_time_hours_per_day"
                            else type(default)(0)
                        )
                        st.number_input(label, min_value=minimum, value=None, key=key)

        action, result = st.columns([1, 3])
        with action:
            submitted = st.form_submit_button("Predict sample class", type="primary")
        with result:
            result_message = st.empty()

    if submitted:
        st.session_state.pop("submitted_result", None)
        profile = {key: st.session_state[key] for key in SAMPLE_A}
        if any(value is None for value in profile.values()):
            result_message.error("Complete all fields before predicting.")
            return
        if profile["systolic_bp"] < profile["diastolic_bp"]:
            result_message.error("Systolic BP must be at least as high as diastolic BP.")
            return

        try:
            model, columns = load_model()
        except FileNotFoundError:
            result_message.error("Place both model export files beside app.py.")
            return

        values = prepare_profile(profile)
        row = pd.DataFrame([values], columns=columns)
        prediction = int(model.predict(row)[0])
        st.session_state["submitted_result"] = (prediction, values)

    submitted_result = st.session_state.get("submitted_result")
    if submitted_result is None:
        result_message.info("Select Predict sample class to see the result.")
        return

    prediction, values = submitted_result
    if prediction == 1:
        result_message.warning("**Prediction · Diabetes-positive class (Class 1)**")
    else:
        result_message.success("**Prediction · Diabetes-negative class (Class 0)**")

    with st.expander("See submitted inputs and calculated features"):
        pressure, ratio = st.columns(2)
        pressure.metric("Pulse pressure", f"{values['pulse_pressure']} mmHg")
        ratio.metric("Activity-to-screen ratio", f"{values['activity_to_screen_ratio']:.4f}")
        st.caption(
            "Pulse pressure is systolic minus diastolic pressure. "
            "The ratio is weekly activity minutes divided by weekly screen minutes."
        )

        for column, (heading, fields) in zip(st.columns(4), GROUPS):
            with column:
                st.markdown(f"**{heading}**")
                for key, label in fields:
                    value = values[key]
                    if isinstance(value, bool):
                        value = "Yes" if value else "No"
                    st.write(f"{label} · {value}")


def render_results():
    st.subheader("Python model comparison")

    tree, baseline, difference = st.columns(3)
    tree.metric("Decision Tree test accuracy", "95.21%")
    baseline.metric("Majority-class test accuracy", "60.22%")
    difference.metric("Accuracy gain over baseline", "34.99 pts")

    st.caption(
        "The baseline predicted Class 1 for every test record because Class 1 "
        "was the most common label in the training set."
    )
    st.table(MODEL_RESULTS.apply(lambda column: column.map("{:.2f}%".format)))

    comparison = MODEL_RESULTS[["Accuracy"]].copy()
    comparison.loc["Majority-class baseline", "Accuracy"] = 60.22
    st.markdown("**Holdout accuracy (%)**")
    st.bar_chart(comparison)

    matrix_column, tuning_column = st.columns(2)
    with matrix_column:
        st.subheader("Decision Tree confusion matrix")
        matrix = pd.DataFrame(
            [[17339, 1209], [1023, 27056]],
            index=["Recorded Class 0", "Recorded Class 1"],
            columns=["Predicted Class 0", "Predicted Class 1"],
        )
        st.table(matrix.apply(lambda column: column.map("{:,}".format)))
        st.caption(
            "The tree missed 1,023 positive-labeled records and incorrectly "
            "flagged 1,209 negative-labeled records."
        )

    with tuning_column:
        st.subheader("Decision Tree tuning")
        st.write(
            "GridSearchCV used three stratified folds within the training set "
            "to compare six combinations of maximum depth and minimum leaf size."
        )
        st.write(
            "The selected settings were unlimited depth and one record minimum "
            "per leaf. The validation F1 was 95.96%. Holdout accuracy stayed "
            "at 95.21%."
        )

    st.subheader("Decision Tree feature importance")
    st.bar_chart(FEATURE_IMPORTANCE.to_frame())
    st.caption(
        "The chart shows the ten highest overall feature importance values. "
        "HbA1c contributed most to the fitted tree’s splits. The values "
        "summarize the fitted model across profiles."
    )


def render_about():
    st.subheader("Project purpose")
    st.write(
        "This CDS 4003 project compared three classifiers for predicting the "
        "recorded binary diabetes label in a synthetic dataset. The deployed "
        "demo uses the Decision Tree, which achieved the highest accuracy "
        "in both Python and Altair AI Studio."
    )

    st.subheader("Project workflow")
    steps = pd.DataFrame(
        [
            ("Data cleaning", "Filtered records, filled missing values, and standardized labels."),
            ("Feature engineering", "Calculated pulse pressure, activity-to-screen ratio, and post-meal glucose change."),
            ("Model development", "Trained Decision Tree, Logistic Regression, and KNN."),
            ("Evaluation", "Compared holdout performance and tuned the Python Decision Tree."),
            ("Deployment", "Connected the GitHub repository to Streamlit Community Cloud."),
        ],
        columns=["Step", "What we did"],
    ).set_index("Step")
    st.table(steps)

    st.subheader("Limitations")
    st.write(
        "The dataset is synthetic, and the app is an educational prototype "
        "for fictional profiles. Some records matched across the Python "
        "training and test sets, which may make the reported scores optimistic. "
        "The model also requires glucose and HbA1c readings."
    )

    st.subheader("Project links")
    st.markdown(f"[Kaggle dataset]({DATASET_URL}) · [GitHub repository]({REPOSITORY_URL})")


def main():
    st.set_page_config(page_title="Diabetes Classification Demo", layout="wide")
    render_header()

    predict, results, about = st.tabs(
        ["Predict", "Model Results", "About the Project"]
    )
    with predict:
        render_predict()
    with results:
        render_results()
    with about:
        render_about()


if __name__ == "__main__":
    main()
