"""Streamlit demo for the CDS 4003 Decision Tree project."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent

DATASET_URL = (
    "https://www.kaggle.com/datasets/"
    "mohankrishnathalla/diabetes-health-indicators-dataset"
)
REPOSITORY_URL = "https://github.com/H00532943-Afra/diabetes-decision-tree-demo"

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

HEADER = """
<style>
[data-testid="stAppViewContainer"] { background: #f3f7fc; }

.block-container {
    max-width: 1700px;
    padding: 3.75rem clamp(1rem, 3vw, 3rem) 1.5rem;
}

.demo-banner {
    background: linear-gradient(115deg, #112844, #1c4e75);
    border-radius: 18px;
    padding: clamp(1rem, 2vw, 1.65rem);
}

.demo-banner h1 {
    color: white;
    font-size: clamp(1.5rem, 3vw, 2.35rem);
    line-height: 1.2;
    margin: 0;
    padding: 0;
    overflow-wrap: anywhere;
}

.demo-banner p {
    color: #e3effb;
    line-height: 1.5;
    margin: .4rem 0 0;
}

[data-testid="stForm"] {
    background: white;
    border: 1px solid #d6e3f0;
    border-radius: 16px;
    padding: clamp(.85rem, 1.5vw, 1.4rem);
}

[data-testid="stForm"] [data-testid="stVerticalBlock"] {
    gap: .75rem;
}

.group-title {
    background: #eaf3fc;
    color: #194568;
    border-radius: 8px;
    margin: 0;
    padding: .55rem .75rem;
    font-weight: 700;
    line-height: 1.35;
    overflow-wrap: anywhere;
}

[data-testid="stForm"] [data-testid="stWidgetLabel"] p,
[data-testid="stForm"] [data-testid="stCheckbox"] p {
    color: #243e58;
    line-height: 1.4;
    white-space: normal;
    overflow-wrap: anywhere;
}

[data-testid="stFormSubmitButton"] button {
    background: #195e96;
    border-color: #195e96;
    color: white;
    border-radius: 8px;
}

[data-testid="stFormSubmitButton"] button p {
    white-space: normal;
    overflow-wrap: anywhere;
}

[data-testid="stForm"] [data-testid="stHorizontalBlock"] {
    gap: clamp(1rem, 2vw, 2rem);
}

[data-testid="stForm"] [data-testid="stHorizontalBlock"] > * {
    min-width: 0;
}

[data-testid="stTabs"] [role="tablist"] {
    flex-wrap: wrap;
    row-gap: .25rem;
}

[data-testid="stTabs"] [role="tab"] {
    white-space: normal;
    text-align: left;
}

.result-card {
    border: 1px solid #d2dfed;
    background: #edf4fb;
    color: #23425f;
    border-radius: 10px;
    padding: .7rem 1rem;
    font-weight: 650;
    line-height: 1.45;
    overflow-wrap: anywhere;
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

@media (max-width: 1000px) {
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    [data-testid="stForm"] [data-testid="stHorizontalBlock"] > * {
        width: 100% !important;
    }
}

@media (max-width: 575px) {
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        grid-template-columns: minmax(0, 1fr);
    }
}
</style>

<header class="demo-banner">
<h1>Diabetes Classification Demo</h1>
<p>Decision Tree · CDS 4003 student project · Use fictional profiles only.</p>
</header>
"""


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


def render_summary(values):
    with st.expander("Submitted inputs and calculated features"):
        st.markdown(
            f"**Pulse pressure** · {values['pulse_pressure']} mmHg  \n"
            f"**Activity-to-screen ratio** · {values['activity_to_screen_ratio']:.4f}"
        )
        st.caption(
            "Pulse pressure is systolic minus diastolic pressure. "
            "The ratio divides weekly activity minutes by weekly screen minutes."
        )

        rows = []
        for heading, fields in GROUPS:
            for key, label in fields:
                value = values[key]
                if isinstance(value, bool):
                    value = "Yes" if value else "No"
                rows.append((heading, label, str(value)))

        st.table(pd.DataFrame(rows, columns=["Group", "Input", "Submitted value"]))


def render_predict():
    if "age" not in st.session_state:
        load_profile(SAMPLE_A)

    left, right, _ = st.columns([1, 1, 3])
    left.button("Load sample A", on_click=load_profile, args=(SAMPLE_A,))
    right.button("Load sample B", on_click=load_profile, args=(SAMPLE_B,))

    with st.form("sample_profile"):
        for column, (heading, fields) in zip(st.columns(4), GROUPS):
            with column:
                st.markdown(
                    f'<div class="group-title">{heading}</div>',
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

        submitted = st.form_submit_button("Predict sample class", type="primary")
        result_panel = st.empty()

    error = None
    if submitted:
        st.session_state.pop("submitted_result", None)
        profile = {key: st.session_state[key] for key in SAMPLE_A}

        if any(value is None for value in profile.values()):
            error = "Complete all fields before predicting."
        elif profile["systolic_bp"] < profile["diastolic_bp"]:
            error = "Systolic BP must be at least as high as diastolic BP."
        else:
            try:
                model, columns = load_model()
            except FileNotFoundError:
                error = "Place both model export files beside app.py."
            else:
                values = prepare_profile(profile)
                row = pd.DataFrame([values], columns=columns)
                prediction = int(model.predict(row)[0])
                st.session_state["submitted_result"] = (prediction, values)

    result = st.session_state.get("submitted_result")
    if error:
        style, message = "error", error
    elif result is None:
        style, message = "", "Select Predict sample class to see the result."
    elif result[0] == 1:
        style, message = "positive", "Prediction · Diabetes-positive class (Class 1)"
    else:
        style, message = "negative", "Prediction · Diabetes-negative class (Class 0)"

    result_panel.markdown(
        f'<div class="result-card {style}">{message}</div>',
        unsafe_allow_html=True,
    )

    if result is not None:
        render_summary(result[1])


def render_results():
    st.subheader("Python model comparison")
    st.markdown(
        "**Decision Tree accuracy** · 95.21%  \n"
        "**Majority-class baseline** · 60.22%  \n"
        "**Accuracy gain** · 34.99 percentage points"
    )
    st.caption(
        "The baseline predicted Class 1 for every held-out record because "
        "Class 1 was the most common training label."
    )
    st.table(MODEL_RESULTS.apply(lambda column: column.map("{:.2f}%".format)))

    accuracy = MODEL_RESULTS[["Accuracy"]].copy()
    accuracy.loc["Majority-class baseline", "Accuracy"] = 60.22
    st.markdown("**Holdout accuracy (%)**")
    st.bar_chart(accuracy)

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

    st.subheader("Decision Tree tuning")
    st.write(
        "GridSearchCV compared six combinations of maximum depth and minimum "
        "leaf size using three stratified folds within the training set. "
        "It selected unlimited depth and a minimum leaf size of one record. "
        "Validation F1 was 95.96%, and holdout accuracy stayed at 95.21%."
    )

    st.subheader("Decision Tree feature importance")
    st.caption("The ten highest feature importance values for the fitted tree.")
    for label, importance in FEATURE_IMPORTANCE.items():
        st.markdown(f"**{label}** · {importance:.2f}%")
        st.progress(float(importance) / 100)


def render_about():
    st.subheader("Project purpose")
    st.write(
        "This CDS 4003 project compared three classifiers for predicting the "
        "recorded diabetes label in a synthetic dataset. The demo uses the "
        "Decision Tree, which achieved the highest accuracy in Python and "
        "Altair AI Studio."
    )

    st.subheader("Project workflow")
    st.markdown(
        "1. **Clean the data.** Filter records, fill missing values, and standardize labels.\n"
        "2. **Calculate new features.** Create pulse pressure, the activity-to-screen ratio, "
        "and post-meal glucose change.\n"
        "3. **Train and evaluate.** Compare Decision Tree, Logistic Regression, and KNN "
        "on held-out records and tune the Python Decision Tree.\n"
        "4. **Deploy.** Connect the GitHub repository to Streamlit Community Cloud."
    )

    st.subheader("Limitations")
    st.write(
        "The app is an educational prototype trained on synthetic data. Some records "
        "matched across the Python training and test sets, which may make the reported "
        "scores optimistic. The model requires glucose and HbA1c readings."
    )

    st.subheader("Project links")
    st.markdown(f"[Kaggle dataset]({DATASET_URL})  \n[GitHub repository]({REPOSITORY_URL})")


def main():
    st.set_page_config(page_title="Diabetes Classification Demo", layout="wide")
    st.markdown(HEADER, unsafe_allow_html=True)

    predict_tab, results_tab, about_tab = st.tabs(
        ["Predict", "Model Results", "About the Project"]
    )
    with predict_tab:
        render_predict()
    with results_tab:
        render_results()
    with about_tab:
        render_about()


if __name__ == "__main__":
    main()
