"""CDS 4003 diabetes classification demo."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
GROUPS = (
    ("Profile", {
        "age": "Age", "bmi": "BMI", "waist_to_hip_ratio": "Waist-to-hip ratio",
        "smoking_status": "Smoking status", "alcohol_consumption_per_week": "Alcohol per week",
    }),
    ("Daily habits", {
        "physical_activity_minutes_per_week": "Activity (min/week)", "diet_score": "Diet score",
        "sleep_hours_per_day": "Sleep (hours/day)", "screen_time_hours_per_day": "Screen time (hours/day)",
    }),
    ("Measurements", {
        "systolic_bp": "Systolic BP", "diastolic_bp": "Diastolic BP", "heart_rate": "Heart rate",
        "glucose_fasting": "Fasting glucose", "glucose_postprandial": "Post-meal glucose",
    }),
    ("Lab & history", {
        "hba1c": "HbA1c (%)", "family_history_diabetes": "Diabetes family history",
        "hypertension_history": "Hypertension history", "cardiovascular_history": "Cardiovascular history",
    }),
)
SAMPLE_A = dict(
    age=50, bmi=27.0, waist_to_hip_ratio=.85, smoking_status="Never",
    alcohol_consumption_per_week=1, physical_activity_minutes_per_week=150,
    diet_score=6.0, sleep_hours_per_day=7.0, screen_time_hours_per_day=4.0,
    systolic_bp=120, diastolic_bp=80, heart_rate=72, glucose_fasting=100,
    glucose_postprandial=130, hba1c=5.5, family_history_diabetes=False,
    hypertension_history=False, cardiovascular_history=False,
)
SAMPLE_B = dict(
    SAMPLE_A, age=58, bmi=30.5, waist_to_hip_ratio=.89,
    alcohol_consumption_per_week=0, physical_activity_minutes_per_week=215,
    diet_score=5.7, sleep_hours_per_day=7.9, screen_time_hours_per_day=7.9,
    systolic_bp=134, diastolic_bp=78, heart_rate=68, glucose_fasting=136,
    glucose_postprandial=236, hba1c=8.18,
)
SCORES = pd.DataFrame(
    [(95.21, 95.72, 96.36, 96.04), (90.29, 92.57, 91.20, 91.88),
     (86.13, 87.58, 89.69, 88.62)],
    index=["Decision Tree", "KNN", "Logistic Regression"],
    columns=["Accuracy", "Precision", "Recall", "F1"],
)
IMPORTANCE = {
    "HbA1c": 71.6086, "Fasting glucose": 4.3538, "BMI": 2.2135,
    "Weekly physical activity": 1.9983, "Post-meal glucose": 1.9033,
    "Diet score": 1.8522, "Heart rate": 1.6838, "Pulse pressure": 1.6830,
    "Diastolic BP": 1.6542, "Activity-to-screen ratio": 1.6166,
}
STYLES = """
<style>
[data-testid="stAppViewContainer"] {background:#f3f7fc;}
.block-container {max-width:1700px;padding:3.75rem clamp(1rem,3vw,3rem) 1.5rem;}
.demo-banner {background:linear-gradient(115deg,#112844,#1c4e75);border-radius:18px;
 padding:clamp(1rem,2vw,1.65rem);}
.demo-banner h1 {color:white;font-size:clamp(1.5rem,3vw,2.35rem);line-height:1.2;margin:0;padding:0;}
.demo-banner p {color:#e3effb;line-height:1.5;margin:.4rem 0 0;}
[data-testid="stForm"] {background:white;border:1px solid #d6e3f0;border-radius:16px;
 padding:clamp(.85rem,1.5vw,1.4rem);}
[data-testid="stForm"] [data-testid="stVerticalBlock"] {gap:.65rem;}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] {
 display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:clamp(.75rem,1.6vw,1.75rem);
}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] > * {
 width:100% !important;min-width:0 !important;
}
.group-title {background:#eaf3fc;color:#194568;border-radius:8px;font-weight:700;
 padding:.55rem .75rem;margin:0 0 .65rem;line-height:1.35;}
[data-testid="stForm"] [data-testid="stWidgetLabel"] p,
[data-testid="stForm"] [data-testid="stCheckbox"] p {
 color:#243e58;white-space:normal;overflow-wrap:anywhere;line-height:1.4;
}
[data-testid="stFormSubmitButton"] button {background:#195e96;border-color:#195e96;color:white;}
.result-card {border:1px solid #d2dfed;background:#edf4fb;color:#23425f;
 border-radius:10px;padding:.7rem 1rem;font-weight:650;line-height:1.45;overflow-wrap:anywhere;}
.result-card.negative {background:#eaf7f0;border-color:#b7dfca;color:#155541;}
.result-card.positive {background:#fff2e8;border-color:#eec9ad;color:#7a4426;}
.result-card.error {background:#fff0f0;border-color:#efc1c1;color:#812f2f;}
[data-testid="stTabs"] [role="tablist"] {flex-wrap:wrap;row-gap:.25rem;}
.panel {color:#17333c;background:#fff;border:1px solid #d6e4e6;border-radius:16px;
 padding:clamp(1rem,2vw,1.65rem);overflow-wrap:anywhere;}
.panel.intro {border-left:5px solid #138074;background:#eaf6f3;}
.panel h2,.panel h3 {color:#123b42;padding:0;margin:0 0 .55rem;line-height:1.25;}
.panel p {margin:.35rem 0 0;line-height:1.55;}
.metric-strip {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,11rem),1fr));
 gap:.75rem;margin-top:1rem;}
.metric-strip div {border-top:1px solid #acd0c9;padding-top:.65rem;}
.metric-strip strong {display:block;font-size:1.7rem;color:#08695f;line-height:1.25;}
.bar-row {display:grid;grid-template-columns:minmax(0,1fr) auto;gap:.28rem .8rem;margin:.75rem 0;}
.bar-track {grid-column:1/-1;height:.52rem;background:#e4eeed;border-radius:8px;overflow:hidden;}
.bar-fill {background:#147d73;height:100%;border-radius:8px;}
.panel ol {padding-left:1.3rem;margin:.55rem 0 0;}
.panel li {margin:.6rem 0;}
@media (max-width:900px) {
 [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
  grid-template-columns:repeat(2,minmax(0,1fr));
 }
}
@media (max-width:575px) {
 [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
  grid-template-columns:minmax(0,1fr);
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
    metadata = json.loads((ROOT / "diabetes_model_metadata.json").read_text(encoding="utf-8"))
    return joblib.load(ROOT / "diabetes_model.joblib"), metadata["prepared_input_columns"]


def load_profile(profile):
    st.session_state.update(profile)
    st.session_state.pop("submitted_result", None)


def prepare_profile(profile):
    values = dict(profile)
    values["pulse_pressure"] = profile["systolic_bp"] - profile["diastolic_bp"]
    values["activity_to_screen_ratio"] = (
        profile["physical_activity_minutes_per_week"] / (profile["screen_time_hours_per_day"] * 7 * 60)
    )
    return values


def render_summary(values):
    with st.expander("Submitted inputs and calculated features"):
        st.markdown(
            f"**Pulse pressure** · {values['pulse_pressure']} mmHg  \n"
            f"**Activity-to-screen ratio** · {values['activity_to_screen_ratio']:.4f}"
        )
        st.caption("Pulse pressure is systolic minus diastolic pressure. The ratio divides weekly activity minutes by weekly screen minutes.")
        rows = []
        for heading, fields in GROUPS:
            for key, label in fields.items():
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
                st.markdown(f'<div class="group-title">{heading}</div>', unsafe_allow_html=True)
                for key, label in fields.items():
                    default = SAMPLE_A[key]
                    if key == "smoking_status":
                        st.selectbox(label, ["Never", "Former", "Current"], key=key)
                    elif isinstance(default, bool):
                        st.checkbox(label, key=key)
                    else:
                        minimum = .1 if key == "screen_time_hours_per_day" else type(default)(0)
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
                prediction = int(model.predict(pd.DataFrame([values], columns=columns))[0])
                st.session_state["submitted_result"] = prediction, values

    result = st.session_state.get("submitted_result")
    if error:
        style, message = "error", error
    elif result is None:
        style, message = "", "Select Predict sample class to see the result."
    elif result[0] == 1:
        style, message = "positive", "Prediction · Diabetes-positive class (Class 1)"
    else:
        style, message = "negative", "Prediction · Diabetes-negative class (Class 0)"

    result_panel.markdown(f'<div class="result-card {style}">{message}</div>', unsafe_allow_html=True)
    if result is not None:
        render_summary(result[1])


def bars(values):
    rows = []
    for label, value in values.items():
        rows.append(
            f'<div class="bar-row"><span>{label}</span><strong>{value:.2f}%</strong>'
            f'<div class="bar-track" aria-hidden="true">'
            f'<div class="bar-fill" style="width:{value}%"></div></div></div>'
        )
    return "".join(rows)


def panel(body, intro=False):
    style = "panel intro" if intro else "panel"
    st.markdown(f'<section class="{style}">{body}</section>', unsafe_allow_html=True)


def render_results():
    accuracy = SCORES["Accuracy"].to_dict()
    accuracy["Majority-class baseline"] = 60.22
    panel(
        "<h2>Python holdout results</h2>"
        "<p>The Decision Tree achieved the highest accuracy and F1 on the test set.</p>"
        '<div class="metric-strip">'
        "<div><strong>95.21%</strong>Decision Tree accuracy</div>"
        "<div><strong>96.04%</strong>Decision Tree F1</div>"
        "<div><strong>60.22%</strong>Majority-class accuracy</div></div>",
        intro=True,
    )
    panel("<h3>Accuracy by model</h3>" + bars(accuracy))
    st.caption("The majority-class baseline predicted Class 1 for every held-out record.")
    st.markdown("### Model scores")
    st.table(SCORES.apply(lambda column: column.map("{:.2f}%".format)))
    st.markdown("### Decision Tree confusion matrix")
    matrix = pd.DataFrame(
        [["17,339", "1,209"], ["1,023", "27,056"]],
        index=["Recorded Class 0", "Recorded Class 1"],
        columns=["Predicted Class 0", "Predicted Class 1"],
    )
    st.table(matrix)
    st.caption("The model missed 1,023 positive-labeled records and flagged 1,209 negative-labeled records.")
    panel(
        "<h3>Decision Tree tuning</h3><p>GridSearchCV tested six combinations of depth "
        "and minimum leaf size using three stratified folds. It selected unlimited depth "
        "and a minimum of one record per leaf. Validation F1 was 95.96%, and test accuracy stayed at 95.21%.</p>"
    )
    with st.expander("See the ten most important features"):
        panel("<h3>Decision Tree feature importance</h3>" + bars(IMPORTANCE))


def render_about():
    panel(
        "<h2>About the diabetes project</h2><p>This CDS 4003 project compared "
        "Decision Tree, Logistic Regression, and KNN on a synthetic dataset. The demo "
        "uses the Decision Tree, which led in accuracy in Python and Altair AI Studio.</p>",
        intro=True,
    )
    panel(
        "<h3>Project workflow</h3><ol>"
        "<li><strong>Clean the data.</strong> Filter records, fill missing values, and standardize category labels.</li>"
        "<li><strong>Calculate features.</strong> Generate pulse pressure, activity-to-screen ratio, and post-meal glucose change.</li>"
        "<li><strong>Train and evaluate.</strong> Compare the classifiers on held-out records and tune the Python Decision Tree.</li>"
        "<li><strong>Deploy the demo.</strong> Connect the GitHub repository to Streamlit Community Cloud.</li></ol>"
    )
    panel(
        "<h3>Limitations</h3><p>This educational prototype uses synthetic data and fictional profiles. "
        "Some Python training and test records matched, which may make the reported scores optimistic. "
        "The deployed model requires glucose and HbA1c readings.</p>"
    )
    st.markdown(
        "[Kaggle dataset](https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset) · "
        "[GitHub repository](https://github.com/H00532943-Afra/diabetes-decision-tree-demo)"
    )


def main():
    st.set_page_config(page_title="Diabetes Classification Demo", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)
    for tab, render in zip(
        st.tabs(["Predict", "Model Results", "About the Project"]),
        (render_predict, render_results, render_about),
    ):
        with tab:
            render()


if __name__ == "__main__":
    main()
