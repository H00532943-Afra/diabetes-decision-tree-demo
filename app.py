"""Diabetes Classification Demo for CDS 4003."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATASET_URL = (
    "https://www.kaggle.com/datasets/"
    "mohankrishnathalla/diabetes-health-indicators-dataset"
)
REPO_URL = "https://github.com/H00532943-Afra/diabetes-decision-tree-demo"

GROUPS = (
    ("Profile", {
        "age": "Age",
        "bmi": "BMI",
        "waist_to_hip_ratio": "Waist-to-hip ratio",
        "smoking_status": "Smoking status",
        "alcohol_consumption_per_week": "Alcohol per week",
    }),
    ("Daily habits", {
        "physical_activity_minutes_per_week": "Activity (min/week)",
        "diet_score": "Diet score",
        "sleep_hours_per_day": "Sleep (hours/day)",
        "screen_time_hours_per_day": "Screen time (hours/day)",
    }),
    ("Measurements", {
        "systolic_bp": "Systolic BP",
        "diastolic_bp": "Diastolic BP",
        "heart_rate": "Heart rate",
        "glucose_fasting": "Fasting glucose",
        "glucose_postprandial": "Post-meal glucose",
    }),
    ("Lab & history", {
        "hba1c": "HbA1c (%)",
        "family_history_diabetes": "Diabetes family history",
        "hypertension_history": "Hypertension history",
        "cardiovascular_history": "Cardiovascular history",
    }),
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

METRICS = ("Accuracy", "Precision", "Recall", "F1")
SCORES = (
    ("Decision Tree", (95.21, 95.72, 96.36, 96.04)),
    ("KNN", (90.29, 92.57, 91.20, 91.88)),
    ("Logistic Regression", (86.13, 87.58, 89.69, 88.62)),
)

OUTCOMES = {
    "True negative": 17_339,
    "True positive": 27_056,
    "False positive": 1_209,
    "False negative": 1_023,
}

FEATURE_IMPORTANCE = (
    ("HbA1c", 71.6086),
    ("Fasting glucose", 4.3538),
    ("BMI", 2.2135),
    ("Weekly physical activity", 1.9983),
    ("Post-meal glucose", 1.9033),
    ("Diet score", 1.8522),
    ("Heart rate", 1.6838),
    ("Pulse pressure", 1.6830),
    ("Diastolic BP", 1.6542),
    ("Activity-to-screen ratio", 1.6166),
)

STYLES = """
<style>
[data-testid="stAppViewContainer"] {
    background: #f3f7fc;
}
.block-container {
    max-width: 1700px;
    padding: 4.25rem clamp(1rem, 3vw, 3rem) 2rem;
    container-type: inline-size;
}
.demo-banner {
    background: linear-gradient(115deg, #112844, #1c4e75);
    border-radius: 18px;
    padding: clamp(1rem, 2vw, 1.65rem);
    margin-bottom: .85rem;
}
.demo-banner h1 {
    color: #fff;
    font-size: clamp(1.5rem, 3vw, 2.35rem);
    line-height: 1.2;
    margin: 0;
    padding: 0;
}
.demo-banner p {
    color: #e3effb;
    line-height: 1.5;
    margin: .45rem 0 0;
}
[data-testid="stForm"] {
    background: #fff;
    border: 1px solid #d6e3f0;
    border-radius: 16px;
    padding: clamp(.85rem, 1.5vw, 1.4rem);
}
[data-testid="stForm"] [data-testid="stVerticalBlock"] {
    gap: .65rem;
}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: clamp(.85rem, 1.6vw, 1.75rem);
}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] > * {
    min-width: 0 !important;
    width: 100% !important;
}
.group-heading {
    padding-bottom: .85rem;
}
.group-title {
    background: #eaf3fc;
    color: #194568;
    font-weight: 700;
    border-radius: 8px;
    padding: .55rem .75rem;
    line-height: 1.35;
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
    color: #fff;
    border-radius: 8px;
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
.project-page {
    max-width: 1160px;
    margin: .85rem auto 1.75rem;
    color: #26334b;
    display: grid;
    gap: 1.65rem;
    overflow-wrap: anywhere;
}
.project-page h2,
.project-page h3,
.project-page h4 {
    color: #24314c;
    padding: 0;
    margin: 0;
    line-height: 1.25;
}
.project-page h2 {font-size: clamp(1.55rem, 3vw, 2.15rem);}
.project-page h3 {font-size: 1.2rem;}
.project-page h4 {font-size: 1rem;}
.project-page p {
    color: #4b5971;
    margin: .6rem 0 0;
    line-height: 1.6;
}
.page-intro {
    border-bottom: 1px solid #cbd6e8;
    padding: .45rem 0 1.25rem;
}
.score-grid,
.detail-grid,
.workflow-grid {
    display: grid;
    gap: 1.1rem;
}
.score-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
}
.detail-grid,
.workflow-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
}
.score-card,
.detail-card,
.workflow-card {
    min-width: 0;
    background: #fff;
    border: 1px solid #dce3f0;
    border-radius: 14px;
    padding: clamp(1rem, 2vw, 1.35rem);
}
.score-card.selected {
    border-top: 4px solid #5946a0;
    background: #f7f4ff;
}
.score-card dl {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: .85rem;
    margin: .95rem 0 0;
}
.score-card dt {
    color: #4b5971;
    font-size: .9rem;
}
.score-card dd {
    color: #3d316c;
    font-size: clamp(1.05rem, 2vw, 1.42rem);
    font-weight: 700;
    margin: .15rem 0 0;
    font-variant-numeric: tabular-nums;
}
.section-title {
    margin-bottom: .9rem !important;
}
.matrix {
    width: 100%;
    border-collapse: separate;
    border-spacing: .3rem;
    table-layout: fixed;
    margin: .75rem 0 .35rem;
}
.matrix th,
.matrix td {
    padding: .45rem .25rem;
    text-align: center;
    line-height: 1.35;
    font-size: .88rem;
}
.matrix td {
    background: #f7edf0;
    color: #753d4e;
    border-radius: 6px;
    font-weight: 700;
}
.matrix td.correct {
    background: #eeebfa;
    color: #483480;
}
.importance-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: .35rem .75rem;
    margin-top: .8rem;
}
.importance-row progress {
    grid-column: 1 / -1;
    width: 100%;
    height: .55rem;
    accent-color: #6955b1;
}
.project-links {
    display: flex;
    flex-wrap: wrap;
    gap: .75rem;
}
.project-links a {
    display: inline-block;
    padding: .55rem .9rem;
    border: 1px solid #cfc5ee;
    border-radius: 8px;
    color: #473384;
    background: #f7f3ff;
    font-weight: 600;
}
@container (max-width: 860px) {
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
@container (max-width: 680px) {
    .score-grid, .detail-grid, .workflow-grid {
        grid-template-columns: minmax(0, 1fr);
    }
}
@container (max-width: 480px) {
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
    metadata = json.loads(
        (ROOT / "diabetes_model_metadata.json").read_text(encoding="utf-8")
    )
    model = joblib.load(ROOT / "diabetes_model.joblib")
    return model, metadata["prepared_input_columns"]


def load_profile(profile):
    st.session_state["saved_profile"] = dict(profile)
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
            for key, label in fields.items():
                value = values[key]
                if isinstance(value, bool):
                    value = "Yes" if value else "No"
                rows.append((heading, label, str(value)))

        st.table(pd.DataFrame(rows, columns=["Group", "Input", "Submitted value"]))


def render_predict():
    saved_profile = st.session_state.get("saved_profile", SAMPLE_A)
    for key, value in saved_profile.items():
        if key not in st.session_state:
            st.session_state[key] = value

    left, right, _ = st.columns([1, 1, 3])
    left.button("Load sample A", on_click=load_profile, args=(SAMPLE_A,))
    right.button("Load sample B", on_click=load_profile, args=(SAMPLE_B,))

    with st.form("sample_profile"):
        for column, (heading, fields) in zip(st.columns(4), GROUPS):
            with column:
                st.markdown(
                    f'<div class="group-heading">'
                    f'<div class="group-title">{heading}</div></div>',
                    unsafe_allow_html=True,
                )
                for key, label in fields.items():
                    default = SAMPLE_A[key]
                    if key == "smoking_status":
                        st.selectbox(label, ["Never", "Former", "Current"], key=key)
                    elif isinstance(default, bool):
                        st.checkbox(label, key=key)
                    else:
                        minimum = 0.1 if key == "screen_time_hours_per_day" else type(default)(0)
                        st.number_input(label, min_value=minimum, value=None, key=key)

        submitted = st.form_submit_button("Predict sample class", type="primary")
        result_panel = st.empty()

    error = None
    if submitted:
        st.session_state.pop("submitted_result", None)
        profile = {key: st.session_state[key] for key in SAMPLE_A}
        st.session_state["saved_profile"] = profile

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
        f'<div class="result-card {style}" role="status">{message}</div>',
        unsafe_allow_html=True,
    )
    if result is not None:
        render_summary(result[1])


def render_results():
    score_cards = []
    for model, scores in SCORES:
        style = "score-card selected" if model == "Decision Tree" else "score-card"
        metrics = "".join(
            f"<div><dt>{name}</dt><dd>{value:.2f}%</dd></div>"
            for name, value in zip(METRICS, scores)
        )
        score_cards.append(
            f'<article class="{style}"><h3>{model}</h3><dl>{metrics}</dl></article>'
        )
    cards = "".join(score_cards)

    tn = OUTCOMES["True negative"]
    tp = OUTCOMES["True positive"]
    fp = OUTCOMES["False positive"]
    fn = OUTCOMES["False negative"]

    st.markdown(
        '<div class="project-page">'
        '<section class="page-intro">'
        '<h2>Python test results</h2>'
        '<p>Decision Tree led the three models on accuracy, precision, recall, and F1.</p>'
        '</section>'
        f'<section class="score-grid">{cards}</section>'
        '<section class="detail-grid">'
        '<article class="detail-card">'
        '<h3>Decision Tree confusion matrix</h3>'
        '<table class="matrix" aria-label="Decision Tree confusion matrix">'
        '<thead><tr><th scope="col">Recorded class</th>'
        '<th scope="col">Predicted 0</th><th scope="col">Predicted 1</th></tr></thead>'
        '<tbody><tr><th scope="row">Class 0</th>'
        f'<td class="correct">{tn:,}</td><td>{fp:,}</td></tr>'
        '<tr><th scope="row">Class 1</th>'
        f'<td>{fn:,}</td><td class="correct">{tp:,}</td></tr></tbody></table>'
        f'<p>The tree missed {fn:,} positive-labeled records and flagged {fp:,} '
        'negative-labeled records.</p>'
        '</article>'
        '<article class="detail-card">'
        '<h3>Decision Tree tuning</h3>'
        '<p>GridSearchCV tested six combinations of maximum depth and minimum leaf '
        'size using three stratified folds within the training set.</p>'
        '<p>It selected unlimited depth and a minimum of one record per leaf. '
        'Validation F1 was <strong>95.96%</strong>. Test accuracy stayed at '
        '<strong>95.21%</strong>.</p>'
        '</article>'
        '</section></div>',
        unsafe_allow_html=True,
    )


def render_visuals():
    st.subheader("Compare model results")

    metric = st.selectbox(
        "Choose a test metric",
        METRICS,
        index=METRICS.index(st.session_state.get("saved_visual_metric", "Accuracy")),
    )
    st.session_state["saved_visual_metric"] = metric
    metric_index = METRICS.index(metric)
    comparison = pd.DataFrame(
        {
            "Model": [model for model, _ in SCORES],
            f"{metric} (%)": [scores[metric_index] for _, scores in SCORES],
        }
    ).set_index("Model")
    st.bar_chart(comparison, height=300)

    st.divider()
    st.subheader("Decision Tree test outcomes")
    outcomes = pd.DataFrame(
        {"Outcome": list(OUTCOMES), "Test records": list(OUTCOMES.values())}
    ).set_index("Outcome")
    st.bar_chart(outcomes, height=300)
    st.caption(
        "False positives are negative-labeled records predicted as positive. "
        "False negatives are positive-labeled records predicted as negative."
    )

    st.divider()
    st.subheader("Decision Tree feature importance")
    importance_rows = "".join(
        f'<div class="importance-row"><span>{label}</span>'
        f'<strong>{value:.2f}%</strong>'
        f'<progress max="100" value="{value}" aria-label="{label}"></progress></div>'
        for label, value in FEATURE_IMPORTANCE
    )
    st.markdown(
        '<section class="project-page"><div class="detail-card">'
        f"{importance_rows}"
        "</div></section>",
        unsafe_allow_html=True,
    )


def render_about():
    st.markdown(
        '<div class="project-page">'
        '<section class="page-intro">'
        '<h2>About the diabetes project</h2>'
        '<p>For CDS 4003, we compared Decision Tree, Logistic Regression, and KNN '
        'on a synthetic diabetes dataset. We deployed the Decision Tree because it '
        'achieved the highest accuracy in Python and Altair AI Studio.</p>'
        '</section>'
        '<section><h3 class="section-title">Project workflow</h3>'
        '<div class="workflow-grid">'
        '<article class="workflow-card"><h4>Data cleaning</h4>'
        '<p>We filtered records, filled missing values, and standardized category labels.</p>'
        '</article>'
        '<article class="workflow-card"><h4>Feature engineering</h4>'
        '<p>We calculated pulse pressure, activity-to-screen ratio, and post-meal glucose change.</p>'
        '</article>'
        '<article class="workflow-card"><h4>Model evaluation</h4>'
        '<p>We compared the three classifiers on held-out records and tuned the Python Decision Tree.</p>'
        '</article>'
        '<article class="workflow-card"><h4>Deployment</h4>'
        '<p>We connected the GitHub repository to Streamlit Community Cloud. The app '
        'uses the trained Decision Tree to classify fictional profiles.</p>'
        '</article>'
        '</div></section>'
        '<section class="detail-card"><h3>Limitations</h3>'
        '<p>The model was trained on synthetic data, and the demo is for educational use. '
        'Some records matched across the Python training and test sets, which may make '
        'the test scores optimistic. The deployed model requires glucose and HbA1c readings.</p>'
        '</section>'
        '<nav class="project-links" aria-label="Project links">'
        f'<a href="{DATASET_URL}">Kaggle dataset</a>'
        f'<a href="{REPO_URL}">GitHub repository</a>'
        '</nav></div>',
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Diabetes Classification Demo",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    pages = {
        "Predict": render_predict,
        "Model Results": render_results,
        "Visuals": render_visuals,
        "About the Project": render_about,
    }

    with st.sidebar:
        st.markdown("### Diabetes Demo")
        page = st.radio("Go to page", list(pages), key="current_page")

    st.markdown(STYLES, unsafe_allow_html=True)
    pages[page]()


if __name__ == "__main__":
    main()
