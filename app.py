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

SCORES = pd.DataFrame(
    [
        (95.21, 95.72, 96.36, 96.04),
        (90.29, 92.57, 91.20, 91.88),
        (86.13, 87.58, 89.69, 88.62),
    ],
    index=pd.Index(
        ["Decision Tree", "KNN", "Logistic Regression"],
        name="Model",
    ),
    columns=["Accuracy", "Precision", "Recall", "F1"],
)

OUTCOMES = {
    "True negative": 17_339,
    "True positive": 27_056,
    "False positive": 1_209,
    "False negative": 1_023,
}

FEATURE_IMPORTANCE = {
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
}

STYLES = """
<style>
[data-testid="stAppViewContainer"] { background: #f3f7fc; }

.block-container {
    max-width: 1700px;
    padding: 4.5rem clamp(1rem, 3vw, 3rem) 2rem;
    container-type: inline-size;
}

/* Icon-only navigation */
[data-testid="stSidebar"]:not([aria-expanded="false"]) {
    width: 80px !important;
    min-width: 80px !important;
    max-width: 80px !important;
    flex-basis: 80px !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    width: 100%;
    min-width: 0;
    background: #fff;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    box-sizing: border-box;
    width: 100%;
    padding-inline: 8px !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    padding-inline: 6px;
}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] img {
    display: none;
}
[data-testid="stSidebar"] [data-testid="stButton"] {
    display: flex;
    justify-content: center;
    width: 46px !important;
    min-width: 46px !important;
    margin-inline: auto;
}
[data-testid="stSidebar"] [data-testid="stButton"] button {
    box-sizing: border-box;
    display: grid;
    place-items: center;
    width: 46px !important;
    min-width: 46px !important;
    height: 46px !important;
    min-height: 46px !important;
    padding: 0 !important;
    border: 1px solid #d6e3f0;
    border-radius: 12px;
    background: #f5f8fc;
}
[data-testid="stSidebar"] [data-testid="stButton"] button p {
    margin: 0;
    font-size: 20px;
    line-height: 1.2;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    border-color: #195e96;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:focus-visible {
    outline: 2px solid #195e96;
    outline-offset: 2px;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
    background: #195e96;
    border-color: #195e96;
    color: #fff;
}

/* Page banner */
.demo-banner {
    background: linear-gradient(115deg, #112844, #1c4e75);
    border-radius: 18px;
    padding: clamp(1rem, 2.5vw, 1.75rem);
    margin-bottom: 1rem;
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
    margin: .55rem 0 0;
    line-height: 1.5;
}
.demo-banner .active-page {
    margin: 0 0 .65rem;
    color: #bfe3ff;
    font-size: .85rem;
    font-weight: 750;
    letter-spacing: .08em;
    text-transform: uppercase;
}

/* Prediction form */
[data-testid="stForm"] {
    background: #fff;
    border: 1px solid #d6e3f0;
    border-radius: 16px;
    padding: clamp(.85rem, 1.5vw, 1.4rem);
}
[data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: .65rem; }
[data-testid="stForm"] [data-testid="stHorizontalBlock"] {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: clamp(.85rem, 1.6vw, 1.75rem);
}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] > * {
    min-width: 0 !important;
    width: 100% !important;
}
.group-heading { padding-bottom: .85rem; }
.group-title {
    background: #eaf3fc;
    color: #194568;
    font-weight: 700;
    border-radius: 8px;
    padding: .55rem .75rem;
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

/* Model Results and About */
.project-page {
    max-width: 1160px;
    margin: .85rem auto 1.75rem;
    display: grid;
    gap: 1.4rem;
    color: #26334b;
    overflow-wrap: anywhere;
}
.project-page h2, .project-page h3 {
    color: #24314c;
    margin: 0;
    padding: 0;
    line-height: 1.25;
}
.project-page h3 { font-size: 1.2rem; }
.project-page p {
    color: #4b5971;
    margin: .6rem 0 0;
    line-height: 1.6;
}
.page-intro {
    border-bottom: 1px solid #cbd6e8;
    padding-bottom: 1.15rem;
}
.detail-grid, .dashboard-grid {
    display: grid;
    gap: 1.1rem;
}
.detail-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.dashboard-grid {
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
    align-items: start;
}
.detail-card {
    min-width: 0;
    background: #fff;
    border: 1px solid #dce3f0;
    border-radius: 14px;
    padding: clamp(1rem, 2vw, 1.35rem);
}
.chart-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: .35rem .75rem;
    margin-top: .95rem;
}
.chart-value { font-variant-numeric: tabular-nums; }
.chart-track {
    grid-column: 1 / -1;
    height: .65rem;
    overflow: hidden;
    background: #edf0f6;
    border-radius: 10px;
}
.chart-fill {
    height: 100%;
    background: #7774b8;
    border-radius: inherit;
}
.chart-fill.emphasis { background: #195e96; }
.chart-scale {
    display: flex;
    justify-content: space-between;
    color: #4b5971;
    font-size: .78rem;
    margin-top: .4rem;
}
.outcome-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: .65rem;
    margin-top: .9rem;
}
.outcome-tile { border-radius: 10px; padding: .75rem; }
.outcome-tile.correct { background: #e9f4fc; color: #174c74; }
.outcome-tile.error { background: #fff1e8; color: #784321; }
.outcome-tile strong {
    display: block;
    font-size: clamp(1.05rem, 2vw, 1.45rem);
    margin-bottom: .25rem;
    font-variant-numeric: tabular-nums;
}
.outcome-tile span { font-size: .86rem; }
.project-links { display: flex; flex-wrap: wrap; gap: .75rem; }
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
    .dashboard-grid { grid-template-columns: minmax(0, 1fr); }
}
@container (max-width: 680px) {
    .detail-grid { grid-template-columns: minmax(0, 1fr); }
}
@container (max-width: 480px) {
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        grid-template-columns: minmax(0, 1fr);
    }
}
</style>
"""


@st.cache_resource
def load_model():
    metadata_path = ROOT / "diabetes_model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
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
            f"**Activity-to-screen ratio** · "
            f"{values['activity_to_screen_ratio']:.4f}"
        )
        st.caption(
            "Pulse pressure is systolic minus diastolic pressure. "
            "The ratio divides weekly activity minutes by weekly screen minutes."
        )

        rows = []
        for heading, fields in GROUPS.items():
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
        for column, (heading, fields) in zip(st.columns(4), GROUPS.items()):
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


def chart_rows(values, scale_max, highlight):
    rows = []
    for label, value in values.items():
        fill = "chart-fill emphasis" if label == highlight else "chart-fill"
        width = value / scale_max * 100
        rows.append(
            f'<div class="chart-row"><span>{label}</span>'
            f'<strong class="chart-value">{value:.2f}%</strong>'
            f'<div class="chart-track" aria-hidden="true">'
            f'<div class="{fill}" style="width:{width:.4f}%"></div></div></div>'
        )

    rows.append(
        f'<div class="chart-scale"><span>0%</span><span>{scale_max}%</span></div>'
    )
    return "".join(rows)


def render_result_details():
    with st.expander("Detailed scores, confusion matrix, and tuning"):
        st.markdown("#### Python test scores")
        st.table(SCORES.apply(lambda column: column.map("{:.2f}%".format)))

        st.markdown("#### Decision Tree confusion matrix")
        matrix = pd.DataFrame(
            [
                [OUTCOMES["True negative"], OUTCOMES["False positive"]],
                [OUTCOMES["False negative"], OUTCOMES["True positive"]],
            ],
            index=["Recorded Class 0", "Recorded Class 1"],
            columns=["Predicted Class 0", "Predicted Class 1"],
        )
        st.table(matrix.apply(lambda column: column.map("{:,}".format)))

        st.markdown("#### Decision Tree tuning")
        st.write(
            "GridSearchCV tested six combinations of maximum depth and minimum "
            "leaf size using three stratified folds within the training set. "
            "It selected unlimited depth and a minimum of one record per leaf. "
            "Validation F1 was 95.96%, and test accuracy stayed at 95.21%."
        )


def render_results():
    metrics = list(SCORES.columns)
    saved_metric = st.session_state.get("saved_visual_metric", "Accuracy")
    metric = st.selectbox("Test metric", metrics, index=metrics.index(saved_metric))
    st.session_state["saved_visual_metric"] = metric

    model_bars = chart_rows(
        SCORES[metric].sort_values(ascending=False),
        scale_max=100,
        highlight="Decision Tree",
    )
    feature_bars = chart_rows(
        FEATURE_IMPORTANCE,
        scale_max=80,
        highlight="HbA1c",
    )

    outcome_tiles = []
    for label, count in OUTCOMES.items():
        style = "correct" if label.startswith("True") else "error"
        outcome_tiles.append(
            f'<div class="outcome-tile {style}">'
            f'<strong>{count:,}</strong><span>{label}</span></div>'
        )

    st.markdown(
        '<div class="project-page">'
        '<section class="detail-card">'
        f'<h2>Model comparison · {metric}</h2>{model_bars}</section>'
        '<section class="dashboard-grid">'
        '<article class="detail-card">'
        '<h3>Decision Tree test outcomes</h3>'
        f'<div class="outcome-grid">{"".join(outcome_tiles)}</div>'
        '<p>Blue shows correct classifications. Orange shows false positives '
        'and false negatives.</p></article>'
        '<article class="detail-card">'
        '<h3>Decision Tree feature importance</h3>'
        '<p>Ten highest importance scores in the fitted tree.</p>'
        f'{feature_bars}</article>'
        '</section></div>',
        unsafe_allow_html=True,
    )
    render_result_details()


def render_about():
    st.markdown(
        '<div class="project-page">'
        '<section class="page-intro"><h2>About the diabetes project</h2>'
        '<p>For CDS 4003, we compared Decision Tree, Logistic Regression, and KNN '
        'on a synthetic diabetes dataset. We deployed the Decision Tree because it '
        'achieved the highest accuracy in Python and Altair AI Studio.</p></section>'
        '<h3>Project workflow</h3>'
        '<section class="detail-grid">'
        '<article class="detail-card"><h3>Data cleaning</h3>'
        '<p>We filtered records, filled missing values, and standardized category '
        'labels.</p></article>'
        '<article class="detail-card"><h3>Feature engineering</h3>'
        '<p>We calculated pulse pressure, activity-to-screen ratio, and post-meal '
        'glucose change.</p></article>'
        '<article class="detail-card"><h3>Model evaluation</h3>'
        '<p>We compared the three classifiers on held-out records and tuned the '
        'Python Decision Tree.</p></article>'
        '<article class="detail-card"><h3>Deployment</h3>'
        '<p>We connected the GitHub repository to Streamlit Community Cloud. '
        'The app uses the trained Decision Tree to classify fictional profiles.</p>'
        '</article></section>'
        '<section class="detail-card"><h3>Limitations</h3>'
        '<p>The model was trained on synthetic data, and the demo is for educational '
        'use. Some records matched across the Python training and test sets, which may '
        'make the test scores optimistic. The deployed model requires glucose and '
        'HbA1c readings.</p></section>'
        '<nav class="project-links" aria-label="Project links">'
        f'<a href="{DATASET_URL}">Kaggle dataset</a>'
        f'<a href="{REPO_URL}">GitHub repository</a>'
        '</nav></div>',
        unsafe_allow_html=True,
    )


def select_page(page_name):
    st.session_state["current_page"] = page_name


def main():
    st.set_page_config(
        page_title="Diabetes Classification Demo",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    pages = {
        "Predict": ("🧪", render_predict),
        "Model Results": ("📊", render_results),
        "About the Project": ("ℹ️", render_about),
    }
    current_page = st.session_state.get("current_page", "Predict")
    if current_page == "Visuals":
        current_page = "Model Results"
    elif current_page not in pages:
        current_page = "Predict"

    st.markdown(
        STYLES.strip()
        + '<header class="demo-banner">'
        + f'<p class="active-page">{current_page}</p>'
        + '<h1>Diabetes Classification Demo</h1>'
        + '<p>Decision Tree · CDS 4003 student project · Use fictional profiles only.</p>'
        + '</header>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        for page_name, (icon, _) in pages.items():
            st.button(
                icon,
                key=f"nav_{page_name}",
                help=page_name,
                type="primary" if page_name == current_page else "secondary",
                on_click=select_page,
                args=(page_name,),
            )

    _, render_page = pages[current_page]
    render_page()


if __name__ == "__main__":
    main()
