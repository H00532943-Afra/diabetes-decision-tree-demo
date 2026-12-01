SIDEBAR_STYLES = """
<style>
[data-testid="stSidebar"]:not([aria-expanded="false"]) {
    width: 76px !important;
    min-width: 76px !important;
    max-width: 76px !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-inline: 8px !important;
}

[data-testid="stSidebar"] [data-testid="stButton"] {
    width: 44px !important;
    min-width: 44px !important;
    margin-inline: auto;
}

[data-testid="stSidebar"] [data-testid="stButton"] button {
    display: grid;
    place-items: center;
    box-sizing: border-box;
    width: 44px !important;
    min-width: 44px !important;
    height: 44px !important;
    min-height: 44px !important;
    padding: 0 !important;
    border-radius: 11px;
}

[data-testid="stSidebar"] [data-testid="stButton"] button p {
    margin: 0;
    font-size: 20px;
    line-height: 1.2;
}
</style>
"""


def select_page(page_name):
    st.session_state["current_page"] = page_name


def render_model_dashboard():
    render_visuals()
    with st.expander("Detailed scores, confusion matrix, and tuning"):
        render_results()


def main():
    st.set_page_config(
        page_title="Diabetes Classification Demo",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    pages = {
        "Predict": ("🧪", render_predict),
        "Model Results": ("📊", render_model_dashboard),
        "About the Project": ("ℹ️", render_about),
    }

    current_page = st.session_state.get("current_page", "Predict")
    if current_page == "Visuals":
        current_page = "Model Results"
    elif current_page not in pages:
        current_page = "Predict"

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

    st.markdown(
        STYLES.strip()
        + SIDEBAR_STYLES.strip()
        + '<header class="demo-banner">'
        + f'<p class="active-page">{current_page}</p>'
        + '<h1>Diabetes Classification Demo</h1>'
        + '<p>Decision Tree · CDS 4003 student project · Use fictional profiles only.</p>'
        + '</header>',
        unsafe_allow_html=True,
    )

    _, render_page = pages[current_page]
    render_page()


if __name__ == "__main__":
    main()
