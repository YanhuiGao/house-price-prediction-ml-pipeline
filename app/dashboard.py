from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ui import style

st.set_page_config(
    page_title="House Price Prediction", layout="wide", initial_sidebar_state="expanded"
)
style()
titles = ["Data Overview", "Data Exploration", "Price Prediction", "Model Performance"]
icons = ["dataset", "query_stats", "home_work", "analytics"]
pages = [
    st.Page(
        f"../pages/{i}_{title.replace(' ', '_')}.py",
        title=title,
        icon=f":material/{icon}:",
        url_path=title.split()[-1].lower(),
    )
    for i, (title, icon) in enumerate(zip(titles, icons), 1)
]
page = st.navigation(pages, position="hidden")
with st.sidebar:
    st.html(
        '<div class="brand">◩ &nbsp; HOUSING LAB</div><h2>House Price<br>Prediction</h2>'
    )
    st.caption("Historical sales  ·  USD")
    st.divider()
    for item in pages:
        st.page_link(item)
    st.divider()
    st.caption("FROZEN MODEL")
    st.markdown("**Random Forest**  \n22 inputs · Tax & insurance")
    st.caption("Yanhui Gao")
page.run()
