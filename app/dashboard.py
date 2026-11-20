import streamlit as st

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Sidebar Header
# --------------------------------------------------

with st.sidebar:
    st.title("🏠 House Price Prediction")
    st.caption("Machine Learning Dashboard")
    st.divider()

# --------------------------------------------------
# Navigation
# --------------------------------------------------

pages = [
    st.Page(
        "../pages/1_Data_Overview.py",
        title="Data Overview",
        icon="📊"
    ),

    st.Page(
        "../pages/2_Data_Exploration.py",
        title="Data Exploration",
        icon="📈"
    ),
    st.Page(
        "../pages/3_Price_Prediction.py",
        title="Price Prediction",
        icon="🏠"
    ),
    st.Page(
        "../pages/4_Model_Performance.py",
        title="Model Performance",
        icon="🎯"
    )
]

pg = st.navigation(
    pages,
    position="hidden"
)

# --------------------------------------------------
# Custom Sidebar
# --------------------------------------------------

with st.sidebar:

    # Navigation
    st.subheader("Navigation")

    st.page_link(
        "../pages/1_Data_Overview.py",
        label="Data Overview",
        icon="📊"
    )

    st.page_link(
        "../pages/2_Data_Exploration.py",
        label="Data Exploration",
        icon="📈"
    )
    st.page_link(
        "../pages/3_Price_Prediction.py",
        label="Price Prediction",
        icon="🏠"
    )
    st.page_link(
        "../pages/4_Model_Performance.py",
        label="Model Performance",
        icon="🎯"
    )


# --------------------------------------------------
# Sidebar Footer
# --------------------------------------------------

with st.sidebar:
    st.divider()
    st.caption("House Price Prediction Project")

# --------------------------------------------------
# Run Selected Page
# --------------------------------------------------

pg.run()