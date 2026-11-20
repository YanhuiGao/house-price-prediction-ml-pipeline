import streamlit as st
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Data Overview",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "real_estate.csv"
)

@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        f"Dataset not found: {DATA_PATH}"
    )
    st.stop()


# Remove automatically generated index column
df = df.drop(
    columns=["Unnamed: 0"],
    errors="ignore"
)

# --------------------------------------------------
# Page Title
# --------------------------------------------------

st.title("📊 Data Overview")

st.write(
    "Explore the dataset used to train "
    "the house price prediction models."
)

st.divider()

# --------------------------------------------------
# Dataset Summary
# --------------------------------------------------

st.subheader("Dataset Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Houses",
        value=f"{df.shape[0]:,}"
    )

with col2:
    st.metric(
        label="Total Features",
        value=df.shape[1] - 1
    )

with col3:
    st.metric(
        label="Average House Price",
        value=f"${df['price'].mean():,.0f}"
    )

with col4:
    st.metric(
        label="Median House Price",
        value=f"${df['price'].median():,.0f}"
    )

st.divider()

# --------------------------------------------------
# Dataset Preview
# --------------------------------------------------

st.subheader("Dataset Preview")

num_rows = st.slider(
    "Number of rows to display",
    min_value=5,
    max_value=min(100, len(df)),
    value=min(10, len(df))
)

st.dataframe(
    df.head(num_rows),
    width="content",
)

st.divider()

# --------------------------------------------------
# Summary Statistics
# --------------------------------------------------

st.subheader("Summary Statistics")

st.write(
    "Descriptive statistics for numerical features."
)

summary_stats = df.describe()

st.dataframe(
    summary_stats,
    width="content",
)

st.divider()

# --------------------------------------------------
# Missing Values
# --------------------------------------------------

st.subheader("Missing Values")

missing_values = (
    df.isna()
    .sum()
    .reset_index()
)

missing_values.columns = [
    "Feature",
    "Missing Values"
]

st.dataframe(
    missing_values,
    width="content",
)

st.divider()

# --------------------------------------------------
# Dataset Information
# --------------------------------------------------

st.subheader("Feature Information")

feature_info = pd.DataFrame({
    "Feature": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Non-Null Count": df.notna().sum().values
})

st.dataframe(
    feature_info,
    width="content",
)

st.caption(
    "Dataset: real_estate.csv | "
    "House Price Prediction Project"
)
