import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

st.set_page_config(page_title="Data Exploration", page_icon="📈", layout="wide")

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
    / "final_cleaned.csv"
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


df = load_data()

df = df.drop(columns=["Unnamed: 0"], errors="ignore")

st.title("📈 Interactive Data Exploration")

st.write(
    "Explore house price distributions and relationships "
    "between property characteristics and prices."
)

st.divider()


# Find one-hot encoded property type columns
property_type_columns = [
    col for col in df.columns
    if col.startswith("property_type_")
]

if property_type_columns:

    # Convert one-hot encoded columns back to categories
    encoded = df[property_type_columns].fillna(0)

    df["Property Type"] = (
        encoded.idxmax(axis=1)
        .str.replace("property_type_", "", regex=False)
    )

    # Handle rows where no category is active
    no_category = ~encoded.astype(bool).any(axis=1)

    df.loc[no_category, "Property Type"] = "Unknown"

elif "property_type" in df.columns:

    df["Property Type"] = df["property_type"]

else:

    st.error("Property type information is unavailable.")
    st.stop()


property_types = sorted(
    df["Property Type"].dropna().unique().tolist()
)

with st.sidebar:
    st.subheader("🔎 Data Filters")

    selected_types = st.multiselect(
        "Property Type",
        options=property_types,
        default=property_types
    )



with st.sidebar:
    price_min = int(df["price"].min())
    price_max = int(df["price"].max())

    price_range = st.slider(
        "Price Range ($)",
        min_value=price_min,
        max_value=price_max,
        value=(price_min, price_max),
        step=10000
    )


# Apply filters
filtered_df = df[
    df["Property Type"].isin(selected_types)
    & df["price"].between(
        price_range[0],
        price_range[1]
    )
].copy()

if filtered_df.empty:
    st.warning("No houses match the selected filters.")
    st.stop()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Filtered Houses",
        f"{len(filtered_df):,}"
    )

with col2:
    st.metric(
        "Average Price",
        f"${filtered_df['price'].mean():,.0f}"
    )

with col3:
    st.metric(
        "Median Price",
        f"${filtered_df['price'].median():,.0f}"
    )

st.divider()

st.subheader("📊 Chart 1: House Price Distribution")

num_bins = st.slider(
    "Number of Histogram Bins",
    min_value=10,
    max_value=100,
    value=40,
    step=5
)

fig1 = px.histogram(
    filtered_df,
    x="price",
    nbins=num_bins,
    title="House Price Distribution",
    labels={
        "price": "House Price ($)"
    }
)

fig1.update_layout(
    xaxis_title="House Price ($)",
    yaxis_title="Number of Houses",
    bargap=0.05
)

st.plotly_chart(
    fig1,
    width="stretch",
)

st.caption(
    "Explore how house prices are distributed "
    "within the selected property types and price range."
)

st.divider()

st.subheader("📊 Chart 2: House Prices by Property Type")

fig2 = px.box(
    filtered_df,
    x="Property Type",
    y="price",
    color="Property Type",
    title="House Prices by Property Type",
    labels={
        "Property Type": "Property Type",
        "price": "House Price ($)"
    }
)

fig2.update_layout(
    xaxis_title="Property Type",
    yaxis_title="House Price ($)",
    showlegend=False
)

st.plotly_chart(
    fig2,
    width="stretch",
)

st.caption(
    "Compare median prices, price ranges, "
    "and potential outliers across property types."
)

st.divider()

st.subheader("📊 Chart 3: Feature vs. House Price")

# Identify numerical features
numeric_features = (
    filtered_df
    .select_dtypes(include="number")
    .columns
    .tolist()
)

# Exclude target variable
numeric_features = [
    col for col in numeric_features
    if col != "price"
    and not col.startswith("Unnamed:")
]

if numeric_features:

    default_feature = (
        "property_age"
        if "property_age" in numeric_features
        else numeric_features[0]
    )

    selected_feature = st.selectbox(
        "Select a Feature",
        options=numeric_features,
        index=numeric_features.index(default_feature)
    )

    fig3 = px.scatter(
        filtered_df,
        x=selected_feature,
        y="price",
        color="Property Type",
        title=f"{selected_feature} vs. House Price",
        labels={
            selected_feature: selected_feature,
            "price": "House Price ($)"
        },
        opacity=0.6
    )

    fig3.update_layout(
        xaxis_title=selected_feature,
        yaxis_title="House Price ($)"
    )

    st.plotly_chart(
        fig3,
        width="stretch",
    )

    st.caption(
        "Select different numerical features to explore "
        "their relationships with house prices."
    )

else:

    st.warning("No numerical features are available.")
