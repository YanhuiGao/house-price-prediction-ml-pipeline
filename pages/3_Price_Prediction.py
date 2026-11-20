import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from typing import Any

# ============================================================
# 1. File Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "final_cleaned.csv"


# ============================================================
# 2. Load Model and Data
# ============================================================

@st.cache_resource
def load_model() -> tuple[Any, list[str]]:
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)
    return model, feature_columns


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df.drop(columns=["Unnamed: 0"], errors="ignore")


try:
    loaded_model, feature_columns = load_model()
    df = load_data()

except FileNotFoundError as e:
    st.error(f"Required file not found: {e}")
    st.stop()


# ============================================================
# 3. Helper Functions
# ============================================================

def numeric_input(
    feature: str,
    label: str,
    integer: bool = True,
) -> int | float:
    """
    Create a numeric input using the dataset's observed range
    and median as its initial value.
    """
    values = pd.to_numeric(df[feature], errors="coerce").dropna()

    if values.empty:
        st.error(f"No valid values available for {feature}.")
        st.stop()

    if integer:
        min_value = int(values.min())
        max_value = int(values.max())
        default_value = int(round(values.median()))

        return st.number_input(
            label,
            min_value=min_value,
            max_value=max_value,
            value=max(min_value, min(default_value, max_value)),
            step=1
        )

    min_value = float(values.min())
    max_value = float(values.max())
    default_value = float(values.median())

    return st.number_input(
        label,
        min_value=min_value,
        max_value=max_value,
        value=default_value
    )


def categorical_input(group: str, label: str) -> str:
    """
    Build dropdown options using the one-hot encoded
    columns saved during model training.
    """
    prefix = group + "_"

    columns = [
        col for col in feature_columns
        if col.startswith(prefix)
    ]

    if not columns:
        st.error(f"No encoded columns found for {group}.")
        st.stop()

    options = [
        col.removeprefix(prefix)
        for col in columns
    ]

    return st.selectbox(
        label,
        options=options
    )


# ============================================================
# 4. Page Header
# ============================================================

st.title("🏡 House Price Prediction")

st.write(
    "Enter property details to estimate the house price."
)

st.divider()


# ============================================================
# 5. Prediction Form
# ============================================================

with st.form("house_prediction_form"):

    user_input = {}

    # ========================================================
    # SECTION 1 — PROPERTY INFORMATION
    # ========================================================

    st.subheader("📋 1. Property Information")

    col1, col2 = st.columns(2, gap="large")

    with col1:

        user_input["property_tax"] = numeric_input(
            "property_tax",
            "Property Tax"
        )

        user_input["beds"] = numeric_input(
            "beds",
            "Bedrooms",
            integer=True
        )

        user_input["sqft"] = numeric_input(
            "sqft",
            "Square Footage",
            integer=True
        )

        user_input["basement"] = numeric_input(
            "basement",
            "Basement"
        )

    with col2:

        user_input["insurance"] = numeric_input(
            "insurance",
            "Insurance"
        )

        user_input["baths"] = numeric_input(
            "baths",
            "Bathrooms"
        )

        user_input["lot_size"] = numeric_input(
            "lot_size",
            "Lot Size"
        )

        age_values = pd.to_numeric(
            df["property_age"], errors="coerce"
        ).dropna()

        user_input["property_age"] = st.slider(
            "Property Age",
            min_value=int(age_values.min()),
            max_value=int(age_values.max()),
            value=int(age_values.median())
        )

    st.divider()

    # ========================================================
    # SECTION 2 — PROPERTY CHARACTERISTICS
    # ========================================================

    st.subheader("🏠 2. Property Characteristics")

    col1, col2 = st.columns(2, gap="large")

    with col1:

        exterior_walls = categorical_input(
            "exterior_walls",
            "Exterior Walls"
        )

        property_type = categorical_input(
            "property_type",
            "Property Type"
        )

    with col2:

        roof = categorical_input(
            "roof",
            "Roof Type"
        )

    st.divider()

    # ========================================================
    # SECTION 3 — NEIGHBORHOOD AMENITIES
    # ========================================================

    st.subheader("📍 3. Neighborhood Amenities")

    col1, col2 = st.columns(2, gap="large")

    with col1:

        user_input["restaurants"] = numeric_input(
            "restaurants",
            "Restaurants"
        )

        user_input["nightlife"] = numeric_input(
            "nightlife",
            "Nightlife"
        )

        user_input["shopping"] = numeric_input(
            "shopping",
            "Shopping"
        )

        user_input["sports"] = numeric_input(
            "sports",
            "Sports"
        )

    with col2:

        user_input["groceries"] = numeric_input(
            "groceries",
            "Groceries"
        )

        user_input["cafes"] = numeric_input(
            "cafes",
            "Cafes"
        )

        user_input["entertainment"] = numeric_input(
            "entertainment",
            "Entertainment"
        )

        user_input["num_schools"] = numeric_input(
            "num_schools",
            "Number of Schools",
            integer=True
        )

    st.divider()

    # ========================================================
    # SECTION 4 — NEIGHBORHOOD DEMOGRAPHICS
    # ========================================================

    st.subheader("👥 4. Neighborhood Demographics")

    col1, col2 = st.columns(2, gap="large")

    with col1:

        user_input["median_age"] = numeric_input(
            "median_age",
            "Median Age"
        )

        user_input["married"] = numeric_input(
            "married",
            "Married"
        )

    with col2:

        user_input["college_grad"] = numeric_input(
            "college_grad",
            "College Graduates"
        )

    st.divider()

    # ========================================================
    # SECTION 5 — SALE YEAR
    # ========================================================

    st.subheader("📅 Sale Year")

    year_sold = st.number_input(
        "Sale Year",
        min_value=1900,
        max_value=2100,
        value=2026,
        step=1
    )

    st.divider()

    # ========================================================
    # PREDICTION BUTTON
    # ========================================================

    submitted = st.form_submit_button(
        "🏠 Predict House Price",
        type="primary",
        width="stretch",
    )


# ============================================================
# 6. Prepare Features and Predict
# ============================================================

if submitted:

    # Start with the values entered in the form
    input_data = user_input.copy()

    # --------------------------------------------------------
    # Feature Engineering
    # --------------------------------------------------------

    # Popular: 2 bedrooms and 2 bathrooms
    input_data["popular"] = int(
        input_data["beds"] == 2
        and input_data["baths"] == 2
    )

    # Recession: sold between 2010 and 2013
    input_data["recession"] = int(
        2010 <= year_sold <= 2013
    )

    # --------------------------------------------------------
    # One-Hot Encoding
    # --------------------------------------------------------

    categorical_selections = {
        "exterior_walls": exterior_walls,
        "roof": roof,
        "property_type": property_type
    }

    for group, selected_value in categorical_selections.items():

        prefix = group + "_"

        group_columns = [
            col for col in feature_columns
            if col.startswith(prefix)
        ]

        # Initialize every category to zero
        for col in group_columns:
            input_data[col] = 0

        # Activate the selected category
        selected_column = prefix + selected_value

        if selected_column not in group_columns:
            st.error(
                f"Invalid category: {selected_value}"
            )
            st.stop()

        input_data[selected_column] = 1

    # --------------------------------------------------------
    # Build Input DataFrame
    # --------------------------------------------------------

    input_df = pd.DataFrame([input_data])

    missing_features = [
        feature
        for feature in feature_columns
        if feature not in input_df.columns
    ]

    if missing_features:
        st.error(
            f"Missing model features: {missing_features}"
        )
        st.stop()

    # Match the exact feature order used during training
    input_df = input_df[feature_columns]

    # --------------------------------------------------------
    # Generate Prediction
    # --------------------------------------------------------

    try:
        predicted_price = float(loaded_model.predict(input_df)[0])
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    # ========================================================
    # 7. Display Prediction Result
    # ========================================================

    st.divider()

    st.subheader("🎯 Prediction Result")

    st.success("House price prediction completed successfully!")

    st.metric(
        label="Estimated House Price",
        value=f"${predicted_price:,.2f}"
    )

    st.caption(
        "Estimated using the Random Forest Regressor "
        "trained in Part 2. This is a model estimate, "
        "not a professional property appraisal."
    )

    with st.expander("View Model Input Features"):

        st.dataframe(
            input_df,
            width="stretch",
        )