import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from typing import Any
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. File Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "final_cleaned.csv"

# ============================================================
# 2. Page Configuration
# ============================================================

st.set_page_config(
    page_title="Model Performance",
    page_icon="🎯",
    layout="wide"
)

# ============================================================
# 3. Load Model and Data
# ============================================================

@st.cache_resource
def load_model() -> tuple[Any, list[str]]:
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    return model, feature_columns


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)

    data = data.drop(
        columns=["Unnamed: 0"],
        errors="ignore"
    )

    return data


try:
    loaded_model, feature_columns = load_model()
    df = load_data()

except FileNotFoundError as e:
    st.error(f"Required file not found: {e}")
    st.stop()


# Check the target column
if "price" not in df.columns:
    st.error("The dataset does not contain the target column 'price'.")
    st.stop()


# Check that all model features exist
missing_features = [
    col for col in feature_columns
    if col not in df.columns
]

if missing_features:
    st.error(
        f"The dataset is missing model features: {missing_features}"
    )
    st.stop()


# ============================================================
# 4. Reconstruct Training, Validation, and Test Sets
# ============================================================

X = df[feature_columns]
y = df["price"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=1234
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=1234
)

# ============================================================
# 5. Generate Predictions
# ============================================================

def generate_predictions(
    model: Any,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)
    test_predictions = model.predict(X_test)

    return (
        train_predictions,
        val_predictions,
        test_predictions
    )


(
    train_predictions,
    val_predictions,
    test_predictions
) = generate_predictions(
        loaded_model,
        X_train,
        X_val,
        X_test
)

# ============================================================
# 6. Calculate Regression Metrics
# ============================================================

def calculate_metrics(
    actual: pd.Series,
    predicted: np.ndarray,
) -> dict[str, float]:

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R²": r2
    }


train_metrics = calculate_metrics(
    y_train,
    train_predictions
)

val_metrics = calculate_metrics(
    y_val,
    val_predictions
)

test_metrics = calculate_metrics(
    y_test,
    test_predictions
)


metrics_df = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R²"],
    "Training": [
        train_metrics["MAE"],
        train_metrics["RMSE"],
        train_metrics["R²"]
    ],
    "Validation": [
        val_metrics["MAE"],
        val_metrics["RMSE"],
        val_metrics["R²"]
    ],
    "Test": [
        test_metrics["MAE"],
        test_metrics["RMSE"],
        test_metrics["R²"]
    ]
})

# ============================================================
# 7. Page Header
# ============================================================

st.title("🎯 Model Performance")

st.write(
    "Evaluate the Random Forest Regressor using regression "
    "metrics and interactive prediction-error visualizations."
)

st.info(
    "Evaluation uses the saved Random Forest model and the "
    "same train/validation/test split as the training notebook."
)

st.divider()


# ============================================================
# 8. Test Performance Summary
# ============================================================

st.subheader("📌 Test Set Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Mean Absolute Error (MAE)",
        value=f"${test_metrics['MAE']:,.2f}"
    )

with col2:
    st.metric(
        label="Root Mean Squared Error (RMSE)",
        value=f"${test_metrics['RMSE']:,.2f}"
    )

with col3:
    st.metric(
        label="R² Score",
        value=f"{test_metrics['R²']:.4f}"
    )

st.caption(
    f"Test observations: {len(X_test):,}"
)

st.divider()

# ============================================================
# 9. Metrics Comparison Table
# ============================================================

st.subheader("📊 Regression Metrics")

st.write(
    "Compare model performance across the training, "
    "validation, and test datasets."
)

formatted_metrics = metrics_df.copy()

for column in ["Training", "Validation", "Test"]:
    formatted_metrics[column] = formatted_metrics[column].map(
        lambda value: f"{value:.4f}"
    )

st.dataframe(
    formatted_metrics,
    width="stretch",
    hide_index=True
)

with st.expander("Interpret the metrics"):

    st.markdown("""
    - **MAE:** Average absolute prediction error in the target's units.
    - **RMSE:** Gives larger errors more influence than MAE.
    - **R²:** Measures performance relative to predicting the mean target value.
    
    Training performance is useful for understanding how well the model fits
    the data it learned from. Validation performance supports model selection,
    while test performance provides a final evaluation on held-out data.
    """)

st.divider()

# ============================================================
# 10. Actual vs. Predicted
# ============================================================

st.subheader("📈 Actual vs. Predicted Prices")

st.write(
    "Points closer to the diagonal reference line represent "
    "more accurate predictions."
)

actual_predicted_df = pd.DataFrame({
    "Actual Price": y_test.to_numpy(),
    "Predicted Price": test_predictions
})

fig_actual_predicted = px.scatter(
    actual_predicted_df,
    x="Actual Price",
    y="Predicted Price",
    title="Actual vs. Predicted House Prices",
    labels={
        "Actual Price": "Actual House Price ($)",
        "Predicted Price": "Predicted House Price ($)"
    },
    hover_data={
        "Actual Price": ":,.2f",
        "Predicted Price": ":,.2f"
    }
)

# Reference line: perfect predictions
min_price = min(
    actual_predicted_df["Actual Price"].min(),
    actual_predicted_df["Predicted Price"].min()
)

max_price = max(
    actual_predicted_df["Actual Price"].max(),
    actual_predicted_df["Predicted Price"].max()
)

fig_actual_predicted.add_trace(
    go.Scatter(
        x=[min_price, max_price],
        y=[min_price, max_price],
        mode="lines",
        name="Perfect Prediction",
        line=dict(dash="dash")
    )
)

fig_actual_predicted.update_layout(
    xaxis_title="Actual House Price ($)",
    yaxis_title="Predicted House Price ($)",
    height=500
)

st.plotly_chart(
    fig_actual_predicted,
    width="stretch",
)

st.caption(
    "Points above the diagonal indicate overprediction; "
    "points below it indicate underprediction."
)

st.divider()

# ============================================================
# 11. Residual Plot
# ============================================================

st.subheader("📉 Residual Analysis")

st.write(
    "Residuals show the difference between actual and predicted prices."
)

residual_df = pd.DataFrame({
    "Predicted Price": test_predictions,
    "Actual Price": y_test.to_numpy()
})

residual_df["Residual"] = (
    residual_df["Actual Price"]
    - residual_df["Predicted Price"]
)

fig_residual = px.scatter(
    residual_df,
    x="Predicted Price",
    y="Residual",
    title="Residuals vs. Predicted Prices",
    labels={
        "Predicted Price": "Predicted House Price ($)",
        "Residual": "Residual: Actual − Predicted ($)"
    },
    hover_data={
        "Actual Price": ":,.2f",
        "Predicted Price": ":,.2f",
        "Residual": ":,.2f"
    }
)

# Zero-residual reference line
fig_residual.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Zero Error"
)

fig_residual.update_layout(
    height=500
)

st.plotly_chart(
    fig_residual,
    width="stretch",
)

st.caption(
    "Ideally, residuals are scattered around zero without "
    "clear patterns or changing spread."
)

st.divider()

# ============================================================
# 12. Residual Distribution
# ============================================================

st.subheader("📊 Distribution of Prediction Errors")

fig_residual_hist = px.histogram(
    residual_df,
    x="Residual",
    nbins=40,
    title="Distribution of Residuals",
    labels={
        "Residual": "Residual: Actual − Predicted ($)",
        "count": "Number of Houses"
    }
)

fig_residual_hist.add_vline(
    x=0,
    line_dash="dash",
    annotation_text="Zero Error"
)

fig_residual_hist.update_layout(
    xaxis_title="Prediction Error ($)",
    yaxis_title="Number of Houses",
    height=400
)

st.plotly_chart(
    fig_residual_hist,
    width="stretch",
)

st.caption(
    "A concentration around zero indicates that many predictions "
    "have relatively small errors. Large tails indicate occasional "
    "large prediction errors."
)


