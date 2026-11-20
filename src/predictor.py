"""Load the trained house-price model and make predictions."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class Predictor:
    """Load saved training artifacts, evaluate the model, and predict prices."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        processed_dir: str | Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parent.parent
        self.model_dir = Path(model_dir) if model_dir is not None else (
            project_root / "models"
        )
        self.processed_dir = Path(processed_dir) if processed_dir is not None else (
            project_root / "data" / "processed"
        )
        self.model: Any | None = None
        self.feature_columns: list[str] = []
        self.x_val: pd.DataFrame | None = None
        self.x_test: pd.DataFrame | None = None
        self.y_val: pd.Series | None = None
        self.y_test: pd.Series | None = None

    def load_artifacts(self) -> None:
        """Load the saved model, feature order, and held-out datasets."""
        self.model = joblib.load(self.model_dir / "random_forest.pkl")
        self.feature_columns = joblib.load(self.model_dir / "feature_columns.pkl")
        self.x_val = joblib.load(self.processed_dir / "x_val.pkl")
        self.x_test = joblib.load(self.processed_dir / "x_test.pkl")
        self.y_val = joblib.load(self.processed_dir / "y_val.pkl")
        self.y_test = joblib.load(self.processed_dir / "y_test.pkl")

        if not self.feature_columns:
            raise ValueError("The saved feature column list is empty.")
        self._validate_features(self.x_val)
        self._validate_features(self.x_test)

    def _validate_features(self, features: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in self.feature_columns if column not in features]
        if missing:
            raise ValueError(
                "Input data is missing model features: " + ", ".join(missing)
            )
        return features.loc[:, self.feature_columns]

    def evaluate_validation_set(self) -> dict[str, float]:
        """Evaluate the trained model against the saved validation split."""
        self._require_artifacts()
        predictions = self.model.predict(self._validate_features(self.x_val))
        mse = mean_squared_error(self.y_val, predictions)
        return {
            "MAE": float(mean_absolute_error(self.y_val, predictions)),
            "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)),
            "R²": float(r2_score(self.y_val, predictions)),
        }

    def sample_test_data(
        self,
        n: int = 1,
        random_state: int = 1234,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Select prediction examples and their actual target values."""
        self._require_artifacts()
        if n < 1 or n > len(self.x_test):
            raise ValueError(
                f"Sample size must be between 1 and {len(self.x_test)}."
            )
        features = self.x_test.sample(n=n, random_state=random_state).copy()
        features = self._validate_features(features)
        actual = self.y_test.loc[features.index]
        return features, actual

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Predict prices for input rows after aligning them to model features."""
        self._require_artifacts()
        aligned_features = self._validate_features(features)
        return self.model.predict(aligned_features)

    def prediction_results(
        self,
        features: pd.DataFrame,
        actual: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Return numeric predictions and, when provided, actual prices."""
        predictions = self.predict(features)
        results = pd.DataFrame(
            {"Predicted Price": predictions},
            index=features.index,
        )
        if actual is not None:
            results["Actual Price"] = actual.reindex(results.index)
        return results

    def _require_artifacts(self) -> None:
        if any(
            value is None
            for value in (
                self.model,
                self.x_val,
                self.x_test,
                self.y_val,
                self.y_test,
            )
        ):
            raise RuntimeError("Call load_artifacts() before evaluating or predicting.")

    def run(self, sample_size: int = 1) -> pd.DataFrame:
        """Evaluate on validation data, then predict a sample from the test set."""
        self.load_artifacts()

        print("Model loaded successfully!")
        print("Model type:", type(self.model).__name__)
        print("Number of features:", len(self.feature_columns))
        print("Test data shape:", self.x_test.shape)

        metrics = self.evaluate_validation_set()
        print("Validation metrics:")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        features, actual = self.sample_test_data(n=sample_size)
        results = self.prediction_results(features, actual)
        print("New input data:")
        print(features)
        print("Prediction results:")
        print(
            results.to_string(
                formatters={
                    column: lambda value: f"{value:,.0f}"
                    for column in results.columns
                }
            )
        )
        return results


if __name__ == "__main__":
    Predictor().run()
