"""Train, evaluate, and save real-estate price prediction models."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree


class ModelTrainer:
    """Split the prepared data, train regressors, compare them, and save artifacts."""

    RANDOM_STATE = 1234
    SELECTED_MODEL = "Random Forest Regressor"

    def __init__(
        self,
        data_path: str | Path | None = None,
        model_dir: str | Path | None = None,
        processed_dir: str | Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parent.parent
        self.data_path = Path(data_path) if data_path is not None else (
            project_root / "data" / "processed" / "final_cleaned.csv"
        )
        self.model_dir = Path(model_dir) if model_dir is not None else (
            project_root / "models"
        )
        self.processed_dir = Path(processed_dir) if processed_dir is not None else (
            project_root / "data" / "processed"
        )
        self.data: pd.DataFrame | None = None
        self.features: pd.DataFrame | None = None
        self.target: pd.Series | None = None
        self.x_train: pd.DataFrame | None = None
        self.x_val: pd.DataFrame | None = None
        self.x_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_val: pd.Series | None = None
        self.y_test: pd.Series | None = None
        self.models: dict[str, Any] = {}
        self.metrics: dict[str, dict[str, dict[str, float]]] = {}
    def load_data(self) -> pd.DataFrame:
        """Load model-ready data and remove any exported dataframe index."""
        self.data = pd.read_csv(self.data_path).drop(
            columns=["Unnamed: 0"], errors="ignore"
        )
        if "price" not in self.data.columns:
            raise ValueError(f"Target column 'price' is missing from {self.data_path}")
        return self.data

    def split_data(self) -> None:
        """Create the notebook's 70/15/15 train, validation, and test split."""
        if self.data is None:
            self.load_data()
        if self.data is None:
            raise RuntimeError("Data could not be loaded.")

        self.features = self.data.drop(columns=["price"])
        self.target = self.data["price"]
        (
            self.x_train,
            x_temporary,
            self.y_train,
            y_temporary,
        ) = train_test_split(
            self.features,
            self.target,
            test_size=0.3,
            random_state=self.RANDOM_STATE,
        )
        self.x_val, self.x_test, self.y_val, self.y_test = train_test_split(
            x_temporary,
            y_temporary,
            test_size=0.5,
            random_state=self.RANDOM_STATE,
        )

    def _require_split_data(self) -> None:
        if any(
            value is None
            for value in (
                self.x_train,
                self.x_val,
                self.x_test,
                self.y_train,
                self.y_val,
                self.y_test,
            )
        ):
            raise RuntimeError("Call split_data() before training or saving data.")

    def train_models(self) -> dict[str, Any]:
        """Fit linear regression, decision tree, random forest, and neural network."""
        if self.x_train is None:
            self.split_data()
        self._require_split_data()

        self.models = {
            "Linear Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]),
            "Decision Tree Regressor": Pipeline([
                ("regressor", DecisionTreeRegressor(
                    max_depth=4,
                    min_samples_split=30,
                    random_state=self.RANDOM_STATE,
                )),
            ]),
            self.SELECTED_MODEL: Pipeline([
                ("regressor", RandomForestRegressor(
                    n_estimators=200,
                    max_depth=20,
                    min_samples_leaf=20,
                    random_state=self.RANDOM_STATE,
                    n_jobs=-1,
                )),
            ]),
            "Neural Network": Pipeline([
                ("scaler", StandardScaler()),
                ("regressor", MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    learning_rate_init=0.005,
                    alpha=0.01,
                    max_iter=5000,
                    early_stopping=True,
                    n_iter_no_change=40,
                    random_state=123,
                )),
            ]),
        }

        for model in self.models.values():
            model.fit(self.x_train, self.y_train)

        self._evaluate_models()
        return self.models

    def _evaluate_models(self) -> None:
        self._require_split_data()
        for name, model in self.models.items():
            train_predictions = model.predict(self.x_train)
            val_predictions = model.predict(self.x_val)

            self.metrics[name] = {
                "Train": self._calculate_metrics(self.y_train, train_predictions),
                "Validation": self._calculate_metrics(self.y_val, val_predictions),
            }

    @staticmethod
    def _calculate_metrics(
        actual: pd.Series,
        predicted: np.ndarray,
    ) -> dict[str, float]:
        mse = mean_squared_error(actual, predicted)
        return {
            "MAE": float(mean_absolute_error(actual, predicted)),
            "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)),
            "R²": float(r2_score(actual, predicted)),
        }

    def comparison_table(self) -> pd.DataFrame:
        """Return train and validation metrics in the notebook's table layout."""
        if not self.metrics:
            raise RuntimeError("Call train_models() before requesting comparisons.")
        columns = {
            f"{name} - {split}": [
                values[metric] for metric in ("MAE", "MSE", "RMSE", "R²")
            ]
            for name, by_split in self.metrics.items()
            for split, values in by_split.items()
        }
        return pd.DataFrame(
            columns,
            index=["MAE", "MSE", "RMSE", "R²"],
        )

    def plot_training_results(self) -> None:
        """Display the decision tree and neural-network training loss curve."""
        if not self.models:
            raise RuntimeError("Call train_models() before plotting results.")

        plt.figure(figsize=(16, 8))
        decision_tree_pipeline = self.models["Decision Tree Regressor"]
        plot_tree(decision_tree_pipeline.named_steps["regressor"], filled=True)
        plt.show()

        neural_network = self.models["Neural Network"].named_steps["regressor"]
        plt.figure(figsize=(10, 5))
        plt.plot(neural_network.loss_curve_, label="Training Loss", color="blue")
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss")
        plt.title("Neural Network Training Loss Curve")
        plt.legend()
        plt.grid(True)
        plt.show()

    def save_artifacts(self) -> None:
        """Save the selected model, feature list, and held-out data splits."""
        self._require_split_data()
        if self.SELECTED_MODEL not in self.models or self.features is None:
            raise RuntimeError("Train the models before saving model artifacts.")

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            self.models[self.SELECTED_MODEL],
            self.model_dir / "random_forest.pkl",
        )
        joblib.dump(
            self.features.columns.tolist(),
            self.model_dir / "feature_columns.pkl",
        )

        for name, values in (
            ("x_val", self.x_val),
            ("x_test", self.x_test),
            ("y_val", self.y_val),
            ("y_test", self.y_test),
        ):
            joblib.dump(values, self.processed_dir / f"{name}.pkl")

    def run(self, plot: bool = False) -> pd.DataFrame:
        """Run training, print metrics, save artifacts, and return comparisons."""
        self.load_data()
        self.split_data()
        self.train_models()

        comparison = self.comparison_table()
        print(f"Training samples: {len(self.x_train)}")
        print(f"Validation samples: {len(self.x_val)}")
        print(f"Testing samples: {len(self.x_test)}")
        print(comparison.T.round(2))
        print(f"Selected model: {self.SELECTED_MODEL}")

        if plot:
            self.plot_training_results()
        self.save_artifacts()
        return comparison


if __name__ == "__main__":
    ModelTrainer().run()
