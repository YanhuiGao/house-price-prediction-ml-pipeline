"""Clean and prepare the real-estate data used by the project."""

from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt


class DataProcessor:
    """Load, explore, clean, and engineer real-estate features."""

    def __init__(
        self,
        input_path: str | Path | None = None,
        cleaned_path: str | Path | None = None,
        output_path: str | Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parent.parent
        self.input_path = Path(input_path) if input_path is not None else (
            project_root / "data" / "raw" / "real_estate.csv"
        )
        self.cleaned_path = Path(cleaned_path) if cleaned_path is not None else (
            project_root / "data" / "raw" / "intermediatecleaned_df.csv"
        )
        self.output_path = Path(output_path) if output_path is not None else (
            project_root / "data" / "processed" / "final_cleaned.csv"
        )

    def load_data(self) -> pd.DataFrame:
        """Load the source CSV into a dataframe."""
        return pd.read_csv(self.input_path)

    def explore(self, data: pd.DataFrame) -> None:
        """Display the notebook's exploratory summaries and plots."""
        print(data.head())
        print(data.tail())
        print(f"Shape: {data.shape}")
        print(data.dtypes)
        print(data.describe())

        categorical_columns = data.select_dtypes(
            include=["object", "string", "category"]
        ).columns
        if len(categorical_columns):
            print(data[categorical_columns].describe())

        sns.pairplot(data)
        plt.show()

        for feature in categorical_columns:
            sns.countplot(y=feature, data=data)
            plt.show()

        sns.boxplot(y="property_type", x="sqft", data=data)
        plt.show()
        sns.boxplot(y="property_type", x="price", data=data)
        plt.show()

        correlations = data.corr(numeric_only=True)
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlations * 100, cmap="RdBu_r", annot=True, fmt=".0f")
        plt.show()

    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the notebook's duplicate, missing-value, and label cleanup."""
        cleaned = data.drop_duplicates().copy()
        cleaned["basement"] = cleaned["basement"].fillna(0)

        cleaned["roof"] = cleaned["roof"].replace(
            {
                "composition": "Composition",
                "asphalt": "Asphalt",
                "shake-shingle": "Shake Shingle",
                "asphalt,shake-shingle": "Shake Shingle",
            }
        )
        cleaned["exterior_walls"] = cleaned["exterior_walls"].replace(
            {
                "Rock, Stone": "Masonry",
                "Concrete": "Concrete Block",
                "Block": "Concrete Block",
            }
        )

        cleaned = cleaned.loc[cleaned["lot_size"] <= 500000].copy()
        cleaned["exterior_walls"] = cleaned["exterior_walls"].fillna("Missing")
        cleaned["roof"] = cleaned["roof"].fillna("Missing")
        return cleaned

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add derived features, group sparse categories, and one-hot encode."""
        engineered = data.copy()
        engineered["popular"] = (
            (engineered["beds"] == 2) & (engineered["baths"] == 2)
        ).astype(int)
        engineered["recession"] = engineered["year_sold"].between(
            2010, 2013
        ).astype(int)
        engineered["property_age"] = (
            engineered["year_sold"] - engineered["year_built"]
        )
        engineered = engineered.loc[engineered["property_age"] >= 0].copy()

        engineered["exterior_walls"] = engineered["exterior_walls"].replace(
            {
                "Wood Siding": "Wood",
                "Wood Shingle": "Wood",
                "Stucco": "Other",
                "Asbestos shingle": "Other",
                "Concrete Block": "Other",
                "Masonry": "Other",
            }
        )
        engineered["roof"] = engineered["roof"].replace(
            {
                "Gravel/Rock": "Other",
                "Roll Composition": "Other",
                "Slate": "Other",
                "Built-up": "Other",
                "Asbestos": "Other",
                "Metal": "Other",
                "Composition": "Composition Shingle",
                "Wood Shake/ Shingles": "Composition Shingle",
            }
        )

        engineered = pd.get_dummies(
            engineered,
            columns=["exterior_walls", "roof", "property_type"],
        )
        return engineered.drop(columns=["year_built", "year_sold"])

    @staticmethod
    def save_data(data: pd.DataFrame, path: str | Path) -> None:
        """Save a dataframe as CSV, creating its parent directory if needed."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(output_path, index=False)

    def run(self, explore: bool = False) -> pd.DataFrame:
        """Run the complete preprocessing pipeline and save both CSV outputs."""
        data = self.load_data()
        if explore:
            self.explore(data)

        cleaned = self.clean_data(data)
        self.save_data(cleaned, self.cleaned_path)

        processed = self.engineer_features(cleaned)
        self.save_data(processed, self.output_path)
        return processed


if __name__ == "__main__":
    DataProcessor().run()
