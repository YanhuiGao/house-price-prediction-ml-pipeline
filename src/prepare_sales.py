"""01 · Inspect, clean and partition the transactions."""

from pathlib import Path
import pandas as pd

import hashlib, json
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parents[1]
out = root / "outputs/python"
source = root / "data/raw/real_estate.csv"
cat = ["exterior_walls", "roof", "property_type"]
numeric = "property_tax insurance beds baths sqft lot_size basement restaurants groceries nightlife cafes shopping entertainment sports median_age married college_grad num_schools".split()
fields = numeric + cat + ["year_built"]


def split_sales(sales):
    if set(sales) != set(fields + ["year_sold", "price"]) or sales.isna().any().any():
        raise ValueError("Check the prepared schema or missing values.")
    dev, reserve = train_test_split(sales, test_size=0.30, random_state=1234)
    validation, test = train_test_split(reserve, test_size=0.50, random_state=1234)
    assert (len(dev), len(validation), len(test)) == (1304, 279, 280)
    assert len(set(dev.index) | set(validation.index) | set(test.index)) == len(sales)
    return dev, validation, test


def load_partitions(folder):
    return split_sales(pd.read_csv(folder / "feature_rows.csv"))


# %% Run this chapter
if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source)
    d = raw.drop_duplicates().copy()
    d["basement"] = d.basement.fillna(0)
    d["roof"] = d.roof.fillna("Missing").replace(
        {
            "composition": "Composition Shingle",
            "asphalt": "Asphalt",
            "shake-shingle": "Shake Shingle",
            "asphalt,shake-shingle": "Shake Shingle",
            "Composition": "Composition Shingle",
            "Wood Shake/ Shingles": "Composition Shingle",
            **dict.fromkeys(
                [
                    "Gravel/Rock",
                    "Roll Composition",
                    "Slate",
                    "Built-up",
                    "Asbestos",
                    "Metal",
                ],
                "Other",
            ),
        }
    )
    d["exterior_walls"] = d.exterior_walls.fillna("Missing").replace(
        {
            "Wood Siding": "Wood",
            "Wood Shingle": "Wood",
            **dict.fromkeys(
                [
                    "Rock, Stone",
                    "Concrete",
                    "Block",
                    "Stucco",
                    "Asbestos shingle",
                    "Concrete Block",
                    "Masonry",
                ],
                "Other",
            ),
        }
    )
    lots = d.loc[d.lot_size <= 500000]
    sales = lots.loc[lots.year_sold >= lots.year_built].reset_index(drop=True)
    assert sales.price.gt(0).all()
    dev, validation, test = split_sales(sales)
    info = dict(
        raw_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        raw=len(raw),
        duplicates=len(raw) - len(d),
        lot_exclusions=len(d) - len(lots),
        date_exclusions=len(lots) - len(sales),
        cleaned=len(sales),
        development=len(dev),
        validation=len(validation),
        test=len(test),
        inputs=fields,
    )
    sales.to_csv(out / "feature_rows.csv", index=False)
    (out / "preparation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)
    print(dev[["price", "sqft", "property_tax", "insurance"]].describe().round(2))
    print(dev.groupby("property_type").price.agg(["size", "median"]))
