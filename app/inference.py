"""Inference for the 22-input listing forest. No training dependencies."""

from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/listing_forest.joblib"
DIGEST = "1c6661cfb88037399b7fea2201cbc31a8e32daa76962b9d144547b40f9fae748"
# Conservative demo limits from development data, not universal property rules.
LIMITS = {
    "property_tax": (118, 4508),
    "insurance": (37, 1374),
    "beds": (1, 5),
    "baths": (1, 6),
    "sqft": (500, 7515),
    "lot_size": (0, 436471),
    "basement": (0, 1),
    "restaurants": (0, 266),
    "groceries": (0, 24),
    "nightlife": (0, 53),
    "cafes": (0, 47),
    "shopping": (0, 340),
    "entertainment": (0, 35),
    "sports": (0, 94),
    "median_age": (22, 69),
    "married": (11, 100),
    "college_grad": (5, 100),
    "num_schools": (1, 3),
    "year_built": (1880, 2014),
}
CATEGORICAL = ("exterior_walls", "roof", "property_type")


def load_model(path=MODEL):
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != DIGEST:
        raise ValueError("Model mismatch. Restore the 22-input listing forest.")
    return joblib.load(BytesIO(payload))


def choices(model):
    encoder = model[0].named_transformers_["category"]
    return dict(zip(encoder.feature_names_in_, encoder.categories_, strict=True))


def validated_frame(model, record):
    if not isinstance(record, Mapping):
        raise ValueError("Provide one property as a mapping.")
    names = list(model.feature_names_in_)
    missing = set(names) - set(record)
    extra = set(record) - set(names)
    if missing or extra:
        raise ValueError(
            f"Missing fields {sorted(missing)}. Unexpected fields {sorted(map(str, extra))}."
        )
    values = dict(record)
    for field, (low, high) in LIMITS.items():
        x = values[field]
        if (
            isinstance(x, bool)
            or not isinstance(x, Real)
            or not low <= x <= high
            or not float(x).is_integer()
        ):
            raise ValueError(f"{field} requires a whole number from {low} to {high}.")
        values[field] = int(x)
    for field, options in choices(model).items():
        x = values[field]
        if not isinstance(x, str) or x not in options:
            raise ValueError(f"Select a supported value for {field}.")
    return pd.DataFrame([values], columns=names)


def predict_price(model, record):
    price = float(model.predict(validated_frame(model, record))[0])
    if not isfinite(price) or price <= 0:
        raise ValueError("No usable estimate for this combination. Review the inputs.")
    return price


def examples(model):
    data = pd.read_csv(ROOT / "data/app/examples.csv", index_col="example")
    if len(data) != 3 or not data.index.is_unique:
        raise ValueError("Restore the three example properties.")
    rows = data.to_dict("index")
    for row in rows.values():
        validated_frame(model, row)
    return rows
