"""Read only the listing development predictors from the original ordered CSV."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

FIELDS = "property_tax insurance beds baths sqft lot_size basement restaurants groceries nightlife cafes shopping entertainment sports median_age married college_grad num_schools exterior_walls roof property_type year_built".split()


def development(path):
    train, excluded = train_test_split(range(1863), test_size=0.30, random_state=1234)
    df = pd.read_csv(Path(path), skiprows=[i + 1 for i in excluded], usecols=FIELDS)[
        FIELDS
    ]
    if len(df) != 1304:
        raise ValueError("Expected 1,304 development rows in the seeded split")
    df.index = sorted(train)
    return df.loc[train]
