"""Optional rebuild with the prepared feature rows. No target or fitted model needed."""

import sys
from development import development, Path, pd

data = development(sys.argv[1])
groups = data.groupby("property_type")
homes = groups.get_group("Single-Family")
units = groups.get_group("Apartment / Condo / Townhouse")


def representative(group, quantile):
    fields = group[["sqft", "beds", "baths", "year_built", "lot_size"]]
    target = fields.median()
    target["sqft"] = fields.sqft.quantile(quantile)
    scale = (fields.quantile(0.75) - fields.quantile(0.25)).clip(lower=1)
    return group.loc[((fields - target) / scale).abs().sum(axis=1).idxmin()]


rows = [
    representative(units, 0.5),
    representative(homes, 0.5),
    representative(homes[homes.sqft >= homes.sqft.quantile(0.85)], 0.5),
]
out = pd.DataFrame(
    rows,
    index=[
        "Apartment / Condo / Townhouse",
        "Typical single-family home",
        "Larger single-family home",
    ],
)
out.to_csv(
    Path(__file__).resolve().parents[1] / "data/app/examples.csv", index_label="example"
)
