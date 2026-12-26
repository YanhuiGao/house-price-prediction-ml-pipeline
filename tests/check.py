"""Pass outputs/python/feature_rows.csv from the project root."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from development import development, FIELDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import inference as e

m = e.load_model()
d = development(sys.argv[1])
assert list(m.feature_names_in_) == FIELDS
assert m[-1].n_features_in_ == 34
assert {k: (d[k].min(), d[k].max()) for k in e.LIMITS} == e.LIMITS
assert all(set(d[k]) == set(v) for k, v in e.choices(m).items())
expected = m.predict(d)
rows = d.to_dict("records")
actual = [e.predict_price(m, dict(reversed(list(r.items())))) for r in rows]
np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
print(
    "Development parity (reversed keys)",
    len(rows),
    "max absolute USD delta",
    max(abs(actual - expected)),
)
for name, r in e.examples(m).items():
    assert r in rows
    print(name, r["sqft"], round(e.predict_price(m, r), 2))
bad = [None, [], {}, {k: v for k, v in r.items() if k != "year_built"}]
bad += [
    dict(r, **{k: 1}) for k in "price year_sold popular recession property_age".split()
]
for key, (a, b) in e.LIMITS.items():
    bad.extend(
        dict(r, **{key: x})
        for x in [None, True, str(a), np.nan, np.inf, -np.inf, a - 1, b + 1, a + 0.5]
    )
for key in e.CATEGORICAL:
    bad.extend(dict(r, **{key: x}) for x in ["", "unseen", None, 0])
for x in bad:
    try:
        e.predict_price(m, x)
    except ValueError:
        continue
    raise AssertionError(x)
print("Rejected invalid records", len(bad))
with TemporaryDirectory() as tmp:
    p = Path(tmp) / "model.joblib"
    for exc in [FileNotFoundError, ValueError]:
        try:
            e.load_model(p)
        except exc:
            p.write_bytes(b"wrong model")
        else:
            raise AssertionError("unexpected model loaded")
print("Missing and altered model rejected")
