"""02 · Encode the listing fields and specify the estimators."""

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, r2_score

import json
from prepare_sales import numeric, cat, fields, out, load_partitions

# OLS is the unpenalized linear reference. Each nonlinear family has four recipes.
recipes = {
    "Linear Regression": [{}],
    "Decision Tree": [
        dict(max_depth=a, min_samples_split=b, min_samples_leaf=c)
        for a, b, c in [(4, 30, 1), (6, 10, 4), (8, 20, 10), (5, 20, 10)]
    ],
    "Random Forest": [
        dict(
            n_estimators=200,
            max_depth=a,
            min_samples_leaf=b,
            min_samples_split=c,
            max_features=f,
        )
        for a, b, c, f in [
            (20, 20, 2, 1.0),
            (16, 3, 8, 1.0),
            (16, 8, 8, 1.0),
            (16, 3, 8, 0.75),
        ]
    ],
    "Neural Network": [
        dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=r, n_iter_no_change=w)
        for h, a, r, w in [
            ((32, 16), 5.0, 0.003, 80),
            ((32, 16), 5.0, 0.005, 40),
            ((32, 16), 10.0, 0.005, 40),
            ((16,), 1.0, 0.005, 40),
        ]
    ],
    "Mean Dummy": [dict(strategy="mean")],
    "Median Dummy": [dict(strategy="median")],
}
families = list(recipes)[:4]


def pipeline(name, j):
    encoder = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat,
            ),
            ("year", "passthrough", ["year_built"]),
        ]
    )
    p = recipes[name][j]
    if name == "Linear Regression":
        return make_pipeline(encoder, StandardScaler(), LinearRegression())
    if name == "Decision Tree":
        estimator = DecisionTreeRegressor(random_state=1234, **p)
    elif name == "Random Forest":
        estimator = RandomForestRegressor(random_state=1234, n_jobs=1, **p)
    elif name == "Neural Network":
        net = MLPRegressor(random_state=123, max_iter=5000, early_stopping=True, **p)
        return make_pipeline(
            encoder,
            StandardScaler(),
            TransformedTargetRegressor(regressor=net, transformer=StandardScaler()),
        )
    else:
        estimator = DummyRegressor(**p)
    return make_pipeline(encoder, estimator)


def metrics(y, p):
    e = np.asarray(y) - p
    return dict(
        n=len(e),
        mae=np.mean(abs(e)),
        rmse=mean_squared_error(y, p) ** 0.5,
        r2=r2_score(y, p),
        bias=e.mean(),
        median_ae=np.median(abs(e)),
        p90_ae=np.quantile(abs(e), 0.9),
        under=int((e > 0).sum()),
        over=int((e < 0).sum()),
    )


# %% Run this chapter
if __name__ == "__main__":
    dev, _, _ = load_partitions(out)
    encoder = pipeline("Random Forest", 0)[0].fit(dev[fields])
    encoded = list(encoder.get_feature_names_out())
    assert len(fields) == 22 and len(encoded) == 34
    print(
        "Numeric:", len(numeric) + 1, "Categorical:", len(cat), "Encoded:", len(encoded)
    )
    print("Tax and insurance correlation:", dev.property_tax.corr(dev.insurance))
    print("Options per model:", {name: len(v) for name, v in recipes.items()})
    (out / "encoding.json").write_text(json.dumps(encoded, indent=2), encoding="utf-8")
