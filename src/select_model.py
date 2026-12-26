"""04 · Rank the model families, check validation and save the pipeline."""

import pandas as pd
import numpy as np

import json, joblib
from threadpoolctl import threadpool_limits
from prepare_sales import fields, out, load_partitions
from model_pipelines import pipeline, recipes, metrics, families


def weighted(g, key):
    return np.average(g[key], weights=g.n)


def choose(g):
    loss = g.assign(total=g.mae * g.n).groupby("recipe").total.sum()
    return int(loss.idxmin())


# %% Run this chapter
if __name__ == "__main__":
    dev, validation, _ = load_partitions(out)
    info = json.loads((out / "preparation.json").read_text())
    scores = pd.read_csv(out / "folds.csv", float_precision="round_trip")
    assert len(scores) == 540
    summary = []
    picks = []
    for name in recipes:
        s = scores[scores.model == name]
        cv = s[s.kind == "cv"]
        time = s[s.kind == "time"]
        for policy in ["fixed", "search"] if len(recipes[name]) > 1 else ["fixed"]:
            rows = []
            for split in range(1, 6):
                block = cv[cv.fold == split]
                j = choose(block[block.inner > 0]) if policy == "search" else 0
                rows.append(block[(block.inner == 0) & (block.recipe == j)].iloc[0])
            for start in (2007, 2010, 2013):
                j = choose(time[time.fold < start]) if policy == "search" else 0
                rows.append(time[(time.fold == start) & (time.recipe == j)].iloc[0])
            selected = pd.DataFrame(rows)
            picks.append(selected.assign(policy=policy))
            a, t = selected.iloc[:5], selected.iloc[5:]
            assert a.n.sum() == 1304 and t.n.sum() == 719
            summary.append(
                dict(
                    model=name,
                    policy=policy,
                    recipe=choose(time) if policy == "search" else 0,
                    cv_mae=a.mae.mean(),
                    cv_sd=a.mae.std(),
                    cv_rmse=a.rmse.mean(),
                    cv_r2=a.r2.mean(),
                    cv_gap=a.gap.mean(),
                    forward_mae=weighted(t, "mae"),
                    forward_rmse=np.average(t.rmse**2, weights=t.n) ** 0.5,
                    forward_bias=weighted(t, "bias"),
                    w2007=t.mae.iloc[0],
                    w2010=t.mae.iloc[1],
                    w2013=t.mae.iloc[2],
                )
            )
    pd.concat(picks).to_csv(out / "selected_folds.csv", index=False)
    rank = pd.DataFrame(summary).sort_values(["forward_mae", "cv_mae", "policy"])
    rank.to_csv(out / "policies.csv", index=False)
    best = rank.drop_duplicates("model").set_index("model")
    winner = best.loc[best.index.isin(families)].index[0]
    info.update(
        winner=winner,
        settings=recipes[winner][int(best.loc[winner, "recipe"])],
        recipes=recipes,
    )
    print(best.round(3).to_string(), winner, flush=True)

    # %% Check validation predictions and save the selected pipeline
    valid = []
    with threadpool_limits(limits=1):
        for name, record in best.iterrows():
            fitted = pipeline(name, int(record.recipe)).fit(dev[fields], dev.price)
            valid.append(
                dict(
                    model=name,
                    **metrics(validation.price, fitted.predict(validation[fields])),
                )
            )
            if name == winner:
                info["encoded"] = list(fitted[0].get_feature_names_out())
                assert info["encoded"] == json.loads(
                    (out / "encoding.json").read_text()
                )
                joblib.dump(fitted, out / "house_price.joblib", compress=3)
                reload_model = joblib.load(out / "house_price.joblib")
                np.testing.assert_allclose(
                    fitted.predict(validation[fields]),
                    reload_model.predict(validation[fields]),
                    atol=1e-7,
                    rtol=0,
                )
    comparison = best.join(
        pd.DataFrame(valid).set_index("model").add_prefix("validation_")
    )
    comparison.to_csv(out / "comparison.csv")
    print(comparison.filter(regex="validation_(mae|rmse|r2)$").round(3))
    (out / "study.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
