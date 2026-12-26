"""03 · Measure generalization on shuffled and forward splits."""

import pandas as pd

import os
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from prepare_sales import out, fields, load_partitions
from model_pipelines import pipeline, recipes, metrics


def run_fold(kind, fold, inner, tr, va):
    assert tr.index.intersection(va.index).empty
    if kind == "time":
        assert tr.year_sold.max() < va.year_sold.min()
    scores, curves = [], []
    with threadpool_limits(limits=1):
        for name, options in recipes.items():
            for j in range(len(options)):
                model = pipeline(name, j).fit(tr[fields], tr.price)
                s = metrics(va.price, model.predict(va[fields]))
                train = mean_absolute_error(tr.price, model.predict(tr[fields]))
                scores.append(
                    dict(
                        kind=kind,
                        fold=fold,
                        inner=inner,
                        model=name,
                        recipe=j,
                        n_train=len(tr),
                        train_mae=train,
                        gap=s["mae"] - train,
                        **s,
                    )
                )
                if name == "Neural Network" and not inner:
                    nn = model[-1].regressor_
                    curves.extend(
                        [kind, fold, j, k, l, v]
                        for k, (l, v) in enumerate(
                            zip(nn.loss_curve_, nn.validation_scores_, strict=True), 1
                        )
                    )
    return scores, curves


def folds(data):
    return KFold(5, shuffle=True, random_state=1234).split(data)


# %% Run this chapter
if __name__ == "__main__":
    dev, _, _ = load_partitions(out)
    jobs = []
    for i, (a, b) in enumerate(folds(dev), 1):
        train = dev.iloc[a]
        jobs.append(("cv", i, 0, train, dev.iloc[b]))
        for h, (x, z) in enumerate(folds(train), 1):
            jobs.append(("cv", i, h, train.iloc[x], train.iloc[z]))
    for first, last in [
        (2001, 2002),
        (2003, 2004),
        (2005, 2006),
        (2007, 2009),
        (2010, 2012),
        (2013, 2016),
    ]:
        jobs.append(
            (
                "time",
                first,
                0,
                dev[dev.year_sold < first],
                dev[dev.year_sold.between(first, last)],
            )
        )
    runs = Parallel(n_jobs=int(os.getenv("CV_JOBS", "2")), verbose=5)(
        delayed(run_fold)(*j) for j in jobs
    )
    scores = pd.DataFrame([row for rows, _ in runs for row in rows])
    curves = pd.DataFrame(
        [row for _, rows in runs for row in rows],
        columns=["kind", "fold", "recipe", "epoch", "loss", "internal_r2"],
    )
    assert len(scores) == 540 and not scores.isna().any().any()
    scores.to_csv(out / "folds.csv", index=False)
    curves.to_csv(out / "learning_curves.csv", index=False)
    print(len(scores), "scores across", len(jobs), "splits")
    print(
        scores.query("kind=='cv' and inner==0 and recipe==0")
        .groupby("model")
        .mae.mean()
        .round(2)
    )
