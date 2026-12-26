"""05 · Score the locked pipeline and examine the residuals."""

import pandas as pd
import numpy as np

import joblib, json
from prepare_sales import root, out, fields, load_partitions
from model_pipelines import families, metrics


# %% Run this chapter
if __name__ == "__main__":
    dev, _, test = load_partitions(out)
    winner = json.loads((out / "study.json").read_text())["winner"]
    artifact = out / "house_price.joblib"
    if artifact.read_bytes() != (root / "models/listing_forest.joblib").read_bytes():
        raise ValueError(
            "The fitted file differs from the packaged model. Check the environment and data before evaluating."
        )
    reload_model = joblib.load(artifact)
    assert list(reload_model.feature_names_in_) == fields
    comparison = pd.read_csv(out / "comparison.csv", index_col=0)
    curves = pd.read_csv(out / "learning_curves.csv")
    result = test[["price", "property_type"]].rename(columns={"price": "actual"}).copy()
    result.index.name = "row_id"
    result[winner] = reload_model.predict(test[fields])
    result["Mean Dummy"] = dev.price.mean()
    result["Median Dummy"] = dev.price.median()
    result["residual"] = result.actual - result[winner]
    result["abs_error"] = result.residual.abs()
    result["band"] = pd.cut(
        result.actual,
        [-np.inf, 300000, 450000, 600000, np.inf],
        right=False,
        labels=["<300k", "300k-<450k", "450k-<600k", "600k+"],
    )
    table = []
    for label, groups in [
        ("all", [("all", result)]),
        ("band", result.groupby("band", observed=True)),
        ("type", result.groupby("property_type")),
    ]:
        for group, part in groups:
            for col in [winner, "Mean Dummy", "Median Dummy"]:
                table.append(
                    dict(
                        segment=label,
                        group=group,
                        model=col,
                        **metrics(part.actual, part[col].values),
                    )
                )
    test_scores = pd.DataFrame(table)
    result.to_csv(out / "predictions.csv")
    test_scores.to_csv(out / "test.csv", index=False)
    print(
        test_scores[(test_scores.model == winner) | (test_scores.segment == "all")]
        .round(3)
        .to_string(index=False)
    )

    # %% Plot the comparison
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams["text.parse_math"] = False
    blue, ink, teal, muted, amber = (
        "#1566af",
        "#123759",
        "#007870",
        "#4d687f",
        "#b45022",
    )
    comp = comparison.loc[comparison.index.isin(families)].sort_values("forward_mae")
    names = ["Neural net" if k == "Neural Network" else k for k in comp.index]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor="#f2f6fa")
    fig.subplots_adjust(
        left=0.097, right=0.965, top=0.788, bottom=0.111, wspace=0.23, hspace=0.44
    )

    def text(x, y, s, size, color=ink, bold=False):
        fig.text(
            x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal"
        )

    text(
        0.052,
        0.95,
        "HOUSE PRICE PREDICTION    /    22 LISTING INPUTS                                         1,304 DEVELOPMENT SALES     •     USD",
        12,
        blue,
        True,
    )
    text(0.052, 0.899, f"{winner} led the forward comparison", 25, ink, True)
    text(
        0.052,
        0.855,
        "Each model saw the same homes. Lower mean absolute error (MAE) indicates closer estimates.",
        14,
        muted,
    )
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink, length=0, pad=7, labelsize=11)
        ax.set_axisbelow(True)
    a, b, c, d = axes.flat
    a.set_title(
        "01   MAE by evaluation method",
        loc="left",
        pad=12,
        color=ink,
        weight="bold",
        fontsize=15,
    )
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.axis("off")
    for j, (col, title) in enumerate(
        zip(
            ["cv_mae", "forward_mae", "validation_mae"],
            ["5-fold", "Forward", "Validation"],
        )
    ):
        x = [0.54, 0.75, 0.975][j]
        a.text(x, 0.89, title, ha="right", color=muted, fontsize=12, weight="bold")
        for i, val in enumerate(comp[col]):
            a.text(
                x,
                0.70 - 0.19 * i,
                f"${val:,.0f}",
                ha="right",
                color=teal if val == comp[col].min() else ink,
                weight="bold" if val == comp[col].min() else "normal",
                fontsize=13,
            )
    for i, k in enumerate(comp.index):
        a.text(0.018, 0.70 - 0.19 * i, k, fontsize=12.5, color=ink)
        a.axhline(0.65 - 0.19 * i, color="#deebf4", lw=1)
    b.set_title(
        "02   MAE across successive time windows",
        loc="left",
        pad=12,
        color=ink,
        weight="bold",
        fontsize=15,
    )
    for k, color in zip(comp.index, [blue, teal, amber, "#7751a1"]):
        b.plot(
            range(3),
            comp.loc[k, ["w2007", "w2010", "w2013"]].astype(float) / 1000,
            marker="o",
            color=color,
            lw=2.6,
            label=k,
        )
    b.set_xticks(range(3), ["2007–09", "2010–12", "2013–16"])
    b.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:.0f}k"))
    b.grid(axis="y", color="#e3edf5")
    b.legend(fontsize=9, ncol=2, frameon=False, loc="upper center")
    b.set_ylim(top=b.get_ylim()[1] + (b.get_ylim()[1] - b.get_ylim()[0]) * 0.3)
    c.set_title(
        "03   Test predictions vs. sale prices",
        loc="left",
        pad=12,
        color=ink,
        weight="bold",
        fontsize=15,
    )
    c.scatter(result.actual / 1000, result[winner] / 1000, s=18, color=blue, alpha=0.55)
    c.plot([0, 850], [0, 850], ls="--", color=amber, label="Exact prediction")
    c.set(xlabel="Recorded price (USD thousands)", ylabel="Prediction (USD thousands)")
    c.legend(frameon=False)
    d.set_title(
        "04   Average signed error by sale price",
        loc="left",
        pad=12,
        color=ink,
        weight="bold",
        fontsize=15,
    )
    bands = test_scores[(test_scores.segment == "band") & (test_scores.model == winner)]
    vals = bands.bias / 1000
    d.bar(range(4), vals, color=[amber if v < 0 else teal for v in vals], width=0.59)
    d.axhline(0, color=muted)
    d.set_xticks(range(4), ["<$300k", "$300–450k", "$450–600k", "≥$600k"])
    d.set_ylim(min(vals) - 38, max(vals) + 38)
    d.set_yticks([])
    for i, v in enumerate(vals):
        d.text(
            i,
            v + (6 if v > 0 else -6),
            f"{v:+.1f}k",
            ha="center",
            va="bottom" if v > 0 else "top",
            weight="bold",
            color=ink,
        )
    d.set_xlabel(
        "Negative = overestimated     •     Positive = underestimated", labelpad=10
    )
    r = test_scores.iloc[0]
    text(
        0.06,
        0.032,
        f"280 historical test sales     /     MAE  ${r.mae:,.0f}      •      RMSE  ${r.rmse:,.0f}      •      R²  {r.r2:.3f}      •      Median absolute error  ${r.median_ae:,.0f}",
        14,
        ink,
        True,
    )
    fig.savefig(out / "House_22_Results.png", dpi=140)
    plt.close(fig)

    # %% Inspect the MLP's internal stopping sample
    history = curves.query("kind=='cv' and recipe==0 and fold==2")
    peak = history.loc[history.internal_r2.idxmax()]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.9), facecolor="#eff4fa")
    fig.subplots_adjust(left=0.074, right=0.958, top=0.75, bottom=0.21, wspace=0.2)
    fig.text(
        0.05,
        0.89,
        "Neural network   /   When should training stop?",
        size=19,
        weight="bold",
        color=ink,
    )
    for ax, column, title, col in zip(
        axs,
        ["loss", "internal_r2"],
        ["Scaled training loss", "Internal validation R²"],
        [blue, teal],
    ):
        ax.plot(history.epoch, history[column], lw=2.3, color=col)
        ax.axvline(peak.epoch, color=amber, ls="--")
        ax.scatter([peak.epoch], [peak[column]], color=amber, zorder=4)
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xticks([1, 25, 54, 75, 100, 135])
        ax.tick_params(length=0, pad=8, colors=ink)
        ax.set_xlabel("Epoch", color=ink)
    fig.text(
        0.05,
        0.043,
        "Fold 2    /    Internal R² peaked at epoch 54. Training loss continued to fall as validation performance weakened.",
        size=12,
        color=ink,
    )
    fig.savefig(out / "mlp.png", dpi=130)
    plt.close(fig)
