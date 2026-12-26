from app.ui import *

scores = read("python_metrics")
errors = read("errors")
c = read("comparison")
overall = scores[scores.field == "all"].set_index("model")
r = overall.loc["Forest"]
if len(errors) != r.n:
    st.error(
        "The saved diagnostics and metrics have different sample counts. Restore the matching files."
    )
    st.stop()
hero(
    4,
    "Model performance",
    f"Compare the random forest and two constant baselines on {int(r.n):,} held-out sales.",
)
metrics(
    [
        ("Mean absolute error", f"${r.mae:,.0f}"),
        ("RMSE", f"${r.rmse:,.0f}"),
        ("R²", f"{r.r2:.3f}"),
        ("MAE reduction vs. median", f"{1 - r.mae / overall.loc['Median', 'mae']:.1%}"),
    ]
)
note(
    f"Median absolute error was ${r.median_ae:,.0f}. The 90th percentile was ${r.p90_ae:,.0f}. "
    "These figures describe the group and do not give an interval for one home."
)
st.subheader("Where estimates miss")
a, b = st.columns(2)
with a:
    st.markdown("**Actual vs. predicted**")
    f = px.scatter(
        errors,
        x="actual",
        y="Forest",
        opacity=0.68,
        labels={"actual": "Actual sale (USD)", "Forest": "Prediction (USD)"},
        color_discrete_sequence=[BLUE],
    )
    lo, hi = errors.actual.min(), errors.actual.max()
    f.add_shape(
        type="line", x0=lo, x1=hi, y0=lo, y1=hi, line=dict(color=ORANGE, dash="dash")
    )
    chart(f)
    st.caption("Above the diagonal, the model predicted too much.")
with b:
    view = st.radio(
        "Residual view",
        ["Distribution", "By prediction"],
        horizontal=True,
        label_visibility="collapsed",
    )
    labels = {"residual": "Actual minus predicted (USD)", "Forest": "Prediction (USD)"}
    if view == "Distribution":
        f = px.histogram(
            errors,
            x="residual",
            nbins=28,
            labels=labels,
            color_discrete_sequence=[TEAL],
        )
        f.add_vline(x=0, line_color=ORANGE)
    else:
        f = px.scatter(
            errors,
            x="Forest",
            y="residual",
            labels=labels,
            color_discrete_sequence=[TEAL],
        )
        f.add_hline(y=0, line_color=ORANGE)
    chart(f)
    sign = "−" if r.bias < 0 else ""
    st.caption(
        f"Negative residuals mean overestimation. Average residual was {sign}${abs(r.bias):,.0f}."
    )
st.subheader("Error by segment")
segment = st.radio(
    "Group by",
    ["Actual price", "Property type"],
    horizontal=True,
    label_visibility="collapsed",
)
part = scores[
    scores.field == ("band" if segment == "Actual price" else "property_type")
]


def table(df):
    st.dataframe(
        df.rename(
            columns={
                "group": "Group",
                "model": "Model",
                "n": "Sales",
                "mae": "MAE ($)",
                "rmse": "RMSE ($)",
                "over": "Over",
                "under": "Under",
                "r2": "R²",
            }
        ).round({"MAE ($)": 0, "RMSE ($)": 0, "R²": 3}),
        hide_index=True,
        width="stretch",
    )


table(part[part.model == "Forest"][["group", "n", "mae", "rmse", "over", "under"]])
if segment == "Actual price":
    band = part[part.model == "Forest"].set_index("group")
    low, high = band.loc["<300k"], band.loc["600k+"]
    note(
        f"{int(low.over)} of {int(low.n)} sales below $300k were overestimated. "
        f"{int(high.under)} of {int(high.n)} at $600k or more were underestimated. "
        "Groups use recorded sale prices."
    )
else:
    homes = part[part.model == "Forest"].set_index("group")
    note(
        f"Single-family MAE was ${homes.loc['Single-Family', 'mae']:,.0f}. "
        f"Apartment, condo and townhouse MAE was ${homes.loc['Apartment / Condo / Townhouse', 'mae']:,.0f}."
    )
with st.expander("Compare the forest with mean and median predictions"):
    table(overall.reset_index()[["model", "n", "mae", "rmse", "r2"]])
    table(part[["group", "model", "n", "mae", "rmse"]])
st.subheader("Why random forest?")
c["model"] = c.model.replace(
    {
        "Linear": "Linear regression",
        "Forest": "Random forest",
        "MLP": "Neural network",
        "Tree": "Decision tree",
        "Mean": "Mean dummy",
        "Median": "Median dummy",
    }
)
cv = c.loc[c.cv_mae.idxmin()]
forward = c.loc[c.forward.idxmin()]
st.write(
    f"{cv.model} led five-fold validation. {forward.model} also led all three time windows. "
    "Selection used development data only."
)
st.dataframe(
    c[["model", "cv_mae", "forward", "validation_mae", "cv_gap"]]
    .round(0)
    .rename(
        columns={
            "model": "Model",
            "cv_mae": "5-fold MAE ($)",
            "forward": "Forward MAE ($)",
            "cv_gap": "CV gap ($)",
            "validation_mae": "Validation MAE ($)",
        }
    ),
    hide_index=True,
    width="stretch",
)
with st.expander("How to read the metrics"):
    st.write(
        "MAE averages absolute dollar errors. RMSE gives large misses more weight. R² compares squared errors with predicting the evaluation mean. CV gap is validation MAE minus training MAE. The final split was random, so it does not establish performance in a future market."
    )
st.caption(
    "These results describe a reused historical split. Accuracy in a new market remains unverified."
)
