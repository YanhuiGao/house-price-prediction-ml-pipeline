from app.ui import *

hero(
    1,
    "Data overview",
    "Follow each sale from the original records to the final evaluation.",
)
d = read("development")
p = read("profile")
metrics(
    [
        ("Original sales", "1,883"),
        ("Cleaned sales", "1,863"),
        ("Development", "1,304"),
        ("Final holdout", "280"),
    ]
)
a, b = st.columns(2)
with a:
    st.subheader("How the data was split")
    bars(
        [
            (k, f"{n:,}  ·  {n / 1863:.0%}", n / 1863)
            for k, n in [
                ("Development", 1304),
                ("Reserved validation", 279),
                ("Final holdout", 280),
            ]
        ]
    )
with b:
    st.subheader("Missing values before cleaning")
    bars(
        [
            (
                r.field.replace("_", " ").title(),
                f"{r.missing}  ·  {r.missing / 1883:.1%}",
                r.missing / 1883,
            )
            for r in p.sort_values("missing", ascending=False).itertuples()
            if r.missing
        ]
    )
note(
    "Cleaning removed 20 records. Only the development rows are available for interactive exploration. The model and two constant baselines were evaluated on 280 sales."
)
st.subheader("Explore the records")
preview, stats, quality, features = st.tabs(
    ["Data preview", "Summary statistics", "Missing values", "Feature information"]
)
with preview:
    n = st.slider("Development rows to display", 5, 100, 10, 5)
    st.dataframe(
        d[
            [
                "price",
                "year_sold",
                "property_type",
                "beds",
                "baths",
                "sqft",
                "year_built",
            ]
            + [
                k
                for k in d
                if k
                not in [
                    "price",
                    "year_sold",
                    "property_type",
                    "beds",
                    "baths",
                    "sqft",
                    "year_built",
                ]
            ]
        ].head(n),
        hide_index=True,
        width="stretch",
        height=265,
    )
with stats:
    st.caption("Development data only")
    st.dataframe(d.describe().T.round(2), width="stretch")
with quality:
    st.caption(
        "Original 1,883 sales. Missing basement values were coded as 0. Roof and exterior wall gaps became a separate Missing category."
    )
    st.dataframe(
        p[["field", "missing"]].sort_values("missing", ascending=False), hide_index=True
    )
with features:
    p["Model role"] = p.field.map(
        lambda k: (
            "Target" if k == "price" else "Excluded" if k == "year_sold" else "Input"
        )
    )
    st.dataframe(p, hide_index=True, width="stretch")
with st.expander("How do 22 inputs become 34 columns?"):
    st.write(
        "We assume the monthly tax and insurance quote are known at listing. The forest uses 19 numeric inputs and 15 indicators for three categorical fields. Sale year orders the time windows only."
    )
