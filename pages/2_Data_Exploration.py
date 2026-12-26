from app.ui import *

hero(
    2,
    "Data exploration",
    "Filter historical sales and compare prices across property types and years.",
)
d = read("development").rename(columns={"property_type": "Home"})
with st.sidebar:
    st.divider()
    st.subheader("Explore sales")
    types = sorted(d.Home.unique())
    selected = st.multiselect("Property type", types, default=types)
    lo, hi = int(d.price.min()), int(d.price.max())
    x, y = st.slider("Sale price (USD)", lo, hi, (lo, hi), format="$%d")
    bins = st.slider("Histogram bins", 5, 60, 25)
d = d[d.Home.isin(selected) & d.price.between(x, y)]
if d.empty:
    st.warning("No sales match. Select a property type or widen the price range.")
    st.stop()
metrics(
    [
        ("Matching sales", f"{len(d):,}"),
        ("Median price", f"${d.price.median():,.0f}"),
        ("Mean price", f"${d.price.mean():,.0f}"),
        ("Median area", f"{d.sqft.median():,.0f} ft²"),
    ]
)
a, b = st.columns(2)
colors = dict(color="Home", color_discrete_map={types[0]: TEAL, types[1]: BLUE})
with a:
    st.subheader("Sale price distribution")
    import numpy as np

    counts, edges = np.histogram(d.price, bins=bins)
    fig = px.bar(
        x=(edges[:-1] + edges[1:]) / 2,
        y=counts,
        labels={"x": "Price (USD)", "y": "Sales"},
        color_discrete_sequence=[BLUE],
    )
    fig.update_traces(
        hovertemplate="Bin midpoint $%{x:,.0f}<br>%{y} sales<extra></extra>"
    )
    chart(fig)
with b:
    st.subheader("Prices by property type")
    fig = px.box(d, x="Home", y="price", **colors, labels={"price": "Price (USD)"})
    fig.update_layout(showlegend=False, xaxis_title=None)
    chart(fig)
a, b = st.columns(2)
with a:
    st.subheader("Feature vs. sale price")
    fields = [k for k in d.select_dtypes("number") if k != "price"]
    field = st.selectbox(
        "Feature",
        fields,
        index=fields.index("property_tax"),
        format_func=lambda k: (
            "Monthly property tax (USD)"
            if k == "property_tax"
            else "Monthly insurance (USD)"
            if k == "insurance"
            else k.replace("_", " ").title()
        ),
        label_visibility="collapsed",
    )
    chart(
        px.scatter(
            d,
            x=field,
            y="price",
            opacity=0.52,
            **colors,
            labels={
                "price": "Price (USD)",
                field: "Monthly property tax (USD)"
                if field == "property_tax"
                else "Monthly insurance (USD)"
                if field == "insurance"
                else field.replace("_", " ").title(),
            },
        ),
        330,
    )
with b:
    st.subheader("Historical trend")
    st.caption("Hover over a year to check how many sales support its median.")
    t = d.groupby("year_sold").price.agg(["median", "size"]).reset_index()
    chart(
        px.line(
            t,
            x="year_sold",
            y="median",
            markers=True,
            hover_data=["size"],
            labels={
                "median": "Median price (USD)",
                "year_sold": "Year",
                "size": "Sales",
            },
            color_discrete_sequence=[BLUE],
        ),
        330,
    )
note(
    "Monthly tax and insurance have a correlation of 0.986 across the development sample. Compare each against sale price. The model assumes both monthly amounts are known at listing."
)
