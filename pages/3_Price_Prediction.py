"""Editable historical examples and a single frozen inference path."""

from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app import inference as engine

from app.ui import hero, chart, metrics, BLUE, ORANGE, px, note
from app.explain import breakdown

hero(
    3,
    "Price prediction",
    "Edit a historical example to see how each input contributes to the estimate.",
)
st.caption("Historical sale prices in USD · Random Forest · 22 inputs · 200 trees")


@st.cache_resource
def resources(digest):
    model = engine.load_model()
    return model, engine.examples(model)


try:
    model, presets = resources(engine.DIGEST)
except (OSError, ValueError, KeyError, ImportError):
    st.error(
        "Cannot load the model or examples. Restore the original model and examples.csv, then restart the app."
    )
    st.stop()

options = engine.choices(model)
state = st.session_state


def reset_example():
    state.pop("last_prediction", None)
    state["form_version"] = state.get("form_version", 0) + 1


names = list(presets)
previous = state.get("active_example", names[1])
name = st.selectbox(
    "Start with an editable property",
    names,
    index=names.index(previous),
    key="example_picker",
    on_change=reset_example,
)
state["active_example"] = name
saved = state.get("last_prediction")
row = saved[0] if saved else presets[name]
version = state.get("form_version", 0)
st.caption(
    "Use whole numbers without commas. Only successful submissions carry over between pages. "
    "Changing or resetting the example clears the estimate."
)
labels = {
    "property_tax": "Monthly Property Tax (USD)",
    "insurance": "Monthly Insurance (USD)",
    "sqft": "Living area (sq ft)",
    "lot_size": "Lot size (sq ft)",
    "beds": "Bedrooms",
    "baths": "Bathrooms",
    "married": "Married (%)",
    "college_grad": "College graduates (%)",
    "num_schools": "Number of schools",
}
inputs = {}


def fields(names):
    columns = st.columns(3)
    for i, key in enumerate(names.split()):
        label = labels.get(key, key.replace("_", " ").capitalize())
        widget = dict(label=label, key=f"house_{version}_{key}")
        with columns[i % 3]:
            if key in options or key == "basement":
                values = [0, 1] if key == "basement" else list(options[key])
                inputs[key] = st.selectbox(
                    **widget,
                    options=values,
                    index=values.index(row[key]),
                    format_func=lambda v: {
                        0: "No",
                        1: "Yes",
                        "Missing": "Unknown / Not recorded",
                    }.get(v, v),
                )
            else:
                low, high = engine.LIMITS[key]
                inputs[key] = st.text_input(
                    **widget,
                    value=str(int(row[key])),
                    help=f"Whole number from {low} to {high}.",
                )


def parse_numbers(values):
    record = values.copy()
    for key, (low, high) in engine.LIMITS.items():
        if key == "basement":  # A Yes/No selector already returns 0 or 1.
            continue
        raw = record[key].strip()
        if not (
            raw.isascii()
            and raw.isdecimal()
            and len(raw) <= 12
            and low <= int(raw) <= high
        ):
            label = labels.get(key, key.replace("_", " ").capitalize())
            raise ValueError(f"{label} requires a whole number from {low} to {high}.")
        record[key] = int(raw)
    return record


with st.form("property"):
    st.subheader("Property characteristics")
    fields(
        "property_type beds baths sqft lot_size year_built basement exterior_walls roof"
    )
    fields("property_tax insurance")
    st.caption(
        "For an annual bill, divide by 12 and round to the nearest dollar. Use a tax bill and insurance quote available at listing."
    )
    with st.expander("Nearby amenities"):
        fields(
            "restaurants groceries nightlife cafes shopping entertainment sports num_schools"
        )
    with st.expander("Neighborhood demographics"):
        fields("median_age married college_grad")
    submit = st.form_submit_button("Estimate sale price", type="primary")
    st.form_submit_button("Reset to Example", on_click=reset_example)

if submit:
    try:
        record = parse_numbers(inputs)
        price = engine.predict_price(model, record)
        base, effects = breakdown(model, record, price)
    except (ValueError, ArithmeticError) as error:
        st.error(f"No new estimate. {error}")
        st.stop()
    saved = (record, price, base, effects)
    state["last_prediction"] = saved

if saved:
    inputs, price, base, effects = saved
    st.caption(
        f"Last successful submission · {inputs['property_type']} · "
        f"{inputs['beds']} beds · {inputs['baths']} baths · {inputs['sqft']:,} sq ft"
    )
    metrics(
        [
            ("Last estimate · USD", f"${price:,.0f}"),
            ("Mean tree root", f"${base:,.0f}"),
            ("Net contribution", f"{price - base:+,.0f} USD"),
        ]
    )
    st.subheader("Prediction explanation")
    st.caption(
        "Largest contributions along the decision paths, averaged across all trees. Blue raises the estimate, orange lowers it."
    )
    top = effects.head(8).sort_values()
    labels = [
        {
            "property_tax": "Monthly tax",
            "insurance": "Monthly insurance",
            "sqft": "Living area",
            "college_grad": "College graduates",
        }.get(k, k.replace("_", " ").title())
        for k in top.index
    ]
    fig = px.bar(
        x=top.values,
        y=labels,
        orientation="h",
        labels={"x": "Contribution (USD)", "y": ""},
    )
    fig.update_traces(
        marker_color=[BLUE if v >= 0 else ORANGE for v in top],
        text=[f"{x:+,.0f}" for x in top],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y} %{x:+,.2f} USD<extra></extra>",
    )
    fig.update_xaxes(
        range=[
            min(0, top.min()) - abs(top).max() * 0.28,
            max(0, top.max()) + abs(top).max() * 0.28,
        ]
    )
    chart(fig, 350)
    st.write(
        f"The other 14 inputs contribute {effects.iloc[8:].sum():+,.2f} USD together. The estimate uses all 22 inputs."
    )
    with st.expander("See all 22 contributions and the calculation"):
        st.write(
            "Start at each tree’s average training price. Follow this home to a leaf and assign each change in value to the input that split the node. Average these changes across 200 trees. The mean root value plus all 22 contributions equals the prediction before rounding. Split order and correlated features can affect the attribution."
        )
        st.dataframe(
            {
                "Input": effects.index.tolist(),
                "Value": [str(inputs[k]) for k in effects.index],
                "Contribution (USD)": effects.round(2).tolist(),
            },
            hide_index=True,
            width="stretch",
        )
    note(
        "These are model associations, not causal effects. Low-priced homes were often overestimated and expensive homes underestimated. This is a historical estimate, not a current appraisal. Submit again after edits."
    )
