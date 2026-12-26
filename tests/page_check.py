from streamlit.testing.v1 import AppTest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import inference as e

m = e.load_model()
presets = e.examples(m)
at = AppTest.from_file(
    str(e.ROOT / "pages/3_Price_Prediction.py"), default_timeout=20
).run()
assert not at.exception and not at.error
for name, r in presets.items():
    at.selectbox[0].select(name).run()
    assert not at.metric
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert at.metric[0].value == f"${e.predict_price(m, r):,.0f}"
    print(name, at.metric[0].value)
next(w for w in at.text_input if w.label == "Living area (sq ft)").set_value("4000")
at.button[0].click().run()
assert at.metric[0].value == f"${e.predict_price(m, dict(r, sqft=4000)):,.0f}"
print("Edited area 4000", at.metric[0].value)
from app.explain import breakdown

for record in presets.values():
    price = e.predict_price(m, record)
    base, terms = breakdown(m, record, price)
    assert len(terms) == 22 and abs(base + terms.sum() - price) < 1e-7
tax = next(w for w in at.text_input if w.label == "Monthly Property Tax (USD)")
tax.set_value("invalid")
at.button[0].click().run()
assert at.error and not at.metric and not at.exception
tax = next(w for w in at.text_input if w.label == "Monthly Property Tax (USD)")
tax.set_value("500")
at.button[0].click().run()
assert (
    at.metric[0].value
    == f"${e.predict_price(m, dict(r, sqft=4000, property_tax=500)):,.0f}"
)
print("Edited tax 500", at.metric[0].value)
insurance = next(w for w in at.text_input if w.label == "Monthly Insurance (USD)")
insurance.set_value("0")
at.button[0].click().run()
assert at.error and not at.metric and not at.exception
next(w for w in at.text_input if w.label == "Monthly Insurance (USD)").set_value("120")
at.button[0].click().run()
assert at.metric[0].value == "$410,351"
print("PASS insurance validation, recovery and estimate")
at.button[1].click().run()
assert not at.metric and not at.exception
print("PASS invalid tax, recovery, reset, 22 path contributions")
