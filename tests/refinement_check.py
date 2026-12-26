"""Targeted Streamlit checks. All fault fixtures live in a temporary directory."""

import sys
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import ui, explain


def launch(page):
    at = AppTest.from_file(
        str(next((ROOT / "pages").glob(f"{page}_*"))), default_timeout=25
    ).run()
    assert not at.exception
    return at


with TemporaryDirectory() as tmp:
    folder = Path(tmp) / "app"
    shutil.copytree(ui.DATA, folder)
    with patch.object(ui, "DATA", folder):
        for n, filename in [
            (1, "profile"),
            (2, "development"),
            (4, "python_metrics"),
            (4, "errors"),
            (4, "comparison"),
        ]:
            file = folder / (filename + ".csv")
            original = file.read_bytes()
            for data in [None, b"", b"bad,columns\n1,2\n", b'a,b\n"broken', b"\xff"]:
                if data is None:
                    file.unlink()
                else:
                    file.write_bytes(data)
                at = launch(n)
                assert len(at.error) == 1 and file.name in at.error[0].value
            file.write_bytes(original)
            assert not launch(n).error
            print("PASS", filename, "5 faults + recovery")

        scores = ui.read("python_metrics")
        scores.loc[0, ["median_ae", "p90_ae", "bias"]] = [12345, 67890, 321]
        scores.loc[3, "over"] = 55
        scores.to_csv(folder / "python_metrics.csv", index=False)
        at = launch(4)
        # HTML panels and chart captions are generated from the temporary table.
        html = " ".join(x.proto.body for x in at.get("html"))
        assert all(s in html for s in ("12,345", "67,890", "55 of 78"))
        assert any("$321" in c.value for c in at.caption)
        at.radio[1].set_value("Property type").run()
        assert not at.exception and not at.error
        print("PASS dynamic metrics and property type switch")
at = launch(3)
at.button[0].click().run()
assert at.metric
with patch.object(
    explain, "breakdown", side_effect=ValueError("inconsistent contributions")
):
    at.button[0].click().run()
    assert at.error and not at.exception and not at.metric
at.button[0].click().run()
assert not at.error and at.metric[0].value == "$429,148"
print("PASS explanation failure + recovery")
