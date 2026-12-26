from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

DATA = Path(__file__).resolve().parents[1] / "data/app"
BLUE = "#2269aa"
TEAL = "#268e94"
ORANGE = "#ce662e"


def style():
    st.html("""<style>
    .stMainBlockContainer{padding:3.7rem 3.5% 3rem;max-width:1450px}
    [data-testid=stHeader]{background:transparent}
    [data-testid=stSidebar]{width:250px!important;min-width:250px!important;border-right:1px solid #dae4ee}
    [data-testid=stSidebarUserContent]{padding:2.3rem 1.35rem}
    .brand,.eyebrow{font-size:12px;letter-spacing:2px;font-weight:750;color:#1769ab}
    .hero{background:linear-gradient(115deg,#0c3358,#1b5b91);border-radius:14px;position:relative;overflow:hidden;padding:23px 30px;color:white}
    .hero .eyebrow{color:#a5daf9}.hero strong{font-size:32px;display:block;margin:5px 0;letter-spacing:-1px}
    .hero span{color:#e0efff;font-size:15px}.hero img{position:absolute;right:1%;top:0;height:100%;width:32%}
    .hero>div{max-width:68%}
    [data-testid=stMetric], [data-testid=stVerticalBlockBorderWrapper]>div[style*="border: 1px"],[data-testid=stForm]{background:white;border-radius:12px}
    [data-testid=stMetric]{padding:14px 18px;border:1px solid #dce6f0}
    [data-testid=stMetricValue]{font-size:26px;font-weight:650;color:#15528b}
    h3{font-size:20px!important;letter-spacing:-.4px}
    .note{background:#e4eff9;border-left:4px solid #2269aa;padding:13px 17px;font-size:15px;border-radius:4px}
    .panel{background:#fff;border:1px solid #dce6ef;border-radius:12px;padding:17px 20px}
    .track{height:9px;background:#e7eef5;border-radius:6px;overflow:hidden;margin:6px 0 15px}
    .track div{height:100%;background:#2879bc}.small{font-size:14px;color:#486580}
    @media(max-width:800px){.hero img{display:none}.hero>div{max-width:100%}.hero strong{font-size:25px}}
    </style>""")


def hero(n, title, sub):
    import base64

    drawing = base64.b64encode(
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 150" fill="none" stroke="#97d4ff" stroke-width="1.35">
    <path opacity=".32" d="M0 124H340M12 46H330M45 16V144M138 10V147M296 12V145M10 88H340M200 14V140"/>
    <path d="M19 124H321M44 124V78L109 31L175 78V124M32 80L109 24L183 80M109 24H235L303 80H183M175 124H296V80M209 124V92H278V124M209 99H278M209 106H278M209 113H278M65 124V88H90V124M110 90H155V112H110ZM132 90V112M96 58H122V75H96ZM109 58V75M239 27V14H254V40"/>
    <path opacity=".6" d="M46 137H296M46 132V142M296 132V142M315 31V124M310 31H320M310 124H320"/>
    </svg>""".encode()
    ).decode()
    st.html(f"""<div class="hero"><div><div class="eyebrow">HOUSE PRICE PREDICTION &nbsp; / &nbsp; 0{n}</div>
    <strong>{title}</strong><span>{sub}</span></div>
    <img alt="" src="data:image/svg+xml;base64,{drawing}"></div>""")


def note(text):
    st.html(f'<div class="note">{text}</div>')


def metrics(items):
    for col, (k, v) in zip(st.columns(len(items)), items):
        col.metric(k, v)


def chart(fig, height=285):
    fig.update_layout(
        height=height,
        margin=dict(l=156 if height == 350 else 84, r=24, t=18, b=65),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#365573", size=12),
        legend=dict(orientation="h", y=-0.25, title_text=""),
    )
    fig.update_yaxes(gridcolor="#e4ebf2")
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def read(name):
    import numpy as np

    required = {
        "development": "price year_sold property_type beds baths sqft year_built insurance property_tax",
        "profile": "field dtype missing unique",
        "python_metrics": "field group model n mae rmse r2 bias median_ae p90_ae over under",
        "errors": "actual Forest residual",
        "comparison": "model cv_mae forward validation_mae cv_gap",
    }
    try:
        frame = pd.read_csv(DATA / f"{name}.csv")
        cols = required[name].split()
        if (
            frame.empty
            or not set(cols).issubset(frame)
            or frame[cols].isna().any().any()
        ):
            raise ValueError("Incomplete data")
        numeric = [
            k
            for k in cols
            if k not in ("field", "dtype", "property_type", "group", "model")
        ]
        if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
            raise ValueError("Invalid numbers")
        for key in numeric:
            frame[key] = pd.to_numeric(frame[key])
        if name == "development" and (
            frame.property_type.nunique() != 2 or frame.price.nunique() < 2
        ):
            raise ValueError("Incomplete filter data")
        if name == "python_metrics":
            keys = ["field", "group", "model"]
            required_groups = {
                "all": {"all"},
                "band": {"<300k", "300k–<450k", "450k–<600k", "600k+"},
                "property_type": {"Single-Family", "Apartment / Condo / Townhouse"},
            }
            expected = {
                (f, g, m)
                for f, groups in required_groups.items()
                for g in groups
                for m in ("Forest", "Mean", "Median")
            }
            if (
                set(frame[keys].itertuples(index=False, name=None)) != expected
                or frame.duplicated(keys).any()
                or (frame.n <= 0).any()
                or (frame.over + frame.under > frame.n).any()
                or (frame.loc[frame.model == "Median", "mae"] <= 0).any()
            ):
                raise ValueError("Invalid summary")
        if name == "comparison" and (
            frame.model.duplicated().any()
            or set(frame.model) != {"Linear", "Forest", "MLP", "Tree", "Mean", "Median"}
        ):
            raise ValueError("Incomplete comparison")
        return frame
    except (OSError, ValueError, OverflowError):
        st.error(
            f"Cannot read {name}.csv. Restore the matching file in data/app and reload this page."
        )
        st.stop()


def bars(items):
    lines = ""
    for label, value, frac in items:
        lines += f'<div class="small">{label}<b style="float:right">{value}</b></div><div class="track"><div style="width:{100 * frac}%"></div></div>'
    st.html('<div class="panel">' + lines + "</div>")
