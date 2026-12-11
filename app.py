"""
Fraud Detection System - Streamlit app (v4)
===========================================
UI over artifacts/fraud_bundle.joblib. Imports the SAME fraud_features module used in training,
so there is no train/serve drift.

Design notes
------------
* Visual language: dark, hairline borders, one accent colour (Linear / Vercel style, the kind of
  rules getdesign.md collects in a DESIGN.md).
* Details from interfaces.dev "better-ui / better-typography": borders drawn as box-shadows,
  layered shadows, tabular numbers, balanced headings, short specific transitions, a pressed
  state on buttons, and respect for prefers-reduced-motion.
* React Bits ideas (aurora background, shiny/gradient text, blur-in text, count-up numbers,
  spotlight cards) re-implemented in plain CSS/JS, because Streamlit cannot run React components.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.base import BaseEstimator, ClassifierMixin

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import fraud_features as ff  # noqa: E402  (needed to unpickle the bundle)

warnings.filterwarnings("ignore")

BUNDLE_PATH = Path(os.environ.get("FRAUD_BUNDLE_PATH", APP_DIR / "artifacts" / "fraud_bundle.joblib"))
GITHUB = "https://github.com/Anamijames/MultiModel-Fraud-Detection-System"
LINKEDIN = "https://www.linkedin.com/in/anami-james-a-9bb092333/"
MAX_BATCH_ROWS = 50_000

st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="auto")

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
ACCENT, ACCENT_2 = "#8b7cf6", "#5eead4"
GOOD, BAD, WARN, INFO = "#34d399", "#f87171", "#fbbf24", "#60a5fa"
INK, MUTED, FAINT = "#e8eaed", "#9aa1ad", "#5b6270"
COLORWAY = [ACCENT, ACCENT_2, WARN, INFO, "#f472b6", GOOD]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{
  --bg:#08090c; --panel:#0e1015; --line:rgba(255,255,255,.08);
  --ink:#e8eaed; --muted:#9aa1ad; --faint:#5b6270; --accent:#8b7cf6; --accent-2:#5eead4;
  --good:#34d399; --bad:#f87171; --warn:#fbbf24;
  --r-outer:16px; --r-inner:10px;
  --ring:0 0 0 1px rgba(255,255,255,.07);
  --lift:0 1px 2px rgba(0,0,0,.45), 0 12px 32px -12px rgba(0,0,0,.6);
  --ease:cubic-bezier(.22,1,.36,1);
}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
  -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;}
.stApp{background:radial-gradient(1100px 520px at 12% -8%,rgba(139,124,246,.10),transparent 60%),
  radial-gradient(900px 480px at 100% 0%,rgba(94,234,212,.06),transparent 60%),var(--bg);}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:2.2rem;padding-bottom:4rem;max-width:1180px;}
h1,h2,h3,h4{letter-spacing:-.02em;text-wrap:balance;font-weight:600;color:var(--ink);}
p,li{text-wrap:pretty;}
.stApp :is(p,h1,h2,h3,h4,h5,h6,label,input,textarea,button,li,td,th,a){font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
[data-testid="stSliderThumbValue"],[data-testid="stSliderThumbValue"] p,[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"]{text-wrap:nowrap;white-space:nowrap;}
footer,#MainMenu{visibility:hidden;}
::selection{background:rgba(139,124,246,.35);}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--line);}
.brand{display:flex;align-items:center;gap:10px;margin:2px 4px 18px;font-weight:600;letter-spacing:-.01em;}
.brand .logo{width:30px;height:30px;border-radius:9px;display:grid;place-items:center;color:#fff;
  background:linear-gradient(135deg,var(--accent),#6d5ee8);box-shadow:var(--ring),0 6px 18px -6px rgba(139,124,246,.7);}
.brand small{display:block;color:var(--faint);font-weight:500;font-size:11px;letter-spacing:.02em;}
[data-testid="stSidebar"] [role="radiogroup"]{gap:2px;}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:8px 12px;border-radius:var(--r-inner);width:100%;
  transition:background-color .18s var(--ease);cursor:pointer;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.04);}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{display:none;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child{display:none;}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:rgba(139,124,246,.14);
  box-shadow:inset 0 0 0 1px rgba(139,124,246,.35);}
[data-testid="stSidebar"] [role="radiogroup"] label p{font-size:14px;font-weight:500;color:var(--muted);}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{color:var(--ink);}

/* ---------- hero (aurora + blur-in + shiny text) ---------- */
.hero{position:relative;overflow:hidden;border-radius:calc(var(--r-outer) + 6px);padding:44px 40px 36px;margin-bottom:18px;
  background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,.012));
  box-shadow:var(--ring),var(--lift);isolation:isolate;}
.hero .aurora{position:absolute;inset:-30%;z-index:-1;filter:blur(70px);opacity:.55;pointer-events:none;}
.hero .aurora i{position:absolute;border-radius:50%;}
.hero .aurora i:nth-child(1){width:46%;height:60%;left:6%;top:8%;background:rgba(139,124,246,.65);animation:drift1 18s ease-in-out infinite alternate;}
.hero .aurora i:nth-child(2){width:38%;height:52%;right:8%;top:0;background:rgba(94,234,212,.38);animation:drift2 22s ease-in-out infinite alternate;}
.hero .aurora i:nth-child(3){width:34%;height:46%;left:38%;bottom:4%;background:rgba(244,114,182,.28);animation:drift3 26s ease-in-out infinite alternate;}
@keyframes drift1{to{transform:translate(18%,10%) scale(1.15);}}
@keyframes drift2{to{transform:translate(-16%,14%) scale(1.1);}}
@keyframes drift3{to{transform:translate(10%,-14%) scale(1.2);}}
.eyebrow{display:inline-flex;align-items:center;gap:8px;padding:5px 12px;border-radius:999px;font-size:12px;font-weight:500;
  color:var(--muted);background:rgba(255,255,255,.04);box-shadow:var(--ring);}
.eyebrow b{background:linear-gradient(110deg,#9aa1ad 35%,#fff 50%,#9aa1ad 65%);background-size:220% 100%;
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:shine 3.4s linear infinite;}
@keyframes shine{from{background-position:120% 0;}to{background-position:-120% 0;}}
.hero h1{font-size:clamp(30px,5vw,52px);line-height:1.05;margin:16px 0 12px;font-weight:700;letter-spacing:-.035em;padding:0;}
.hero h1 .grad{background:linear-gradient(100deg,#c4b8ff 0%,var(--accent) 35%,var(--accent-2) 100%);
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.hero p{font-size:17px;line-height:1.6;color:var(--muted);max-width:760px;margin:0;}
.hero .chips{margin-top:20px;display:flex;flex-wrap:wrap;gap:8px;}
.chip{font-size:12px;font-weight:500;color:var(--muted);padding:5px 11px;border-radius:999px;background:rgba(255,255,255,.04);box-shadow:var(--ring);}
.blur-in{opacity:0;filter:blur(10px);transform:translateY(8px);animation:blurin .8s var(--ease) forwards;}
.d1{animation-delay:.05s}.d2{animation-delay:.18s}.d3{animation-delay:.3s}.d4{animation-delay:.42s}
@keyframes blurin{to{opacity:1;filter:blur(0);transform:none;}}

/* ---------- cards ---------- */
.card{background:linear-gradient(180deg,rgba(255,255,255,.028),rgba(255,255,255,.01));border-radius:var(--r-outer);
  padding:20px 22px;box-shadow:var(--ring),var(--lift);height:100%;}
.card h4{margin:0 0 8px;font-size:15px;padding:0;}
.card p,.card li{color:var(--muted);font-size:14px;line-height:1.65;margin:0;}
.card ul{margin:6px 0 0;padding-left:18px;}
.card a{color:var(--accent);text-decoration:none;}
.card a:hover{text-decoration:underline;}
.section-label{font-size:12px;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);margin:26px 0 10px;}
.note{border-radius:var(--r-inner);padding:12px 14px;font-size:13.5px;line-height:1.55;color:var(--muted);
  background:rgba(251,191,36,.06);box-shadow:inset 0 0 0 1px rgba(251,191,36,.22);}
.note b{color:var(--ink);}
.page-title{font-size:28px;font-weight:700;letter-spacing:-.03em;margin:0 0 4px;}
.page-sub{color:var(--muted);font-size:15px;margin:0 0 20px;max-width:760px;}
.kv{width:100%;border-collapse:collapse;font-size:14px;}
.kv,.kv tr,.kv td{border:0!important;background:transparent!important;}
.kv td{padding:9px 0;border-bottom:1px solid var(--line)!important;color:var(--muted);}
.kv td:last-child{text-align:right;color:var(--ink);font-variant-numeric:tabular-nums;}
.kv tr:last-child td{border-bottom:0!important;}
.pipeline{display:flex;flex-wrap:wrap;gap:8px;align-items:center;}
.step{font-size:12.5px;font-weight:500;color:var(--ink);padding:6px 11px;border-radius:var(--r-inner);background:rgba(139,124,246,.10);
  box-shadow:inset 0 0 0 1px rgba(139,124,246,.28);}
.arrow{color:var(--faint);font-size:12px;}

/* ---------- metric cards ---------- */
.kpi{border-radius:var(--r-outer);padding:16px 18px;background:linear-gradient(180deg,rgba(255,255,255,.03),rgba(255,255,255,.01));
  box-shadow:var(--ring),var(--lift);height:100%;transition:transform .25s var(--ease),box-shadow .25s var(--ease);}
.kpi:hover{transform:translateY(-2px);box-shadow:0 0 0 1px rgba(139,124,246,.35),var(--lift);}
.kpi .lbl{color:var(--faint);font-size:11.5px;text-transform:uppercase;letter-spacing:.09em;font-weight:600;}
.kpi .val{font-size:26px;font-weight:700;letter-spacing:-.03em;margin-top:6px;font-variant-numeric:tabular-nums;}
.kpi .sub{color:var(--muted);font-size:12.5px;margin-top:2px;}

/* ---------- verdict + meter ---------- */
.verdict{display:flex;align-items:center;gap:18px;padding:22px 24px;border-radius:var(--r-outer);animation:pop .5s var(--ease);}
.verdict.ok{background:linear-gradient(135deg,rgba(52,211,153,.16),rgba(52,211,153,.04));box-shadow:inset 0 0 0 1px rgba(52,211,153,.35),var(--lift);}
.verdict.mid{background:linear-gradient(135deg,rgba(251,191,36,.16),rgba(251,191,36,.04));box-shadow:inset 0 0 0 1px rgba(251,191,36,.35),var(--lift);}
.verdict.bad{background:linear-gradient(135deg,rgba(248,113,113,.2),rgba(248,113,113,.05));box-shadow:inset 0 0 0 1px rgba(248,113,113,.4),var(--lift);}
.verdict .badge{width:52px;height:52px;border-radius:14px;display:grid;place-items:center;flex:none;}
.verdict.ok .badge{background:rgba(52,211,153,.18);color:var(--good);}
.verdict.mid .badge{background:rgba(251,191,36,.18);color:var(--warn);}
.verdict.bad .badge{background:rgba(248,113,113,.2);color:var(--bad);}
.verdict .t{font-size:22px;font-weight:700;letter-spacing:-.02em;}
.verdict .s{color:var(--muted);font-size:13.5px;margin-top:2px;font-variant-numeric:tabular-nums;}
@keyframes pop{from{opacity:0;transform:scale(.97) translateY(6px);}to{opacity:1;transform:none;}}
.meter{position:relative;height:12px;border-radius:999px;background:rgba(255,255,255,.06);box-shadow:var(--ring);margin:18px 0 6px;}
.meter .fill{position:absolute;inset:0 auto 0 0;border-radius:999px;transition:width .7s var(--ease);}
.meter .thr{position:absolute;top:-5px;bottom:-5px;width:2px;background:#fff;border-radius:2px;opacity:.9;}
.meter-legend{display:flex;justify-content:space-between;font-size:11.5px;color:var(--faint);font-variant-numeric:tabular-nums;}

/* ---------- native widgets ---------- */
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:var(--r-inner);font-weight:600;
  border:0;box-shadow:var(--ring);background:rgba(255,255,255,.05);color:var(--ink);
  transition:transform .15s var(--ease),background-color .18s var(--ease),filter .18s var(--ease);}
.stButton>button:hover,.stDownloadButton>button:hover{background:rgba(255,255,255,.09);}
.stButton>button:active,.stDownloadButton>button:active,[data-testid="stFormSubmitButton"]>button:active{transform:scale(.97);}
[data-testid="stFormSubmitButton"]>button{background:linear-gradient(135deg,#9a8cff,#6d5ee8);color:#fff;
  box-shadow:0 0 0 1px rgba(255,255,255,.12) inset,0 8px 24px -8px rgba(109,94,232,.8);}
[data-testid="stFormSubmitButton"]>button:hover{filter:brightness(1.08);}
[data-testid="stForm"]{border:0;border-radius:var(--r-outer);padding:22px;background:linear-gradient(180deg,rgba(255,255,255,.028),rgba(255,255,255,.01));box-shadow:var(--ring),var(--lift);}
[data-testid="stExpander"]{border:0;border-radius:var(--r-inner);box-shadow:var(--ring);background:rgba(255,255,255,.015);}
[data-testid="stDataFrame"]{border-radius:var(--r-inner);overflow:hidden;box-shadow:var(--ring);}
[data-testid="stFileUploaderDropzone"]{border-radius:var(--r-outer);border:1px dashed rgba(139,124,246,.4);background:rgba(139,124,246,.04);}
div[data-baseweb="select"]>div,div[data-baseweb="input"],[data-testid="stNumberInput"] input{border-radius:var(--r-inner)!important;}

@media (max-width:640px){.hero{padding:30px 20px 26px;}.hero p{font-size:15px;}.card{padding:16px;}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}.blur-in{opacity:1;filter:none;transform:none;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def flat(markup: str) -> str:
    """Strip newlines + indentation so Markdown never turns HTML into a code block."""
    return re.sub(r"\n\s*", " ", markup).strip()


def html(markup: str) -> None:
    st.markdown(flat(markup), unsafe_allow_html=True)


def stretch(fn, *args, **kwargs):
    """Full-width element on both new (width='stretch') and older Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def style_fig(fig: go.Figure, height: int | None = None, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=MUTED, size=12), colorway=COLORWAY,
        margin=dict(l=8, r=8, t=56, b=8), height=height,
        title=dict(font=dict(size=14, color=INK), x=0, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        showlegend=legend, hoverlabel=dict(bgcolor="#14161d", bordercolor="rgba(255,255,255,.12)", font_color=INK),
        coloraxis_showscale=False,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.05)", zerolinecolor="rgba(255,255,255,.08)", linecolor="rgba(255,255,255,.08)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.05)", zerolinecolor="rgba(255,255,255,.08)", linecolor="rgba(255,255,255,.08)")
    return fig


def plot(fig: go.Figure, **kw) -> None:
    stretch(st.plotly_chart, style_fig(fig, **kw), config={"displayModeBar": False})


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(flat(f'<div class="kpi"><div class="lbl">{label}</div><div class="val">{value}</div>'
                      f'<div class="sub">{sub}</div></div>'), unsafe_allow_html=True)


def card(col, title: str, body: str) -> None:
    col.markdown(flat(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>'), unsafe_allow_html=True)


def page_header(title: str, sub: str) -> None:
    html(f'<div class="page-title">{title}</div><div class="page-sub">{sub}</div>')


def section(label: str) -> None:
    html(f'<div class="section-label">{label}</div>')


def get(obj: Any, key: str, default: Any = None):
    return obj[key] if isinstance(obj, dict) and key in obj else default


SHIELD = ('<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
          'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6l7-3z"/>{extra}</svg>')
ICON_OK = SHIELD.format(s=26, extra='<path d="M9 12l2 2 4-4"/>')
ICON_MID = SHIELD.format(s=26, extra='<path d="M12 8v4M12 15.5v.5"/>')
ICON_BAD = SHIELD.format(s=26, extra='<path d="M9.5 9.5l5 5M14.5 9.5l-5 5"/>')


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
class _ScorerWrapper(ClassifierMixin, BaseEstimator):
    """Same class the notebook defined. The notebook pickled it under the module name __main__, so
    it is registered there before unpickling. Needed ONLY for bundle['calibrated_ensemble']."""

    def __init__(self, score_fn):
        self.score_fn = score_fn

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.clip(np.ravel(self.score_fn(X)), 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


@st.cache_resource(show_spinner="Loading model bundle...")
def load_bundle(path: str):
    sys.modules["__main__"]._ScorerWrapper = _ScorerWrapper
    try:
        b = joblib.load(path)
    except FileNotFoundError:
        return None, f"Model file not found: {path}"
    except Exception as exc:
        return None, f"Could not load the model file ({type(exc).__name__}: {exc})"
    if not isinstance(b, dict) or "scorers" not in b:
        return None, "This bundle is from an older notebook. Re-run Fraud-Detection.ipynb."
    return b, None


bundle, load_error = load_bundle(str(BUNDLE_PATH))


def require_bundle() -> None:
    if bundle is None:
        st.error(f"{load_error}")
        st.info("Re-run **Fraud-Detection.ipynb**; it writes `artifacts/fraud_bundle.joblib` next to this file.")
        st.stop()


def threshold_value(model_name: str, key: str) -> float:
    row = get(get(bundle, "thresholds", {}), model_name, {})
    return float(row.get(key, 0.5)) if isinstance(row, dict) else 0.5


def blend_note() -> str | None:
    """If validation gave one model all the ensemble weight, say so (the 'Ensemble' is then that model)."""
    w = get(get(bundle, "meta", {}), "blend_weights", {})
    used = {k: v for k, v in w.items() if v and v > 0}
    if len(used) == 1:
        only = next(iter(used))
        return (f"The blend weights were chosen on the validation set and gave <b>{only} 100%</b>, so "
                f"“Ensemble” scores exactly like {only}. The other boosters are in the bundle but add nothing to the blend.")
    return None


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["Overview", "Data insights", "Model performance", "Live scoring", "Batch scoring", "About"]
with st.sidebar:
    html(f'<div class="brand"><div class="logo">{SHIELD.format(s=17, extra="")}</div>'
         '<div>Fraud Detection<small>IEEE-CIS · time-split · leakage-tested</small></div></div>')
    page = st.radio("Navigate", PAGES, label_visibility="collapsed", key="page")
    st.caption("Demo project, not a production risk engine.")


# --------------------------------------------------------------------------- #
# Hero + animated KPI strip (React Bits style: aurora, shiny text, blur-in, count-up, spotlight)
# --------------------------------------------------------------------------- #
def render_hero() -> None:
    n_feat = get(get(bundle, "meta", {}), "n_features_all", 460)
    html(f"""
    <div class="hero">
      <div class="aurora"><i></i><i></i><i></i></div>
      <span class="eyebrow blur-in d1"><b>Leakage-tested</b> · time-ordered evaluation</span>
      <h1 class="blur-in d2">Catch card fraud <span class="grad">before it clears.</span></h1>
      <p class="blur-in d3">End-to-end machine learning on the IEEE-CIS / Vesta e-commerce dataset: {n_feat} features,
      gradient-boosted models tuned on PR-AUC, honest metrics on a future hold-out, with live and batch scoring.</p>
      <div class="chips blur-in d4"><span class="chip">LightGBM</span><span class="chip">XGBoost</span><span class="chip">CatBoost</span>
      <span class="chip">Optuna</span><span class="chip">Streamlit</span><span class="chip">Plotly</span></div>
    </div>""")


def kpi_strip(items: list[dict]) -> None:
    cards = "".join(
        f'<div class="c"><div class="l">{i["label"]}</div>'
        f'<div class="v" data-val="{i["val"]}" data-dec="{i.get("dec", 0)}">0</div>'
        f'<div class="s">{i.get("sub", "")}</div></div>' for i in items)
    doc = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    *{{box-sizing:border-box}} body{{margin:0;padding:4px;font-family:Inter,system-ui,sans-serif;background:transparent}}
    .g{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
    .c{{position:relative;overflow:hidden;border-radius:16px;padding:16px 18px;color:#e8eaed;
        background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,.012));
        box-shadow:0 0 0 1px rgba(255,255,255,.08),0 1px 2px rgba(0,0,0,.45),0 12px 32px -12px rgba(0,0,0,.6);
        transition:transform .25s cubic-bezier(.22,1,.36,1)}}
    .c:hover{{transform:translateY(-2px)}}
    .c:before{{content:"";position:absolute;inset:0;opacity:0;transition:opacity .25s;pointer-events:none;
        background:radial-gradient(220px circle at var(--mx,50%) var(--my,50%),rgba(139,124,246,.22),transparent 70%)}}
    .c:hover:before{{opacity:1}}
    .l{{color:#5b6270;font-size:11.5px;text-transform:uppercase;letter-spacing:.09em;font-weight:600}}
    .v{{font-size:30px;font-weight:700;letter-spacing:-.03em;margin-top:6px;font-variant-numeric:tabular-nums}}
    .s{{color:#9aa1ad;font-size:12.5px;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
    @media (max-width:640px){{.g{{grid-template-columns:repeat(2,1fr);gap:8px}}.c{{padding:10px 12px}}.v{{font-size:21px;margin-top:2px}}.s{{display:none}}}}
    </style>
    <div class="g">{cards}</div>
    <script>
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const fmt = (n,d) => n.toLocaleString('en-US',{{minimumFractionDigits:d,maximumFractionDigits:d}});
    document.querySelectorAll('.v').forEach(el => {{
      const to = parseFloat(el.dataset.val), d = parseInt(el.dataset.dec), t0 = performance.now(), dur = 1100;
      if (reduce) {{ el.textContent = fmt(to,d); return; }}
      const tick = now => {{ const p = Math.min((now-t0)/dur,1), e = 1-Math.pow(1-p,3);
        el.textContent = fmt(to*e,d); if (p<1) requestAnimationFrame(tick); }};
      requestAnimationFrame(tick);
    }});
    document.querySelectorAll('.c').forEach(c => c.addEventListener('mousemove', e => {{
      const r = c.getBoundingClientRect(); c.style.setProperty('--mx',(e.clientX-r.left)+'px'); c.style.setProperty('--my',(e.clientY-r.top)+'px');
    }}));
    </script>"""
    if hasattr(st, "iframe"):          # components.html is deprecated in recent Streamlit; st.iframe also auto-sizes
        st.iframe(doc, height="content")
    else:
        components.html(doc, height=132)


def best_test_row():
    """Ensemble at the max-F1 point if present, else the best PR-AUC row."""
    m = pd.DataFrame(bundle["metrics"])
    ens = m[m["Model"].str.contains("Ensemble", case=False) & m["Operating point"].str.contains("F1", case=False)]
    return ens.iloc[0] if len(ens) else m.sort_values("PR-AUC", ascending=False).iloc[0]


# =========================================================================== #
# PAGES
# =========================================================================== #
if page == "Overview":
    render_hero()
    meta = get(bundle, "meta", {})
    n_total = meta.get("n_train", 0) + meta.get("n_val", 0) + meta.get("n_test", 0) or 590540
    if bundle is not None:
        best = None
        try:
            best = best_test_row()
        except Exception:
            pass
        items = [dict(label="Transactions", val=n_total, sub=f"{100 * meta.get('fraud_rate_train', 0):.2f}% fraud (train)"),
                 dict(label="Features", val=meta.get("n_features_all", 0), sub=f"{meta.get('n_features_selected', '?')} used by full models")]
        if best is not None:
            items += [dict(label="Test ROC-AUC", val=round(float(best["ROC-AUC"]), 3), dec=3, sub=str(best["Model"])),
                      dict(label="Test PR-AUC", val=round(float(best["PR-AUC"]), 3), dec=3, sub="the metric that matters here")]
        else:
            items += [dict(label="Split", val=70, sub="70 / 15 / 15, time-ordered"), dict(label="Models", val=5, sub="LR · RF · LGBM · XGB · Cat")]
        kpi_strip(items)
    else:
        st.warning(load_error)

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        html("""<div class="card"><h4>The problem</h4>
        <p>Only about 3.5% of transactions are fraud, so a model that always says “legit” is 96.5% accurate and useless.
        The goal is to <b style="color:#e8eaed">rank</b> risky transactions so a small review team catches as much fraud as possible
        while flagging as few genuine payments as possible. That is why this app reports PR-AUC, precision and recall rather than accuracy.</p></div>""")
        html("""<div class="card" style="margin-top:14px"><h4>Approach</h4><ul>
        <li><b style="color:#e8eaed">Time-ordered split</b> on <code>TransactionDT</code>: train on the past, test on the future</li>
        <li><b style="color:#e8eaed">Rich features</b>: time, e-mail / browser / OS parts, frequency counts and per-client aggregates</li>
        <li><b style="color:#e8eaed">LightGBM, XGBoost, CatBoost</b> tuned with Optuna on PR-AUC, then blended</li>
        <li><b style="color:#e8eaed">Class weights and a tuned threshold</b> instead of SMOTE</li></ul></div>""")
    with right:
        html(f"""<div class="card"><h4>Dataset</h4><table class="kv">
        <tr><td>Source</td><td>Kaggle · IEEE-CIS (Vesta)</td></tr>
        <tr><td>Rows</td><td>{n_total:,}</td></tr>
        <tr><td>Raw columns</td><td>434</td></tr>
        <tr><td>Target</td><td>isFraud (binary)</td></tr>
        <tr><td>Fraud rate</td><td>~3.5%</td></tr></table></div>""")
        html("""<div class="card" style="margin-top:14px"><h4>Pipeline</h4><div class="pipeline">
        <span class="step">Load</span><span class="arrow">→</span><span class="step">Time split</span><span class="arrow">→</span>
        <span class="step">Features (train-fit)</span><span class="arrow">→</span><span class="step">Baselines</span><span class="arrow">→</span>
        <span class="step">Ablation + top-K</span><span class="arrow">→</span><span class="step">Optuna</span><span class="arrow">→</span>
        <span class="step">Blend</span><span class="arrow">→</span><span class="step">Thresholds on val</span><span class="arrow">→</span>
        <span class="step">One-time test</span><span class="arrow">→</span><span class="step">Bundle</span></div></div>""")

    section("How leakage is prevented")
    c1, c2, c3 = st.columns(3, gap="medium")
    card(c1, "Time, not shuffle", "The test set is the most recent 15% of transactions, so nothing from the future can reach the model during training.")
    card(c2, "Fit on train only", "Category lists, frequency counts and client statistics are learned from training rows. "
             "Training rows use leave-one-out counts so they look like unseen rows.")
    card(c3, "Test touched once", "Early stopping, tuning, blend weights and thresholds all use the validation split. "
             "The test split is only used to report results.")

elif page == "Data insights":
    require_bundle()
    meta, eda = bundle["meta"], get(bundle, "eda", {})
    page_header("Data insights", f"What fraud looks like in the held-out test split ({meta.get('n_test', 0):,} most recent transactions).")
    if not eda:
        st.info("No EDA tables in this bundle. Re-run the notebook (section 15) to export `bundle['eda']`.")
    else:
        c1, c2 = st.columns(2, gap="medium")
        if "class_balance" in eda:
            cb = pd.Series(eda["class_balance"], name="count").rename_axis("isFraud").reset_index()
            cb["isFraud"] = cb["isFraud"].map({0: "Legit", 1: "Fraud"}).fillna(cb["isFraud"])
            with c1:
                fig = px.bar(cb, x="isFraud", y="count", color="isFraud", title="Class balance",
                             color_discrete_map={"Legit": INFO, "Fraud": BAD})
                fig.update_traces(marker_line_width=0)
                fig.update_xaxes(title=None)
                plot(fig, height=320, legend=False)
        if "fraud_by_dow" in eda:
            s = pd.Series(eda["fraud_by_dow"]).sort_index()
            with c2:
                fig = px.bar(x=s.index, y=s.values * 100, title="Fraud rate by day index (%)", labels={"x": "Day index", "y": "%"})
                fig.update_traces(marker_color=ACCENT, marker_line_width=0)
                plot(fig, height=320, legend=False)
        if "fraud_by_hour" in eda:
            s = pd.Series(eda["fraud_by_hour"]).sort_index()
            fig = px.area(x=s.index, y=s.values * 100, title="Fraud rate by hour of day (%)", labels={"x": "Hour", "y": "%"})
            fig.update_traces(line=dict(width=3, color=ACCENT), fillcolor="rgba(139,124,246,.15)", mode="lines+markers")
            plot(fig, height=320, legend=False)
        c3, c4 = st.columns(2, gap="medium")
        if "amt_hist" in eda:
            h = pd.DataFrame(eda["amt_hist"])
            h["Class"] = h["isFraud"].map({0: "Legit", 1: "Fraud"})
            with c3:
                fig = px.bar(h, x="bin", y="count", color="Class", barmode="overlay", title="Transaction amount (log-binned)",
                             color_discrete_map={"Legit": INFO, "Fraud": BAD})
                fig.update_traces(marker_line_width=0, opacity=.85)
                fig.update_xaxes(showticklabels=False, title=None)
                plot(fig, height=340)
        if "fraud_by_email" in eda:
            d = pd.DataFrame(eda["fraud_by_email"]).sort_values("fraud_rate", ascending=False).head(12).sort_values("fraud_rate")
            with c4:
                fig = px.bar(d, x=d["fraud_rate"] * 100, y="domain", orientation="h", title="Riskiest purchaser e-mail domains (%)",
                             labels={"x": "%", "domain": ""})
                fig.update_traces(marker_color=BAD, marker_line_width=0)
                plot(fig, height=340, legend=False)

elif page == "Model performance":
    require_bundle()
    meta = bundle["meta"]
    metrics = pd.DataFrame(bundle["metrics"])
    page_header("Model performance", f"Evaluated on the most recent {meta.get('n_test', 0):,} transactions. They were never used "
                                     "for training, tuning or threshold selection.")
    note = blend_note()
    if note:
        html(f'<div class="note"><b>Heads-up.</b> {note}</div>')
        st.write("")

    point = st.radio("Operating point", list(metrics["Operating point"].unique()), horizontal=True)
    view = metrics[metrics["Operating point"] == point].sort_values("PR-AUC", ascending=False)
    top = view.iloc[0]
    k1, k2, k3, k4 = st.columns(4, gap="small")
    kpi(k1, "Best model", str(top["Model"]), f"by PR-AUC · {point}")
    kpi(k2, "PR-AUC", f"{top['PR-AUC']:.3f}", "precision–recall area")
    kpi(k3, "Precision", f"{top['Precision']:.1%}", "flagged that were fraud")
    kpi(k4, "Recall", f"{top['Recall']:.1%}", "fraud that got flagged")

    num_cols = ["Threshold", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]
    section("All models")
    stretch(st.dataframe, view[["Model"] + num_cols + ["TP", "FP", "FN", "TN"]],
            column_config={c: st.column_config.NumberColumn(format="%.3f") for c in num_cols}, hide_index=True)

    fig = px.bar(view, x="Model", y=["F1", "Precision", "Recall", "ROC-AUC"], barmode="group", title=f"Test metrics ({point})", color_discrete_sequence=COLORWAY)
    fig.update_yaxes(range=[0, 1], title=None)
    fig.update_xaxes(title=None)
    fig.update_traces(marker_line_width=0)
    plot(fig, height=380)

    curves = get(bundle, "curves", {})
    c1, c2 = st.columns(2, gap="medium")
    if "pr" in curves:
        fig = px.line(pd.DataFrame(curves["pr"]), x="recall", y="precision", color="model", title="Precision–recall (test)", color_discrete_sequence=COLORWAY)
        fig.update_traces(line=dict(width=2.2))
        with c1:
            plot(fig, height=360)
    if "roc" in curves:
        fig = px.line(pd.DataFrame(curves["roc"]), x="fpr", y="tpr", color="model", title="ROC (test)", color_discrete_sequence=COLORWAY)
        fig.update_traces(line=dict(width=2.2))
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color=FAINT))
        with c2:
            plot(fig, height=360)

    if "pr" in curves:
        section("Threshold explorer")
        st.caption("Move the threshold to see the precision / recall trade-off on the test set. Scores rank risk; they are not calibrated probabilities.")
        pr = pd.DataFrame(curves["pr"])
        models = sorted(pr["model"].unique())
        model = st.selectbox("Model", models, index=models.index("Ensemble") if "Ensemble" in models else 0)
        prm = pr[pr["model"] == model]
        lo, hi = float(prm["threshold"].min()), float(prm["threshold"].max())
        thr = st.slider("Threshold", lo, hi, min(max(threshold_value(model, "f1"), lo), hi), step=max((hi - lo) / 500, 1e-4), format="%.3f")
        row = prm.iloc[(prm["threshold"] - thr).abs().argmin()]
        f1 = 2 * row["precision"] * row["recall"] / max(row["precision"] + row["recall"], 1e-9)
        a, b_, c = st.columns(3, gap="small")
        kpi(a, "Precision", f"{row['precision']:.3f}")
        kpi(b_, "Recall", f"{row['recall']:.3f}")
        kpi(c, "F1", f"{f1:.3f}")

    abl = get(bundle, "ablation", [])
    if abl:
        section("Do the extra features help? (ablation)")
        st.caption("Same LightGBM settings, three feature sets. Client (UID) features are kept only if they improve validation PR-AUC.")
        stretch(st.dataframe, pd.DataFrame(abl), hide_index=True)

    imp = get(bundle, "importance", {})
    if imp:
        section("Top features (share of total gain)")
        s = pd.Series(imp).sort_values().tail(20)
        fig = px.bar(x=s.values, y=s.index, orientation="h", labels={"x": "share of gain", "y": ""})
        fig.update_traces(marker_color=ACCENT, marker_line_width=0)
        plot(fig, height=520, legend=False)

elif page == "Live scoring":
    require_bundle()
    builder, model_name = bundle["builder"], bundle["demo_model"]
    scorer = bundle["scorers"][model_name]
    page_header("Live scoring", "Fill in a transaction, or load a real one from the held-out test sample, and see how the compact model reads it.")
    html(f'<div class="note"><b>About this form.</b> It uses the <b>{model_name}</b> model, which only sees the '
         f'{bundle["meta"].get("n_features_compact", 32)} fields a person can type. The full models use '
         f'{bundle["meta"].get("n_features_selected", 200)} features (including per-client history), so use <b>Batch scoring</b> for the strongest results.</div>')

    CATS = {"product": "ProductCD", "device": "DeviceType", "card4": "card4", "card6": "card6", "pemail": "P_emaildomain", "remail": "R_emaildomain"}
    NUMS = {"amount": "TransactionAmt", "dist1": "dist1", "card1": "card1", "card2": "card2", "card3": "card3", "card5": "card5",
            "addr1": "addr1", "addr2": "addr2", "C1": "C1", "C2": "C2", "C6": "C6", "C11": "C11", "C13": "C13", "C14": "C14",
            "D1": "D1", "D4": "D4", "D10": "D10", "D15": "D15"}

    @st.cache_resource(show_spinner=False)
    def build_presets(_bundle):
        """Pick real held-out transactions (from the bundle's sample) the compact model clears / flags / misses."""
        sr = _bundle["sample_rows"].copy()
        sr["hour"] = (sr["TransactionDT"] // 3600) % 24
        s = _bundle["scorers"][_bundle["demo_model"]].predict(_bundle["builder"].transform(sr))
        thr = float(_bundle["thresholds"][_bundle["demo_model"]]["f1"])
        y = sr["isFraud"].to_numpy()
        legit, fraud = np.where(y == 0)[0], np.where(y == 1)[0]
        out = {}
        if len(legit):
            out["Typical legitimate"] = sr.iloc[legit[np.argsort(np.abs(s[legit] - np.median(s[legit])))[0]]]
        caught = fraud[s[fraud] >= thr]
        if len(caught):
            out["Fraud the model flags"] = sr.iloc[caught[np.argsort(-s[caught])[min(1, len(caught) - 1)]]]
        missed = fraud[s[fraud] < thr]
        if len(missed):
            out["Fraud the model misses"] = sr.iloc[missed[np.argsort(-s[missed])[0]]]
        return out

    def level_or_none(col, value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        v = str(value).strip().lower()
        return v if v in builder.cat_levels_[col] else ff.OTHER_LEVEL

    def num_or_none(value):
        return None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)

    def apply_preset(row: pd.Series) -> None:
        for k, col in CATS.items():
            st.session_state[f"f_{k}"] = level_or_none(col, row.get(col))
        for k, col in NUMS.items():
            st.session_state[f"f_{k}"] = num_or_none(row.get(col))
        st.session_state["f_hour"] = int((row["TransactionDT"] // 3600) % 24)

    DEFAULTS = {"f_amount": 120.0, "f_hour": 14, "f_product": "w", "f_device": None, "f_dist1": None, "f_card1": 9500.0, "f_card2": 321.0,
                "f_card3": 150.0, "f_card4": "visa", "f_card5": 226.0, "f_card6": "debit", "f_addr1": 299.0, "f_addr2": 87.0,
                "f_pemail": "gmail.com", "f_remail": None}
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    for k in NUMS:
        st.session_state.setdefault(f"f_{k}", None)

    presets = build_presets(bundle)
    if presets:
        section("Start from a real example")
        cols = st.columns(len(presets), gap="small")
        for col, (label, prow) in zip(cols, presets.items()):
            with col:
                stretch(st.button, label, key=f"preset_{label}", on_click=apply_preset, args=(prow,))
        st.caption("Real, anonymised transactions from the held-out test sample. The “misses” example is there on purpose: the model is not perfect.")

    def level_select(label, col, key, upper=False):
        options = [None] + list(builder.cat_levels_[col]) + [ff.OTHER_LEVEL]
        if st.session_state.get(key) not in options:
            st.session_state[key] = None
        return st.selectbox(label, options, key=key, format_func=lambda v: "Unknown" if v is None else (v.upper() if upper else v))

    def num(label, key, step=1.0, fmt="%.0f"):
        return st.number_input(label, min_value=0.0, step=step, format=fmt, key=key, value=None, placeholder="unknown")

    section("Transaction details")
    with st.form("live"):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown("##### Transaction")
            amount = num("Amount (USD)", "f_amount", 10.0, "%.2f")
            hour = st.slider("Hour of day", 0, 23, key="f_hour")
            product = level_select("Product code", "ProductCD", "f_product", upper=True)
            device = level_select("Device type", "DeviceType", "f_device")
            dist1 = num("Distance (dist1)", "f_dist1")
        with c2:
            st.markdown("##### Card")
            card1 = num("card1", "f_card1")
            card2 = num("card2", "f_card2")
            card3 = num("card3", "f_card3")
            card4 = level_select("Card network", "card4", "f_card4")
            card5 = num("card5", "f_card5")
            card6 = level_select("Card type", "card6", "f_card6")
        with c3:
            st.markdown("##### Address & e-mail")
            addr1 = num("addr1 (region)", "f_addr1")
            addr2 = num("addr2 (country)", "f_addr2")
            p_email = level_select("Purchaser e-mail domain", "P_emaildomain", "f_pemail")
            r_email = level_select("Recipient e-mail domain", "R_emaildomain", "f_remail")
        with st.expander("Behaviour counters (Vesta-anonymised, optional)"):
            st.caption("C = counts of addresses / cards linked to the payment, D = days since earlier events. Leave blank if unknown. "
                       "The model leans on these heavily, which is why a plain form struggles to look risky without them.")
            e = st.columns(5, gap="small")
            C1, C2, C6, C11, C13 = (num(n, f"f_{n}") for n in ("C1", "C2", "C6", "C11", "C13"))
            C14, D1, D4, D10, D15 = (num(n, f"f_{n}") for n in ("C14", "D1", "D4", "D10", "D15"))

        target_recall = bundle.get("target_recall", 0.80)
        thr_mode = st.radio("Decision threshold", ["Balanced (max F1)", f"High recall (≥ {target_recall:.0%})"], horizontal=True)
        submitted = stretch(st.form_submit_button, "Score this transaction")

    if submitted:
        threshold = threshold_value(model_name, "f1" if thr_mode.startswith("Balanced") else "recall")
        raw = {"TransactionAmt": amount, "hour": hour, "ProductCD": product, "DeviceType": device, "dist1": dist1 or None,
               "card1": card1, "card2": card2, "card3": card3, "card4": card4, "card5": card5, "card6": card6,
               "addr1": addr1, "addr2": addr2, "P_emaildomain": p_email, "R_emaildomain": r_email,
               "C1": C1, "C2": C2, "C6": C6, "C11": C11, "C13": C13, "C14": C14, "D1": D1, "D4": D4, "D10": D10, "D15": D15}
        row = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in raw.items()}])
        X = builder.transform(row)
        score = float(np.ravel(scorer.predict(X))[0])
        level = ff.risk_level(score, threshold)
        cls, icon, title = {"HIGH": ("bad", ICON_BAD, "Fraud likely"), "MEDIUM": ("mid", ICON_MID, "Needs a second look"),
                            "LOW": ("ok", ICON_OK, "Looks legitimate")}[level]
        section("Result")
        html(f'<div class="verdict {cls}"><div class="badge">{icon}</div><div><div class="t">{title}</div>'
             f'<div class="s">Risk score {score:.3f} · decision threshold {threshold:.3f} · risk level {level}</div></div></div>')
        color = {"bad": BAD, "mid": WARN, "ok": GOOD}[cls]
        html(f'<div class="meter"><div class="fill" style="width:{max(min(score, 1), 0.01) * 100:.1f}%;background:{color}"></div>'
             f'<div class="thr" style="left:{min(threshold, 1) * 100:.1f}%"></div></div>'
             '<div class="meter-legend"><span>0</span><span>white line = decision threshold</span><span>1</span></div>')

        # Why? LightGBM per-feature contributions (SHAP-style, in log-odds)
        try:
            contrib = scorer.model.predict(X[scorer.features], pred_contrib=True)[0][:-1]
            c = pd.Series(contrib, index=scorer.features)
            c = c[c.abs() > 1e-6]
            c = c.reindex(c.abs().sort_values(ascending=False).head(10).index).sort_values()
            if len(c):
                section("What drove this score")
                st.caption("Contribution of each input to the model's log-odds: red pushes towards fraud, green towards legitimate. "
                           "A blank input counts as “unknown”, which the model also treats as a signal.")
                fig = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h", marker_color=[BAD if v > 0 else GOOD for v in c.values]))
                fig.update_xaxes(title="log-odds contribution")
                plot(fig, height=360, legend=False)
        except Exception:
            pass

elif page == "Batch scoring":
    require_bundle()
    page_header("Batch scoring", "Score a CSV with the full models. This is the strongest path: it uses about 200 features, including per-client history.")
    st.caption(f"Use the original IEEE-CIS column names (TransactionAmt, ProductCD, card1…, V1–V339, id_01…). Identity columns are optional. Up to {MAX_BATCH_ROWS:,} rows.")
    sample = get(bundle, "sample_rows")
    c1, c2 = st.columns([1, 1], gap="medium")
    with c1:
        up = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    with c2:
        if sample is not None:
            if stretch(st.button, "Score the built-in sample (500 held-out transactions)"):
                st.session_state["use_sample"] = True
            stretch(st.download_button, "Download that sample as CSV", sample.to_csv(index=False).encode(),
                    file_name="sample_transactions.csv", mime="text/csv")
    model_names = list(bundle["scorers"].keys())
    default_model = bundle.get("default_model", "Ensemble")
    m1, m2 = st.columns(2, gap="medium")
    model_choice = m1.selectbox("Model", model_names, index=model_names.index(default_model) if default_model in model_names else 0)
    target_recall = bundle.get("target_recall", 0.80)
    thr_mode = m2.radio("Threshold", ["Balanced (max F1)", f"High recall (≥ {target_recall:.0%})"], horizontal=True)
    threshold = threshold_value(model_choice, "f1" if thr_mode.startswith("Balanced") else "recall")

    raw, from_sample = None, False
    if up is not None:
        st.session_state["use_sample"] = False
        raw = pd.read_csv(up)
    elif st.session_state.get("use_sample") and sample is not None:
        raw, from_sample = sample.copy(), True

    if raw is not None:
        try:
            out = ff.batch_score(bundle, raw, model_choice, threshold, max_rows=MAX_BATCH_ROWS)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        out["risk_level"] = [ff.risk_level(s, threshold) for s in out["fraud_score"]]
        if model_choice == "Ensemble" and "calibrated_ensemble" in bundle:
            try:
                out["fraud_probability"] = bundle["calibrated_ensemble"].predict_proba(bundle["builder"].transform(raw))[:, 1]
            except Exception:
                pass
        section("Summary")
        k1, k2, k3, k4 = st.columns(4, gap="small")
        kpi(k1, "Rows scored", f"{len(out):,}")
        kpi(k2, "Flagged", f"{int(out['flagged'].sum()):,}", f"{100 * out['flagged'].mean():.2f}% of rows")
        kpi(k3, "Medium risk", f"{int((out['risk_level'] == 'MEDIUM').sum()):,}", "below threshold, worth a look")
        kpi(k4, "Mean score", f"{out['fraud_score'].mean():.3f}")

        if ff.TARGET in out.columns and out[ff.TARGET].notna().all():
            y, flag = out[ff.TARGET].astype(int), out["flagged"].astype(int)
            tp, fp, fn = int(((flag == 1) & (y == 1)).sum()), int(((flag == 1) & (y == 0)).sum()), int(((flag == 0) & (y == 1)).sum())
            section("Against the true labels in your file")
            a, b_, c, d = st.columns(4, gap="small")
            kpi(a, "Precision", f"{tp / max(tp + fp, 1):.1%}")
            kpi(b_, "Recall", f"{tp / max(tp + fn, 1):.1%}")
            kpi(c, "Caught", f"{tp:,}", "true fraud flagged")
            kpi(d, "Missed", f"{fn:,}", "true fraud not flagged")
            if from_sample:
                html('<div class="note" style="margin-top:12px"><b>Read this carefully.</b> The built-in sample is deliberately <b>30% fraud</b> '
                     '(real data is ~3.5%), so precision here looks far better than it would in production. '
                     'Use the <b>Model performance</b> page for honest precision and recall.</div>')

        out["decision"] = np.where(out["flagged"], "Flagged", "Cleared")
        fig = px.histogram(out, x="fraud_score", nbins=50, color="decision", title="Score distribution",
                           color_discrete_map={"Flagged": BAD, "Cleared": INFO}, barmode="overlay")
        fig.add_vline(x=threshold, line_dash="dash", line_color="#ffffff", annotation_text=f"threshold {threshold:.3f}")
        fig.update_traces(marker_line_width=0, opacity=.85)
        plot(fig, height=340)

        section("Highest-risk rows")
        show = out.drop(columns=["decision"]).sort_values("fraud_score", ascending=False)
        stretch(st.dataframe, show.head(50), hide_index=True,
                column_config={"fraud_score": st.column_config.ProgressColumn("fraud_score", min_value=0.0, max_value=1.0, format="%.3f")})
        stretch(st.download_button, "Download scored CSV", show.to_csv(index=False).encode(), file_name="scored.csv", mime="text/csv")

elif page == "About":
    page_header("About", "A time-split, leakage-tested fraud detection project with a live demo.")
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        html(f"""<div class="card"><h4>Built by Anami James</h4><ul>
        <li><a href="{GITHUB}" target="_blank">GitHub repository</a></li>
        <li><a href="{LINKEDIN}" target="_blank">LinkedIn</a></li>
        <li>Stack: Python · pandas · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · Streamlit · Plotly</li></ul></div>""")
    with c2:
        html("""<div class="card"><h4>Known limitations</h4><ul>
        <li>The score ranks risk. It is not a calibrated probability, apart from the optional calibrated column in batch scoring.</li>
        <li>Vesta anonymises many fields, so labels such as card1 or C1 are approximate.</li>
        <li>One time-based split: results can shift on a different period.</li>
        <li>Demo project, not a production risk engine.</li></ul></div>""")
    if bundle is not None:
        meta = bundle["meta"]
        st.caption(f"Bundle schema v{get(bundle, 'schema_version', '?')} · commit {str(get(bundle, 'commit_sha', '?'))[:7]} · "
                   f"trained on {meta.get('n_train', 0):,} rows · {meta.get('n_features_all', '?')} engineered features.")

html('<div style="text-align:center;color:#5b6270;font-size:12px;margin-top:48px">© 2026 Anami James · Fraud Detection System v4</div>')
