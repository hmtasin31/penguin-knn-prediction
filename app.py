import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(page_title="Penguin Species Predictor", page_icon="🐧", layout="centered")

# ---------- Theme: Dark Pro ----------
st.markdown("""
<style>
:root{--bg:#0b1020;--card:#141b2f;--text:#e5e7eb;--muted:#94a3b8;--accent:#38bdf8;--accent2:#818cf8;--border:#26304a;}
#MainMenu, footer, header {visibility:hidden;}
.stApp{background:var(--bg);color:var(--text);}
.block-container{padding-top:2rem;max-width:820px;}
h1,h2,h3,h4,p,li,label,[data-testid="stWidgetLabel"] p,[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"]{color:var(--text)!important;}
.topbar{display:flex;justify-content:space-between;align-items:center;padding:0 2px 14px;margin-bottom:18px;border-bottom:1px solid var(--border);}
.brand{font-weight:700;font-size:1.05rem;letter-spacing:.3px;color:var(--text);}
.brand span{color:var(--accent);}
.tag{font-size:.75rem;color:var(--muted);letter-spacing:.6px;text-transform:uppercase;}
.hero{padding:26px 4px 22px;margin-bottom:10px;}
.eyebrow{font-size:.72rem;letter-spacing:1.6px;color:var(--accent);font-weight:600;margin-bottom:10px;}
.hero h1{margin:0 0 10px;font-size:2.15rem;line-height:1.2;font-weight:700;color:#ffffff!important;letter-spacing:-.5px;}
.hero p{margin:0 0 16px;color:var(--muted)!important;font-size:1rem;max-width:620px;line-height:1.6;}
.chips span{display:inline-block;font-size:.75rem;color:var(--muted);border:1px solid var(--border);border-radius:6px;padding:4px 10px;margin-right:8px;background:var(--card);}
.badge{width:54px;height:54px;border-radius:50%;margin:0 auto 6px;display:flex;align-items:center;justify-content:center;font-size:1.5rem;font-weight:700;color:var(--bg);background:linear-gradient(135deg,var(--accent),var(--accent2));}
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:22px;margin-bottom:16px;box-shadow:0 0 0 1px rgba(56,189,248,.05);}
.result{text-align:center;}
.result .emoji{font-size:3rem;}
.result .name{font-size:2rem;font-weight:700;color:var(--accent)!important;margin:4px 0;}
.result .conf{color:var(--muted)!important;}
.bar-row{display:flex;align-items:center;gap:10px;margin:8px 0;font-size:.92rem;}
.bar-row .lbl{width:90px;color:var(--text);}
.bar-bg{flex:1;height:10px;background:var(--border);border-radius:99px;overflow:hidden;}
.bar-fill{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));border-radius:99px;}
.bar-row .pct{width:56px;text-align:right;color:var(--muted);}
.stButton>button,[data-testid="stFormSubmitButton"] button{background:linear-gradient(90deg,var(--accent),var(--accent2));color:#fff;border:0;border-radius:12px;padding:.7rem 1rem;font-weight:600;}
.stTabs [data-baseweb="tab"]{color:var(--muted);}
.stTabs [aria-selected="true"]{color:var(--accent)!important;}
.stat{font-size:.85rem;color:var(--muted);}
</style>
""", unsafe_allow_html=True)

EMOJI = {"Adelie": "🐧", "Chinstrap": "🧊", "Gentoo": "🏔️"}
SPECIES_MAP = {0: "Adelie", 1: "Chinstrap", 2: "Gentoo"}
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"model.pkl not found. Put it in this folder: {MODEL_PATH.parent}")
        st.stop()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def to_name(label):
    try:
        return SPECIES_MAP.get(int(label), str(label))
    except (ValueError, TypeError):
        return str(label)


model = load_model()

st.markdown("""
<div class="topbar">
  <span class="brand">Penguin<span>Lab</span></span>
  <span class="tag">Machine Learning · Classification</span>
</div>
<div class="hero">
  <div class="eyebrow">KNN CLASSIFIER · PALMER PENGUINS DATASET</div>
  <h1>Identify penguin species from four body measurements</h1>
  <p>A K-Nearest Neighbors model trained on real field data from Antarctica. Set the measurements below and get a species prediction with class probabilities.</p>
  <div class="chips"><span>k = 5</span><span>4 features</span><span>3 species</span><span>344 samples</span></div>
</div>
""", unsafe_allow_html=True)

tab_predict, tab_about = st.tabs(["Predict", "About"])

with tab_predict:
    with st.form("penguin_form"):
        c1, c2 = st.columns(2)
        bill_length = c1.slider("Bill Length (mm)", 30.0, 60.0, 44.0, 0.1)
        bill_depth = c2.slider("Bill Depth (mm)", 13.0, 22.0, 17.0, 0.1)
        flipper = c1.slider("Flipper Length (mm)", 170.0, 235.0, 200.0, 1.0)
        mass = c2.slider("Body Mass (g)", 2700.0, 6300.0, 4000.0, 50.0)
        submitted = st.form_submit_button("Predict Species", use_container_width=True)

    if submitted:
        X = pd.DataFrame([[bill_length, bill_depth, flipper, mass]], columns=FEATURES)
        try:
            pred = to_name(model.predict(X)[0])
            probs = model.predict_proba(X)[0]
            names = [to_name(c) for c in model.classes_]
            conf = max(probs) * 100
            bars = "".join(
                f'<div class="bar-row"><span class="lbl">{n}</span>'
                f'<div class="bar-bg"><div class="bar-fill" style="width:{p*100:.0f}%"></div></div>'
                f'<span class="pct">{p*100:.0f}%</span></div>'
                for n, p in zip(names, probs)
            )
            st.markdown(f"""
            <div class="card result">
              <div class="badge">{pred[0]}</div>
              <div class="name">{pred} Penguin</div>
              <div class="conf">Confidence: {conf:.0f}%</div>
            </div>
            <div class="card"><b>Probability breakdown</b>{bars}</div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.markdown('<div class="card stat">Adjust the sliders and press <b>Predict Species</b>.</div>',
                    unsafe_allow_html=True)

with tab_about:
    st.markdown("""
    <div class="card">
      <b>Model:</b> K-Nearest Neighbors (k = 5)<br>
      <b>Features:</b> bill length, bill depth, flipper length, body mass<br>
      <b>Classes:</b> Adelie, Chinstrap, Gentoo<br>
      <b>Pipeline:</b> median imputation → standard scaling → KNN<br>
      <b>Data:</b> Palmer Penguins dataset
    </div>
    """, unsafe_allow_html=True)

st.caption("Penguin Species Prediction · Built with Python & Streamlit")