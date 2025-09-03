# Hello, GenAI! — Karinderya Edition (Gemini Sentiment + Filipino canteen styling)
# Uses: famous_food_reviews.csv (same folder), Gemini API via GEMINI_API_KEY in .env

import os
import re
import time
import pandas as pd
import streamlit as st
import plotly.express as px
from collections import Counter
from dotenv import load_dotenv
import google.generativeai as genai

# ---------- ENV & GEMINI ----------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
st.set_page_config(page_title="Karinderya Analytics", page_icon="🍛", layout="wide")
if not API_KEY:
    st.error("GEMINI_API_KEY is missing in your .env file.")
    st.stop()
genai.configure(api_key=API_KEY)

# ---------- STYLES: Karinderya vibe ----------
st.markdown("""
<style>
/* Google fonts (often works in Streamlit) */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;800&family=Yeseva+One&display=swap');

/* Background: light banana-leaf tint with subtle paper noise */
html, body, [data-testid="stAppViewContainer"] {
  background: radial-gradient(1200px 800px at 10% 0%, #1b2d24 0%, #16251d 35%, #101c16 100%);
  color: #f4f4f4;
}

/* Container width */
.block-container {max-width: 1120px; padding-top: 1.25rem;}

/* Top banner like a tarpaulin sign */
.kari-header {
  background: linear-gradient(135deg, #126e40 0%, #188f54 60%, #1aa663 100%);
  color: #fff; padding: 18px 20px; border-radius: 16px;
  box-shadow: 0 10px 22px rgba(0,0,0,0.18);
  border: 3px solid #0f5a34;
}
.kari-title {font-family: 'Yeseva One', cursive; font-size: 30px; letter-spacing: .5px; margin: 0;}
.kari-sub {font-family: 'Poppins', sans-serif; margin: 4px 0 0; opacity: .95;}

/* Sidebar: wood/bamboo panel look */
[data-testid="stSidebar"] {
  background: linear-gradient(135deg, #f0e3c1 0%, #e9d7a8 100%);
  border-right: 4px solid #caa86a;
}
[data-testid="stSidebar"] * {font-family: 'Poppins', sans-serif;}

/* Buttons: bilao/banana leaf palette */
.stButton > button {
  font-family: 'Poppins', sans-serif; font-weight: 700;
  background: linear-gradient(180deg, #ffd15a 0%, #ffb703 100%);
  color: #3b2f0b; border: 2px solid #d99a00;
  border-radius: 14px !important; padding: .55rem 1rem !important;
  box-shadow: 0 6px 0 #b67d00, 0 10px 18px rgba(0,0,0,.12);
}
.stButton > button:hover {transform: translateY(-1px) scale(1.01);}
.stButton > button:active {transform: translateY(0); box-shadow: 0 4px 0 #b67d00;}

/* Cards: “menu board” look */
.kari-card {
  border-radius: 18px; padding: 14px 16px;
  background: #fffdfa; border: 2px dashed #d9c79a;
  box-shadow: 0 6px 20px rgba(0,0,0,0.08);
}

/* Section title: chalk marker vibe */
.section-title {font-family:'Yeseva One', cursive; font-size: 22px; display:flex; gap:.6rem; align-items:center; color:#1a4b31}

/* Metric chips */
.metric {
  text-align:center; border-radius:16px; padding:14px; 
  background:#fffdfa; border:2px dashed #d9c79a;
  box-shadow: 0 8px 18px rgba(0,0,0,.06);
  font-family: 'Poppins', sans-serif;
}

/* Sentiment chips */
.sent-chip {padding: 2px 10px; border-radius: 999px; font-weight: 800; font-family:'Poppins',sans-serif;}
.sent-pos {background:#d9f8e9; color:#137a49; border:1px solid #9ee0c3;}
.sent-neu {background:#eef0f3; color:#5f6772; border:1px solid #cfd6dd;}
.sent-neg {background:#fde3e3; color:#9b1c1c; border:1px solid #f3b4b4;}

/* Dataframe tweaks */
.dataframe thead th {font-weight:700; font-family: 'Poppins', sans-serif;}
</style>
""", unsafe_allow_html=True)

# ---------- HELPERS ----------
def get_dataset_path() -> str:
    # use your generated dataset filename
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "famous_food_reviews.csv")

def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    return re.sub(r"[^\w\s]", "", text)

def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def compute_metrics(df: pd.DataFrame):
    total = len(df)
    products = df["PRODUCT"].nunique() if "PRODUCT" in df else 0
    by_prod = df.groupby("PRODUCT").size().sort_values(ascending=False)[:1] if "PRODUCT" in df else pd.Series(dtype=int)
    top_prod = by_prod.index[0] if len(by_prod) else "—"
    top_cnt = int(by_prod.iloc[0]) if len(by_prod) else 0
    return total, products, top_prod, top_cnt

def sentiment_chip(label: str) -> str:
    css = {"Positive": "sent-pos", "Neutral": "sent-neu", "Negative": "sent-neg"}.get(label, "sent-neu")
    return f"<span class='sent-chip {css}'>{label}</span>"

# ---------- GEMINI SENTIMENT ----------
def analyze_sentiment(text: str) -> str:
    """Return exactly one of: Positive, Neutral, Negative."""
    if text is None or pd.isna(text) or str(text).strip() == "":
        return "Neutral"
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = (
        "Classify the sentiment of this product review in exactly one word: "
        "Positive, Neutral, or Negative.\n\n"
        f"{text}"
    )
    try:
        resp = model.generate_content(prompt)
        label = (resp.text or "").strip().split()[0].capitalize()
        return label if label in {"Positive", "Neutral", "Negative"} else "Neutral"
    except Exception as e:
        st.warning(f"Sentiment API issue: {e}")
        return "Neutral"

def analyze_first_n_with_delay(df: pd.DataFrame, n: int, delay_s: float) -> pd.DataFrame:
    if "SUMMARY" not in df.columns:
        st.warning("`SUMMARY` column not found.")
        return df
    idx = df.head(n).index
    bar = st.progress(0, text="Analyzing…")
    out = []
    for j, i in enumerate(idx, start=1):
        out.append(analyze_sentiment(df.at[i, "SUMMARY"]))
        bar.progress(int(j/len(idx)*100), text=f"{j}/{len(idx)}")
        time.sleep(delay_s)
    df.loc[idx, "Sentiment"] = out
    return df

def top_words(series: pd.Series, k: int = 10):
    tokens = []
    for t in series.dropna().astype(str):
        tokens += re.findall(r"[a-z]{3,}", t.lower())
    stop = {"the","and","for","with","this","that","from","have","has","was","are","but","not"}
    words = [w for w in tokens if w not in stop]
    return Counter(words).most_common(k)

# ---------- HEADER ----------
st.markdown("""
<div class="kari-header">
  <div class="kari-title">🍛 Karinderya Analytics</div>
  <div class="kari-sub">Quick insights for your “ulam” reviews — load, clean, analyze, and serve!</div>
</div>
""", unsafe_allow_html=True)
st.write("")

# ---------- SIDEBAR ----------
with st.sidebar:
    st.header("⚙️ Kusina Controls")
    source = st.radio("Data source:", ["📦 Built-in file", "📤 Upload CSV"], index=0)
    uploaded = st.file_uploader("Upload CSV (PRODUCT, DATE, SUMMARY, Sentiment optional)", type=["csv"]) if source == "📤 Upload CSV" else None
    st.divider()
    st.subheader("⏱ Performance")
    max_rows = st.slider("Rows to analyze", 5, 50, 20, 5)
    delay_s  = st.slider("Delay per call (seconds)", 0.0, 3.0, 2.0, 0.5)
    st.caption("Tip: Use a short delay to avoid free-tier rate limits.")

# ---------- TOP ACTIONS ----------
a1, a2, a3 = st.columns([1,1,2])
with a1:
    ingest = st.button("📥 Kargahiiii ng Data", use_container_width=True)
with a2:
    parse = st.button("🧹 Hiwain at Linisin", use_container_width=True)
with a3:
    analyze = st.button("🔍 Titikman  Sentiment", use_container_width=True)

# ---------- STATE ----------
if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame()

# ---------- INGEST ----------
if ingest:
    try:
        st.session_state.df = pd.read_csv(uploaded) if uploaded is not None else load_csv(get_dataset_path())
        required = {"PRODUCT", "DATE", "SUMMARY"}
        missing = required - set(st.session_state.df.columns)
        if missing:
            st.error(f"Kulang na column: {', '.join(sorted(missing))}")
        else:
            st.success("Data ready naaaa.")
    except FileNotFoundError:
        st.error("Hindi makita ang file. Ilagay ang `famous_food_reviews.csv` katabi ng `app.py`, o mag-upload ng CSV.")
    except Exception as e:
        st.error(f"Di naisalang ang CSV: {e}")

# ---------- PARSE ----------
if parse:
    if st.session_state.df.empty:
        st.warning("I-load muna ang data.")
    elif "SUMMARY" not in st.session_state.df.columns:
        st.warning("Walang `SUMMARY` column. Walang lilinisin.")
    else:
        st.session_state.df["CLEANED_SUMMARY"] = st.session_state.df["SUMMARY"].apply(clean_text)
        st.success("Malinis na ang mga review.")

# ---------- ANALYZE ----------
if analyze:
    if st.session_state.df.empty:
        st.warning("I-load muna ang data.")
    else:
        with st.spinner(f"Tinitikman ang unang {max_rows} review…"):
            st.session_state.df = analyze_first_n_with_delay(st.session_state.df, max_rows, delay_s)
        st.success(f"Nalabel-an ang unang {max_rows} na review.")

df = st.session_state.df

# ================== TABS ==================
tab_overview, tab_reviews, tab_sentiment = st.tabs(["📜 Menu Board", "📖 Reviews", "📈 Sentiment"])

# ---------- OVERVIEW TAB ----------
with tab_overview:
    if df.empty:
        st.info("Mag-load ng data para makita ang metrics.")
    else:
        total, products, top_prod, top_cnt = compute_metrics(df)
        m1, m2, m3, m4 = st.columns(4)
        with m1: st.markdown(f"<div class='metric'><div>Total Reviews</div><div style='font-size:24px;font-weight:800'>{total}</div></div>", unsafe_allow_html=True)
        with m2: st.markdown(f"<div class='metric'><div>Ulam (Unique)</div><div style='font-size:24px;font-weight:800'>{products}</div></div>", unsafe_allow_html=True)
        with m3: st.markdown(f"<div class='metric'><div>Pinaka-Inorder</div><div style='font-size:20px;font-weight:800'>{top_prod}</div></div>", unsafe_allow_html=True)
        with m4: st.markdown(f"<div class='metric'><div>Dami ng Review (Top)</div><div style='font-size:24px;font-weight:800'>{top_cnt}</div></div>", unsafe_allow_html=True)

        st.markdown("<div class='section-title'>🥢 Top Keywords</div>", unsafe_allow_html=True)
        if "SUMMARY" in df:
            kws = top_words(df["SUMMARY"], k=10)
            st.markdown(
                "<div class='kari-card'>" +
                ", ".join([f"<b>{w}</b> ({c})" for w, c in kws]) +
                "</div>", unsafe_allow_html=True
            )

# ---------- REVIEWS TAB ----------
with tab_reviews:
    if df.empty:
        st.info("Mag-load ng data para mag-review.")
    else:
        st.markdown("<div class='section-title'>🔎 Pili ng Ulam</div>", unsafe_allow_html=True)
        products = ["All Products"] + (sorted(df["PRODUCT"].dropna().unique().tolist()) if "PRODUCT" in df else [])
        filt_prod = st.selectbox("Pumili ng ulam", products, index=0)
        search = st.text_input("Hanapin sa review (optional)", placeholder="hal. malasa, maalat, malamig")

        filtered = df.copy()
        if filt_prod != "All Products" and "PRODUCT" in filtered:
            filtered = filtered[filtered["PRODUCT"] == filt_prod]
        if search.strip() and "SUMMARY" in filtered:
            q = search.strip().lower()
            filtered = filtered[filtered["SUMMARY"].str.lower().str.contains(re.escape(q), na=False)]

        # Table with colored chips if Sentiment exists
        if "Sentiment" in filtered.columns:
            tmp = filtered.copy()
            tmp["Sentiment"] = tmp["Sentiment"].astype(str).map(sentiment_chip)
            show_cols = [c for c in ["PRODUCT","DATE","SUMMARY","CLEANED_SUMMARY","Sentiment"] if c in tmp.columns]
            st.markdown("<div class='kari-card'>", unsafe_allow_html=True)
            st.write(tmp[show_cols].to_html(escape=False, index=False), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            show_cols = [c for c in ["PRODUCT","DATE","SUMMARY","CLEANED_SUMMARY"] if c in filtered.columns]
            st.markdown("<div class='kari-card'>", unsafe_allow_html=True)
            st.dataframe(filtered[show_cols] if show_cols else filtered, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ I-download ang napiling CSV", data=csv_bytes, file_name="filtered_reviews.csv", mime="text/csv")

# ---------- SENTIMENT TAB ----------
with tab_sentiment:
    if df.empty:
        st.info("I-load ang data at mag-analyze muna.")
    elif "Sentiment" not in df.columns:
        st.info("I-click ang **Tikman ang Sentiment** para malabel-an ang reviews.")
    else:
        st.markdown("<div class='section-title'>📊 Hati ng Sentiment</div>", unsafe_allow_html=True)
        counts = df["Sentiment"].value_counts().reindex(["Negative","Neutral","Positive"], fill_value=0)
        st.bar_chart(counts)

        if "DATE" in df:
            plot = df.copy()
            plot["DATE"] = pd.to_datetime(plot["DATE"], errors="coerce").dt.to_period("M").dt.to_timestamp()
            trend = plot.groupby(["DATE","Sentiment"]).size().reset_index(name="Count")
            if not trend.empty:
                fig = px.area(
                    trend, x="DATE", y="Count", color="Sentiment",
                    title="Buwanang Reviews ayon sa Sentiment",
                    color_discrete_map={"Positive":"#22c55e","Neutral":"#0b9751","Negative":"#ef4444"}
                )
                fig.update_layout(legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)

        if "SENTIMENT_SCORE" in df:
            st.markdown("<div class='section-title'>📌 Pinaka-Matamis / Pinaka-Mapait (base sa SCORE)</div>", unsafe_allow_html=True)
            best = df.sort_values("SENTIMENT_SCORE", ascending=False).head(3)[["PRODUCT","DATE","SUMMARY","SENTIMENT_SCORE"]]
            worst = df.sort_values("SENTIMENT_SCORE", ascending=True).head(3)[["PRODUCT","DATE","SUMMARY","SENTIMENT_SCORE"]]
            st.markdown("**Pinaka-positibo:**")
            st.dataframe(best, use_container_width=True, hide_index=True)
            st.markdown("**Pinaka-negatibo:**")
            st.dataframe(worst, use_container_width=True, hide_index=True)

# ---------- FOOTER ----------
st.caption("Salamat po. 🍽️")
