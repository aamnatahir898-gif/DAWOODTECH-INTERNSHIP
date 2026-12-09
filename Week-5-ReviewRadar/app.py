import os
os.environ["USE_TF"] = "0"

import html
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from reviewradar_text import clean_text, top_keywords, LABELS
from reviewradar_infer import predict_proba

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_SRC = os.getenv("MODEL_SRC", os.path.join(HERE, "outputs", "model"))
MAX_ROWS = 2000
MAX_CHARS = 3000
CONF_WARN = 0.6
TEXT_COLS = ["text", "review", "review_body", "comment", "content"]
COLORS = {"negative": "#DC2626", "neutral": "#AA5E7A", "positive": "#059669"}
ICONS = {"negative": "▼", "neutral": "◆", "positive": "▲"}

st.set_page_config(page_title="ReviewRadar", page_icon="📊", layout="wide")

CSS = """
:root {
    --plum: #7C0E44;
    --mauve: #AA5E7A;
    --rose: #D49A9A;
    --cream: #F2DACE;
    --ink: #3B0A22;
    --muted: #8A5A6E;
    --line: #EBCFC0;
}

.stApp {
    background: linear-gradient(180deg, #F2DACE 0%, #FBF4EF 50%, #FFFFFF 100%);
}
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes grow { from { width: 0%; } }
@keyframes shimmer {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
}
.anim { animation: fadeUp 0.55s ease both; }

.hero {
    position: relative; overflow: hidden;
    background-color: var(--plum);
    background-image:
        radial-gradient(circle at 15% 20%, rgba(212, 154, 154, 0.45) 0, transparent 35%),
        radial-gradient(circle at 85% 80%, rgba(242, 218, 206, 0.25) 0, transparent 40%),
        radial-gradient(circle at 70% 10%, rgba(255, 255, 255, 0.12) 0, transparent 30%),
        linear-gradient(120deg, #7C0E44 0%, #AA5E7A 100%);
    color: #FFFFFF; padding: 34px 38px; border-radius: 20px; margin-bottom: 22px;
    box-shadow: 0 18px 40px rgba(124, 14, 68, 0.28);
}
.hero::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(110deg, transparent 30%, rgba(255,255,255,0.10) 50%, transparent 70%);
    background-size: 200% 100%; animation: shimmer 6s linear infinite; pointer-events: none;
}
.hero-badge {
    display: inline-block; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.3);
    padding: 4px 12px; border-radius: 999px; font-size: 12px; letter-spacing: 0.5px; margin-bottom: 12px;
}
.hero h1 { margin: 0 0 8px 0; font-size: 40px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.5px; }
.hero p { margin: 0 0 16px 0; font-size: 16px; color: var(--cream); }
.hero .chips span {
    display: inline-block; margin-right: 8px; padding: 5px 12px; border-radius: 8px;
    background: rgba(255,255,255,0.15); font-size: 13px; color: #FFFFFF;
}

.rr-card {
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px;
    padding: 20px 22px; margin-bottom: 14px; color: var(--ink);
    box-shadow: 0 6px 18px rgba(124, 14, 68, 0.07);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.rr-card:hover { transform: translateY(-3px); box-shadow: 0 14px 28px rgba(124, 14, 68, 0.12); }
.eyebrow {
    font-size: 12px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.8px; color: var(--muted); margin-bottom: 6px;
}
.result-title { font-size: 34px; font-weight: 800; line-height: 1.1; margin-bottom: 4px; }
.result-title.small { font-size: 18px; color: var(--ink); }
.sub { color: var(--muted); font-size: 14px; }
.warn {
    background: #FFF7ED; color: #9A3412; border: 1px solid #FDBA74;
    border-radius: 10px; padding: 9px 12px; margin-top: 12px; font-size: 13px;
}

.pbar { margin: 12px 0; }
.pbar-top { display: flex; justify-content: space-between; font-size: 14px; color: var(--ink); margin-bottom: 6px; }
.pbar-track { background: var(--cream); border-radius: 999px; height: 12px; overflow: hidden; }
.pbar-fill { height: 100%; border-radius: 999px; animation: grow 0.9s ease-out both; }

.metric-num { font-size: 40px; font-weight: 800; line-height: 1.1; }

.kw-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 6px; }
.kw .chips-wrap { display: flex; flex-wrap: wrap; gap: 8px; }
.chip {
    background: #FFFFFF; border: 1.5px solid; border-radius: 999px;
    padding: 4px 12px; font-size: 13px; font-weight: 600;
}

.empty { text-align: center; padding: 38px 22px; }
.empty-icon { font-size: 40px; margin-bottom: 8px; }

.stTabs [data-baseweb="tab-list"] { gap: 10px; }
.stTabs [data-baseweb="tab"] {
    background: #FFFFFF; border-radius: 12px; padding: 10px 20px;
    border: 1px solid var(--line); box-shadow: 0 2px 6px rgba(124, 14, 68, 0.06);
    transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover { transform: translateY(-1px); }
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #7C0E44, #AA5E7A) !important; border: none !important;
}
.stTabs [aria-selected="true"] p { color: #FFFFFF !important; font-weight: 700; }
.stTabs [data-baseweb="tab-highlight"] { display: none; }

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #7C0E44, #AA5E7A); color: #FFFFFF;
    border: none; border-radius: 12px; padding: 0.6rem 1.4rem; font-weight: 700;
    box-shadow: 0 8px 18px rgba(124, 14, 68, 0.30); transition: all 0.2s ease;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px); box-shadow: 0 12px 24px rgba(124, 14, 68, 0.40);
}
.stDownloadButton > button {
    border-radius: 12px; border: 1px solid var(--plum); color: var(--plum); font-weight: 600;
    background: #FFFFFF; transition: all 0.2s ease;
}
.stDownloadButton > button:hover { background: #FBF4EF; transform: translateY(-2px); }

.stTextArea textarea {
    border-radius: 14px; border: 1.5px solid var(--rose); font-size: 15px; background: #FFFFFF;
}
.stTextArea textarea:focus { border-color: var(--plum); box-shadow: 0 0 0 3px rgba(124,14,68,0.15); }

[data-testid="stFileUploader"] section {
    border: 2px dashed var(--mauve); border-radius: 16px; background: #FBF4EF;
}

.footer {
    text-align: center; color: var(--muted); font-size: 13px;
    margin-top: 30px; padding-top: 16px; border-top: 1px solid var(--line);
}
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

st.markdown(
    '<div class="hero anim">'
    '<div class="hero-badge">NLP · English + Roman Urdu</div>'
    '<h1>ReviewRadar</h1>'
    '<p>Understand what customers feel, in English and Roman Urdu, in seconds.</p>'
    '<div class="chips"><span>DistilmBERT</span><span>TF-IDF baseline</span><span>Positive · Neutral · Negative</span></div>'
    '</div>',
    unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not os.path.isfile(os.path.join(MODEL_SRC, "config.json")):
        raise FileNotFoundError(
            f"Model not found at: {MODEL_SRC}. "
            "Copy the Drive folder ReviewRadar/outputs/model/ into outputs/model/ next to app.py.")
    tok = AutoTokenizer.from_pretrained(MODEL_SRC)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_SRC).eval()
    return tok, model


tok, model = load_model()


def prob_bars(values):
    rows = []
    for lab in sorted(values, key=values.get, reverse=True):
        pct = values[lab] * 100
        rows.append(
            f'<div class="pbar"><div class="pbar-top"><span>{lab.capitalize()}</span><b>{pct:.1f}%</b></div>'
            f'<div class="pbar-track"><div class="pbar-fill" style="width:{pct:.1f}%;background:{COLORS[lab]};"></div></div></div>')
    return '<div class="rr-card anim">' + "".join(rows) + "</div>"


def result_card(top, conf, note):
    c = COLORS[top]
    warn = f'<div class="warn">{html.escape(note)}</div>' if note else ""
    return (
        f'<div class="rr-card anim" style="border-top:6px solid {c};">'
        f'<div class="eyebrow">Predicted sentiment</div>'
        f'<div class="result-title" style="color:{c};">{ICONS[top]} {top.capitalize()}</div>'
        f'<div class="sub">Confidence {conf:.0%}</div>{warn}</div>')


def metric_card(lab, count, share):
    c = COLORS[lab]
    return (
        f'<div class="rr-card anim" style="border-left:6px solid {c};">'
        f'<div class="eyebrow">{ICONS[lab]} {lab.capitalize()}</div>'
        f'<div class="metric-num" style="color:{c};">{count}</div>'
        f'<div class="sub">{share} of reviews</div></div>')


def keyword_cards(rows):
    cards = []
    for lab, words in rows:
        c = COLORS[lab]
        items = [w.strip() for w in words.split(",") if w.strip() and w.strip() != "-"]
        chips = "".join(f'<span class="chip" style="border-color:{c};color:{c};">{html.escape(w)}</span>'
                        for w in items)
        if not chips:
            chips = '<span class="sub">No keywords</span>'
        cards.append(
            f'<div class="rr-card kw anim"><div class="eyebrow" style="color:{c};">{lab.capitalize()}</div>'
            f'<div class="chips-wrap">{chips}</div></div>')
    return '<div class="kw-grid">' + "".join(cards) + "</div>"


def empty_state(title, text):
    return (
        f'<div class="rr-card empty anim"><div class="empty-icon">📂</div>'
        f'<div class="result-title small">{title}</div><div class="sub">{text}</div></div>')


def run_bulk(df_in):
    """Returns (result, error). result is a dict with the table, distribution and keywords."""
    if df_in.empty:
        return None, "The file is empty."
    col = next((c for c in df_in.columns if str(c).strip().lower() in TEXT_COLS), None)
    if col is None:
        return None, (f"No text column found. Name the column 'text' or 'review'. "
                      f"Columns found: {list(df_in.columns)}")
    reviews = df_in[col].dropna().astype(str).str.strip()
    reviews = reviews[reviews.str.len() > 1]
    if reviews.empty:
        return None, "No valid reviews found in the file."
    total = len(reviews)
    reviews = reviews.str.slice(0, MAX_CHARS).iloc[:MAX_ROWS].tolist()

    P = predict_proba(reviews, model, tok)
    res = pd.DataFrame({
        "review": reviews,
        "sentiment": [LABELS[i] for i in P.argmax(axis=1)],
        "confidence": P.max(axis=1).round(3),
    })
    for i, lab in enumerate(LABELS):
        res["p_" + lab] = P[:, i].round(3)

    dist = (res["sentiment"].value_counts().reindex(LABELS, fill_value=0)
            .rename_axis("sentiment").reset_index(name="count"))
    kw = pd.DataFrame({
        "Sentiment": [lab.capitalize() for lab in LABELS],
        "Top keywords": [", ".join(top_keywords(
            res.loc[res["sentiment"] == lab, "review"].map(clean_text).tolist())) or "-"
            for lab in LABELS],
    })
    note = f"Analysed {len(reviews)} of {total} reviews."
    if total > MAX_ROWS:
        note += f" Only the first {MAX_ROWS} were processed."
    return {"res": res, "dist": dist, "kw": kw, "note": note}, None


tab1, tab2 = st.tabs([" Single review", "📑 Bulk analysis"])

with tab1:
    left, right = st.columns([3, 2], gap="large")
    with left:
        text = st.text_area("Customer review", height=170,
                            placeholder="Paste a review in English, Roman Urdu or both...")
        analyze = st.button("Analyze sentiment", type="primary", use_container_width=True)
    with right:
        if analyze:
            t = (text or "").strip()[:MAX_CHARS]
            if len(t) < 2:
                st.markdown(empty_state("Nothing to analyse", "Please enter a review first."),
                            unsafe_allow_html=True)
            else:
                p = predict_proba([t], model, tok)[0]
                probs = {lab: float(p[i]) for i, lab in enumerate(LABELS)}
                top = max(probs, key=probs.get)
                note = "Low confidence. Please read this review yourself." if probs[top] < CONF_WARN else ""
                st.markdown(result_card(top, probs[top], note), unsafe_allow_html=True)
                st.markdown(prob_bars(probs), unsafe_allow_html=True)
        else:
            st.markdown(empty_state("Results appear here", "Type a review and press Analyze."),
                        unsafe_allow_html=True)

with tab2:
    up = st.file_uploader("Upload CSV (column named 'text' or 'review')", type=["csv"])
    if up is None:
        st.markdown(empty_state("Upload a CSV to begin",
                                "Use a column named 'text' or 'review'. Up to 2,000 reviews per file."),
                    unsafe_allow_html=True)
    else:
        df_in = None
        try:
            df_in = pd.read_csv(up)
        except Exception:
            st.error("The CSV could not be read. Check the file format.")

        if df_in is not None:
            if st.button("Run bulk analysis", type="primary"):
                st.session_state["bulk"] = run_bulk(df_in)

            state = st.session_state.get("bulk")
            if state:
                out, err = state
                if err:
                    st.error(err)
                else:
                    dist = out["dist"]
                    total_n = int(dist["count"].sum())
                    cols = st.columns(3)
                    for c, (_, row) in zip(cols, dist.iterrows()):
                        share = f"{row['count'] / total_n:.0%}" if total_n else "0%"
                        c.markdown(metric_card(row["sentiment"], int(row["count"]), share),
                                   unsafe_allow_html=True)

                    shares = {row["sentiment"]: (row["count"] / total_n if total_n else 0)
                              for _, row in dist.iterrows()}
                    st.markdown("#### Sentiment distribution")
                    st.markdown(prob_bars(shares), unsafe_allow_html=True)

                    st.markdown("#### Top keywords per sentiment")
                    kw_rows = [(r["Sentiment"].lower(), r["Top keywords"])
                               for _, r in out["kw"].iterrows()]
                    st.markdown(keyword_cards(kw_rows), unsafe_allow_html=True)

                    st.markdown("#### Results preview")
                    st.dataframe(out["res"][["review", "sentiment", "confidence"]].head(50),
                                 use_container_width=True, hide_index=True)
                    st.caption(out["note"])
                    st.download_button(
                        "Download full results (CSV)",
                        data=out["res"].to_csv(index=False).encode("utf-8"),
                        file_name="reviewradar_results.csv",
                        mime="text/csv",
                        use_container_width=True)

st.markdown(
    '<div class="footer">Fine-tuned DistilmBERT, compared against a TF-IDF baseline. '
    'Predictions are a guide. Check low-confidence reviews yourself.</div>',
    unsafe_allow_html=True)