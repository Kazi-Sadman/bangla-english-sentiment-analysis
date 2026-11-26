"""
Banglish Sentiment Studio — Streamlit app
Run:  streamlit run app.py
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from wordcloud import WordCloud

# --------------------------------------------------------------------------- #
# Page config + styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Banglish Sentiment Studio", page_icon="💬",
                   layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "Banglish_Dataset.csv"
COLORS = {"positive": "#00B894", "neutral": "#FDCB6E", "negative": "#E17055"}
EMOJI = {"positive": "😄", "neutral": "😐", "negative": "😡"}
ORDER = ["negative", "neutral", "positive"]

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#6C5CE7 0%,#a29bfe 55%,#74b9ff 100%);
       padding: 2rem 2.2rem; border-radius: 20px; color: white; margin-bottom: 1.2rem;
       box-shadow: 0 10px 30px rgba(108,92,231,.25);}
.hero h1 {margin:0; font-size: 2.1rem; color:white;}
.hero p  {margin:.4rem 0 0; opacity:.92; font-size:1.02rem;}
.kpi {background:#fff; border:1px solid #ece9ff; border-radius:16px; padding:1rem 1.2rem;
      box-shadow:0 4px 14px rgba(30,27,58,.06);}
.kpi .v {font-size:1.9rem; font-weight:700; color:#6C5CE7; line-height:1.1;}
.kpi .l {font-size:.82rem; color:#6b6890; text-transform:uppercase; letter-spacing:.05em;}
.result {border-radius:18px; padding:1.4rem 1.6rem; color:white; text-align:center;
         box-shadow:0 8px 24px rgba(0,0,0,.12);}
.result .big {font-size:2.6rem; font-weight:800;}
.note {background:#F4F2FF; border-left:5px solid #6C5CE7; padding:.9rem 1.1rem;
       border-radius:10px; font-size:.95rem;}
div[data-testid="stTabs"] button {font-weight:600; font-size:1rem;}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Text cleaning (same as the notebook)
# --------------------------------------------------------------------------- #
STOPWORDS = {
    "ta", "er", "e", "ei", "oi", "amar", "ami", "tumi", "apni", "se", "amra", "tara",
    "eta", "oita", "ekta", "hoy", "hoyeche", "hocche", "hoise", "korte", "kore",
    "korlam", "koreche", "hobe", "chilo", "hote", "diye", "niye", "jabo", "gelo",
    "gelam", "asche", "ache", "nai", "na", "ekhon", "ekdom", "sotti", "onek", "khub",
    "to", "ki", "ar", "so", "bas", "puro", "the", "a", "is", "of", "and",
}


def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)           # drops emojis / digits / punctuation
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)      # "mastiiiii" -> "mastii"
    return " ".join(t.split())


def emojis_in(t: str):
    return [c for c in str(t) if ord(c) > 0x2000 and c not in "\ufe0f\u200d"]


# --------------------------------------------------------------------------- #
# Data + models (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading data…")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df = df.dropna(subset=["text", "sentiment"])
    df["sentiment"] = df["sentiment"].str.strip().str.lower()
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"] != ""].copy()
    df["words"] = df["clean"].str.split().str.len()
    df["has_emoji"] = df["text"].map(lambda s: len(emojis_in(s)) > 0)
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner="Training models (one-time, ~20 s)…")
def train_all(df: pd.DataFrame):
    dd = df.drop_duplicates("clean")          # remove near-duplicates -> no leakage
    X_tr, X_te, y_tr, y_te = train_test_split(
        dd["clean"], dd["sentiment"], test_size=0.2, stratify=dd["sentiment"],
        random_state=42)
    feats = {
        "TF-IDF": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        "BoW": lambda: CountVectorizer(ngram_range=(1, 2), min_df=2),
    }
    models = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, C=5),
        "Linear SVM": lambda: LinearSVC(C=1),
        "Naive Bayes": lambda: MultinomialNB(alpha=0.5),
    }
    rows, fitted, cms = [], {}, {}
    for fname, fmk in feats.items():
        vec = fmk()
        Xtr, Xte = vec.fit_transform(X_tr), vec.transform(X_te)
        for mname, mmk in models.items():
            m = mmk().fit(Xtr, y_tr)
            pred = m.predict(Xte)
            p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro")
            rows.append(dict(Feature=fname, Model=mname,
                             Accuracy=accuracy_score(y_te, pred),
                             Precision=p, Recall=r, F1=f))
            cms[(fname, mname)] = confusion_matrix(y_te, pred, labels=ORDER)
            fitted[(fname, mname)] = (vec, m)
    return pd.DataFrame(rows), fitted, cms, len(X_tr), len(X_te)


def predict_proba(texts, vec, model):
    X = vec.transform([clean_text(t) for t in texts])
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
    else:                                       # LinearSVC -> softmax of margins
        d = model.decision_function(X)
        e = np.exp(d - d.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
    return pd.DataFrame(p, columns=model.classes_)[ORDER]


def top_words(df, sentiment, n=12):
    c = Counter(w for s in df.loc[df.sentiment == sentiment, "clean"]
                for w in set(s.split()) if w not in STOPWORDS and len(w) > 2)
    return pd.DataFrame(c.most_common(n), columns=["word", "count"])


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div>'
                 f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


def style_fig(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="sans-serif", size=13), title_font_size=16)
    return fig


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
if not DATA_PATH.exists():
    st.error(f"Dataset not found at `{DATA_PATH}`. Put Banglish_Dataset.csv in the `data/` folder.")
    st.stop()

df = load_data()
results, fitted, cms, n_train, n_test = train_all(df)
best = results.sort_values(["F1", "Accuracy"], ascending=False, kind="stable").iloc[0]

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 💬 Banglish Sentiment Studio")
    st.caption("Sentiment analysis for Bangla–English code-mixed text.")
    st.divider()
    st.markdown("**Prediction model**")
    feat_choice = st.radio("Features", ["TF-IDF", "BoW"], horizontal=True)
    model_choice = st.selectbox("Classifier", ["Logistic Regression", "Linear SVM", "Naive Bayes"])
    st.divider()
    st.markdown(f"**Top model:** {best.Feature} + {best.Model}")
    st.markdown(f"**Macro F1:** `{best.F1:.3f}`")
    st.divider()
    st.caption("Built with Python · scikit-learn · Streamlit · Plotly")

vec, model = fitted[(feat_choice, model_choice)]

# --------------------------------------------------------------------------- #
# Hero + KPIs
# --------------------------------------------------------------------------- #
st.markdown(
    """<div class="hero"><h1>💬 Banglish Sentiment Studio</h1>
<p>Type a sentence in Romanized Bangla (e.g. <i>“result ta bakwas lagse”</i>) and get the sentiment instantly —
plus a full analytics dashboard of the dataset and model performance.</p></div>""",
    unsafe_allow_html=True)

k = st.columns(5)
kpi(k[0], f"{len(df):,}", "Total texts")
kpi(k[1], f"{df['clean'].nunique():,}", "Unique after cleaning")
kpi(k[2], f"{df['words'].mean():.1f}", "Avg words / text")
kpi(k[3], f"{df['has_emoji'].mean()*100:.0f}%", "Texts with emoji")
kpi(k[4], f"{best.Accuracy*100:.1f}%", "Test accuracy")
st.write("")

tab_pred, tab_dash, tab_lab, tab_data, tab_batch, tab_about = st.tabs(
    ["🔮 Predict", "📊 Dashboard", "🧪 Model Lab", "🗂️ Data Explorer", "📥 Batch Predict", "ℹ️ About"])

# --------------------------------------------------------------------------- #
# Predict
# --------------------------------------------------------------------------- #
with tab_pred:
    examples = ["boss er eta to masti chilo", "assignment ta mone hoy average choltese",
                "bus e ekdom boring atke gelam", "Chayer adda ta shunlam kopa hoyeche"]
    if "txt" not in st.session_state:
        st.session_state.txt = examples[0]

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("##### Try your own sentence")
        st.session_state.txt = st.text_area("Banglish text", st.session_state.txt, height=120,
                                            label_visibility="collapsed")
        st.caption("Quick examples")
        ec = st.columns(len(examples))
        for i, ex in enumerate(examples):
            if ec[i].button(f"Example {i+1}", width="stretch"):
                st.session_state.txt = ex
                st.rerun()

    with c2:
        text = st.session_state.txt.strip()
        if text:
            probs = predict_proba([text], vec, model).iloc[0]
            label = probs.idxmax()
            st.markdown(
                f'<div class="result" style="background:{COLORS[label]}">'
                f'<div>Predicted sentiment</div>'
                f'<div class="big">{EMOJI[label]} {label.upper()}</div>'
                f'<div>confidence {probs.max()*100:.1f}%</div></div>', unsafe_allow_html=True)
            fig = go.Figure(go.Bar(x=probs.values * 100, y=[s.title() for s in probs.index],
                                   orientation="h",
                                   marker_color=[COLORS[s] for s in probs.index],
                                   text=[f"{v*100:.1f}%" for v in probs.values],
                                   textposition="auto"))
            fig.update_xaxes(range=[0, 100], title="Probability (%)")
            st.plotly_chart(style_fig(fig, 220), width="stretch")
        else:
            st.info("Type something to see a prediction.")

    if text:
        st.markdown("##### What the model sees")
        cleaned = clean_text(text)
        known = [w for w in cleaned.split() if w in vec.vocabulary_]
        st.markdown(f"**Cleaned text:** `{cleaned or '—'}`  \n"
                    f"**Words the model recognises:** {', '.join(f'`{w}`' for w in known) or '_none — result is a weak guess_'}")
        if len(known) == 0:
            st.warning("None of these words appear in the training vocabulary, so the prediction is unreliable.")

# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
with tab_dash:
    a, b = st.columns(2)
    counts = df["sentiment"].value_counts().reindex(ORDER)
    fig = go.Figure(go.Pie(labels=[s.title() for s in counts.index], values=counts.values,
                           hole=.55, marker_colors=[COLORS[s] for s in counts.index]))
    fig.update_layout(title="Sentiment distribution")
    a.plotly_chart(style_fig(fig), width="stretch")

    fig = px.histogram(df, x="words", color="sentiment", barmode="overlay", nbins=11,
                       color_discrete_map=COLORS, opacity=.75,
                       category_orders={"sentiment": ORDER},
                       title="Words per text", labels={"words": "Word count"})
    b.plotly_chart(style_fig(fig), width="stretch")

    st.markdown("##### Most common words by sentiment")
    cols = st.columns(3)
    for col, s in zip(cols, ORDER):
        tw = top_words(df, s).sort_values("count")
        fig = px.bar(tw, x="count", y="word", orientation="h", title=f"{EMOJI[s]} {s.title()}",
                     color_discrete_sequence=[COLORS[s]])
        col.plotly_chart(style_fig(fig, 380), width="stretch")

    c, d = st.columns(2)
    emo = (df.assign(emoji=df["text"].map(emojis_in)).explode("emoji").dropna(subset=["emoji"])
             .groupby(["emoji", "sentiment"]).size().reset_index(name="n"))
    top_e = emo.groupby("emoji")["n"].sum().nlargest(12).index
    fig = px.bar(emo[emo.emoji.isin(top_e)], x="emoji", y="n", color="sentiment",
                 color_discrete_map=COLORS, category_orders={"sentiment": ORDER},
                 title="Top emojis and the sentiment they appear with")
    c.plotly_chart(style_fig(fig), width="stretch")

    d.markdown("##### Word cloud")
    pick = d.selectbox("Sentiment", ["all"] + ORDER, label_visibility="collapsed")
    sub = df if pick == "all" else df[df.sentiment == pick]
    freq = Counter(w for s in sub["clean"] for w in s.split() if w not in STOPWORDS and len(w) > 2)
    wc = WordCloud(width=800, height=380, background_color="white",
                   colormap="Purples" if pick == "all" else
                   {"positive": "summer", "negative": "autumn", "neutral": "copper"}[pick]
                   ).generate_from_frequencies(freq)
    d.image(wc.to_array(), width="stretch")

# --------------------------------------------------------------------------- #
# Model Lab
# --------------------------------------------------------------------------- #
with tab_lab:
    st.markdown(f"Trained on **{n_train:,}** unique texts, tested on **{n_test:,}** "
                f"(stratified 80/20 split, near-duplicates removed first).")
    fig = px.bar(results, x="Model", y="F1", color="Feature", barmode="group", text_auto=".3f",
                 color_discrete_sequence=["#6C5CE7", "#74b9ff"], title="Macro F1: BoW vs TF-IDF")
    fig.update_yaxes(range=[max(0, results.F1.min() - .05), 1.0])
    left, right = st.columns([1.2, 1])
    left.plotly_chart(style_fig(fig, 380), width="stretch")

    with right:
        st.markdown("##### Confusion matrix")
        pick_f = st.selectbox("Feature", ["TF-IDF", "BoW"], key="cmf")
        pick_m = st.selectbox("Model", ["Logistic Regression", "Linear SVM", "Naive Bayes"], key="cmm")
        cm = cms[(pick_f, pick_m)]
        fig = px.imshow(cm, x=ORDER, y=ORDER, text_auto=True, color_continuous_scale="Purples",
                        labels=dict(x="Predicted", y="Actual"))
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig, 300), width="stretch")

    st.dataframe(results.sort_values("F1", ascending=False).style.format(
        {c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1"]}),
        width="stretch", hide_index=True)

    st.markdown("##### Most influential words (Logistic Regression + TF-IDF)")
    v_, m_ = fitted[("TF-IDF", "Logistic Regression")]
    names = np.array(v_.get_feature_names_out())
    cc = st.columns(3)
    for i, s in enumerate(m_.classes_):
        idx = np.argsort(m_.coef_[i])[-10:]
        fig = px.bar(x=m_.coef_[i][idx], y=names[idx], orientation="h", title=s.title(),
                     color_discrete_sequence=[COLORS[s]], labels={"x": "weight", "y": ""})
        cc[i].plotly_chart(style_fig(fig, 340), width="stretch")

# --------------------------------------------------------------------------- #
# Data Explorer
# --------------------------------------------------------------------------- #
with tab_data:
    f1, f2 = st.columns([1, 2])
    sel = f1.multiselect("Sentiment", ORDER, default=ORDER)
    q = f2.text_input("Search text", placeholder="e.g. boring, masti, result …")
    view = df[df.sentiment.isin(sel)]
    if q:
        view = view[view.text.str.contains(q, case=False, na=False)]
    st.caption(f"{len(view):,} rows")
    st.dataframe(view[["text", "sentiment", "words"]], width="stretch", height=420,
                 hide_index=True)
    st.download_button("⬇️ Download filtered data (CSV)",
                       view[["text", "sentiment"]].to_csv(index=False).encode("utf-8-sig"),
                       "filtered_banglish.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Batch predict
# --------------------------------------------------------------------------- #
with tab_batch:
    st.markdown("Upload a CSV with a **`text`** column and get a sentiment for every row.")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        try:
            inp = pd.read_csv(up, encoding="utf-8-sig")
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()
        if "text" not in inp.columns:
            st.error("The file needs a column named `text`.")
        else:
            P = predict_proba(inp["text"].fillna("").tolist(), vec, model)
            out = inp.copy()
            out["predicted_sentiment"] = P.idxmax(axis=1).values
            out["confidence"] = (P.max(axis=1) * 100).round(1).values
            c1, c2 = st.columns([1, 1.4])
            vc = out["predicted_sentiment"].value_counts().reindex(ORDER).fillna(0)
            fig = px.pie(values=vc.values, names=[s.title() for s in vc.index], hole=.5,
                         color_discrete_sequence=[COLORS[s] for s in vc.index])
            c1.plotly_chart(style_fig(fig, 300), width="stretch")
            c2.dataframe(out, width="stretch", height=300, hide_index=True)
            st.download_button("⬇️ Download predictions", out.to_csv(index=False).encode("utf-8-sig"),
                               "predictions.csv", "text/csv")
    else:
        st.info("No file yet — try the dataset itself from `data/Banglish_Dataset.csv`.")

# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown("### Project summary")
    st.markdown(
        f"""
**Goal:** classify Romanized Bangla–English (“Banglish”) social-media style text as *positive*, *neutral* or *negative*.

**Pipeline:** raw text → cleaning (lower-case, strip emoji/symbols, collapse stretched letters) →
de-duplication → BoW / TF-IDF (1–2-grams) → Naive Bayes, Logistic Regression, Linear SVM → evaluation (accuracy, macro P/R/F1, confusion matrix).

**Key findings**
- Classes are almost perfectly balanced ({counts.min():,}–{counts.max():,} texts each), so accuracy is a fair metric.
- All six model/feature combinations score within {results.F1.max() - results.F1.min():.3f} F1 of each other (top: **{best.Feature} + {best.Model}**, accuracy {best.Accuracy:.3f}, macro F1 {best.F1:.3f}). Differences are negligible on this dataset.
- Cleaning shows **{len(df) - df['clean'].nunique():,} near-duplicate texts** that exact matching misses — removing them before splitting avoids inflated scores.
- Emojis appear in {df['has_emoji'].mean()*100:.0f}% of texts and strongly co-occur with sentiment.
"""
    )
    st.markdown(
        '<div class="note"><b>Honest caveat:</b> scores this high (≈99–100%) usually mean the data is '
        'templated — each class uses a small set of sentiment words and sentence patterns. '
        'The model is excellent on this dataset but will be weaker on real, messy social-media text. '
        'Next step: evaluate on genuinely independent data or fine-tune a multilingual transformer (XLM-R / BanglaBERT).</div>',
        unsafe_allow_html=True)
