"""
SentiBangla — Sentiment Analysis dashboard (Streamlit)
Run:  streamlit run app.py
Upload any text dataset (CSV / Excel) on the "Upload & Analyze" page and the whole
dashboard re-analyses it.
"""
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

import core
from core import ORDER, clean_text, emojis_in

st.set_page_config(page_title="SentiBangla · Sentiment Analysis", page_icon="💬",
                   layout="wide", initial_sidebar_state="expanded")

DATA_PATH = Path(__file__).parent / "data" / "Banglish_Dataset.csv"
GREEN, ORANGE, RED = "#55CC55", "#E8872B", "#E04848"
COLORS = {"positive": GREEN, "neutral": ORANGE, "negative": RED}
BY_SENT = ["positive", "neutral", "negative"]

# --------------------------------------------------------------------------- #
# Styling (black sidebar, white cards, serif headings — like the reference)
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {font-family: 'Inter', system-ui, sans-serif;}
.stApp {background:#F6F6F6;}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stAppDeployButton"] {display:none !important;}
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1320px;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {background:#0f0f0f !important;}
section[data-testid="stSidebar"] {border-radius: 0 18px 18px 0;}
section[data-testid="stSidebar"] * {color:#b9b9b9;}
.logo {display:flex; align-items:center; gap:.6rem; font-family:'Newsreader',Georgia,serif;
       font-weight:600; font-size:1.25rem; color:#fff !important; letter-spacing:.04em; margin:.4rem 0 1.6rem;}
.logo * {color:#fff !important;}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {gap:.3rem;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {
    padding:.72rem .95rem; border-radius:12px; width:100%; cursor:pointer; margin:0;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display:none;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background:#1c1c1c;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {background:#fff;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] * {color:#111 !important; font-weight:600;}
.side-foot {font-size:.78rem; color:#8a8a8a !important; line-height:1.5; margin-top:1.5rem;
            border-top:1px solid #222; padding-top:1rem;}
.side-foot b {color:#ddd !important;}

/* ---------- cards ---------- */
div[class*="st-key-card"] {background:#fff; border:1px solid #ececec; border-radius:14px;
    padding:1rem 1.25rem 1.1rem; box-shadow:0 1px 2px rgba(0,0,0,.03);}
div[class*="st-key-card"] [data-testid="stVerticalBlock"] {gap:.5rem;}
.ct {display:flex; justify-content:space-between; align-items:center; font-size:.95rem; font-weight:500;
     color:#111; border-bottom:1px solid #ececec; padding-bottom:.65rem; margin-bottom:.4rem;}
.legend {font-size:.78rem; color:#666; font-weight:400; display:flex; gap:.9rem;}
.legend i {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.35rem;}

div.st-key-card_trend, div.st-key-card_dist {min-height: 345px;}
div.st-key-card_themes, div.st-key-card_words {min-height: 440px;}

/* ---------- page title ---------- */
.ptitle {font-family:'Newsreader',Georgia,serif; font-size:2.05rem; font-weight:500; color:#111; margin:.15rem 0 0;}
.pill {display:inline-block; font-size:.74rem; background:#fff; border:1px solid #e4e4e4; color:#555;
       border-radius:999px; padding:.15rem .7rem; margin-top:.2rem;}
.avatar {width:42px; height:42px; border-radius:50%; background:#111; color:#fff; display:flex;
         align-items:center; justify-content:center; font-weight:600; font-size:.85rem; margin-left:auto;}

/* ---------- KPI row ---------- */
.kpirow {display:grid; grid-template-columns: 2.5fr 1fr 1fr 1fr; gap:.8rem; margin:.2rem 0 .9rem;}
.kcard {background:#fff; border:1px solid #ececec; border-radius:14px; padding:.9rem 1.1rem;
        display:flex; align-items:center; justify-content:space-between; gap:.8rem;}
.kcard.big {gap:1.1rem; justify-content:flex-start;}
.kl {font-size:.82rem; color:#6f6f6f;}
.kv {font-family:'Newsreader',Georgia,serif; font-size:2rem; color:#111; line-height:1.1; font-weight:500;}
.ksep {width:1px; align-self:stretch; background:#e6e6e6;}
.chip {background:#F4F4F4; border-radius:10px; padding:.7rem 1rem; display:flex; align-items:center;
       gap:1rem; flex:1; justify-content:space-between;}
.chip .kv {font-size:1.7rem;}
@media (max-width: 900px) {.kpirow {grid-template-columns:1fr 1fr;}}

/* ---------- html bar charts ---------- */
.trow {display:flex; align-items:center; gap:.9rem; margin:1.1rem 0;}
.tlab {width:92px; font-size:.78rem; color:#555; flex-shrink:0; word-break:break-word;}
.tbar {height:64px; border-radius:3px;}
.tsent {font-size:.78rem; color:#666; white-space:nowrap;}
.wrow {display:flex; align-items:center; gap:.7rem; margin:.5rem 0; font-size:.78rem; color:#444;}
.wlab {width:88px; flex-shrink:0;}
.wtrack {flex:1;}
.wbar {height:14px; border-radius:2px;}
.wnum {width:38px; text-align:right; color:#666;}
.insight {font-size:.92rem; color:#222; margin:.35rem 0;}
.insight:before {content:"●"; color:#111; font-size:.6rem; margin-right:.6rem; vertical-align:middle;}

/* ---------- widgets ---------- */
div[class*="st-key-card_top"] {padding:.55rem .8rem;}
.stTextInput input, .stTextArea textarea {border-radius:9px;}
.stDownloadButton button, .stButton button[kind="primary"] {background:#111 !important; color:#fff !important;
    border-radius:9px; border:1px solid #111; font-weight:500;}
.stDownloadButton button *, .stButton button[kind="primary"] * {color:#fff !important;}
.stButton button, [data-testid="stPopover"] button {border-radius:9px;}
.result {border-radius:14px; padding:1.3rem 1.5rem; color:#fff; text-align:center;}
.result .big {font-family:'Newsreader',Georgia,serif; font-size:2.5rem; font-weight:600;}
.note {background:#F4F4F4; border-left:4px solid #111; padding:.85rem 1.1rem; border-radius:8px; font-size:.92rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Setting things up (one-time, ~20 s)…")
def get_builtin():
    raw = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    ds, info = core.build_dataset(raw, "text", "sentiment")
    results, fitted, cms, n_tr, n_te = core.train_all(ds)
    return ds, info, results, fitted, cms, n_tr, n_te


BUILTIN_DS, BUILTIN_INFO, RESULTS, FITTED, CMS, N_TR, N_TE = get_builtin()
DEFAULT_VEC, DEFAULT_MODEL = FITTED[("TF-IDF", "Logistic Regression")]

ss = st.session_state
if "data" not in ss:
    ss.data, ss.info = BUILTIN_DS, BUILTIN_INFO
    ss.data_name = "Banglish sample dataset"
if "_goto" in ss:                       # programmatic page change (before the radio exists)
    ss["nav"] = ss.pop("_goto")

# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #
ICON = {
    "mail": '<svg width="22" height="22" viewBox="0 0 24 24"><rect x="2" y="5" width="20" height="14" rx="2" fill="#d92d20"/><path d="M3 7l9 6 9-6" fill="none" stroke="#fff" stroke-width="2"/></svg>',
    "chat": '<svg width="22" height="22" viewBox="0 0 24 24"><path d="M3 4h18v13H9l-6 4z" fill="#7c3aed"/><path d="M7 9h10M7 13h7" stroke="#fff" stroke-width="2"/></svg>',
    "thumb": '<svg width="24" height="24" viewBox="0 0 24 24"><path d="M2 10h4v11H2zM8 10l4-8c1.6 0 2.6 1.1 2.6 2.6V8H20c1.1 0 2 1 1.7 2.2l-1.6 8C19.9 19.3 19 20 18 20H8z" fill="#1d6fdc"/></svg>',
}


def card(key, title, legend=False):
    """Open a white card container with a title row. Use as: with card(...):"""
    box = st.container(key=f"card_{key}")
    leg = ""
    if legend:
        leg = '<div class="legend">' + "".join(
            f'<span><i style="background:{COLORS[s]}"></i>{s.title()}</span>' for s in BY_SENT) + "</div>"
    with box:
        st.markdown(f'<div class="ct"><span>{escape(title)}</span>{leg}</div>', unsafe_allow_html=True)
    return box


def style_fig(fig, h=300):
    fig.update_layout(height=h, margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", size=12, color="#555"))
    return fig


def show(fig, h=300):
    st.plotly_chart(style_fig(fig, h), width="stretch", config={"displayModeBar": False})


def fmt(n):
    return f"{int(n):,}"


def share(df):
    vc = df["sentiment"].value_counts(normalize=True).reindex(ORDER).fillna(0) * 100
    return vc


def header(title, data_page=True):
    """Top bar + title row + filters. Returns the filtered DataFrame (or None)."""
    df = ss.data
    q = ""
    if data_page:
        with st.container(key="card_top"):
            c1, c2 = st.columns([12, 1])
            q = c1.text_input("Search", key="q", placeholder="Search feedback…", label_visibility="collapsed")
            c2.markdown('<div class="avatar">SB</div>', unsafe_allow_html=True)

    t1, t2, t3 = st.columns([5, 1.5, 1.4], vertical_alignment="bottom")
    src = "Labels from file" if ss.info["source"] == "labels" else "Sentiment predicted by built-in model"
    t1.markdown(f'<div class="ptitle">{escape(title)}</div>'
                f'<span class="pill">{escape(ss.data_name)} · {fmt(len(df))} rows · {src}</span>',
                unsafe_allow_html=True)
    if not data_page:
        return None

    with t2.popover("Filter by", icon=":material/filter_alt:", width="stretch"):
        sel = st.multiselect("Sentiment", ORDER, default=ORDER, key="f_sent")
        dr = None
        if "date" in df.columns and df["date"].notna().any():
            lo, hi = df["date"].min().date(), df["date"].max().date()
            dr = st.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi, key="f_date")

    view = df[df["sentiment"].isin(sel)]
    if dr is not None and isinstance(dr, (tuple, list)) and len(dr) == 2:
        view = view[(view["date"] >= pd.Timestamp(dr[0])) & (view["date"] < pd.Timestamp(dr[1]) + pd.Timedelta(days=1))]
    if q:
        view = view[view["text"].str.contains(q, case=False, na=False, regex=False)]

    export_cols = [c for c in ["text", "sentiment", "predicted", "confidence", "channel", "date"] if c in view.columns]
    t3.download_button("Export Data", view[export_cols].to_csv(index=False).encode("utf-8-sig"),
                       "sentiment_export.csv", "text/csv", icon=":material/ios_share:", width="stretch")
    st.write("")
    if view.empty:
        st.warning("No rows match the current search / filters.")
        return None
    return view


def kpi_row(view):
    s = share(view)
    big = (f'<div class="kcard big"><div><div class="kl">Total Feedback</div><div class="kv">{fmt(len(view))}</div></div>'
           f'<div class="ksep"></div>'
           + "".join(f'<div class="chip"><span class="kl">{n}</span><span class="kv">{s[k]:.0f}%</span></div>'
                     for n, k in [("Positive", "positive"), ("Neutral", "neutral"), ("Negative", "negative")])
           + "</div>")
    if "channel" in view.columns:
        top = view["channel"].value_counts().head(3)
        smalls = list(zip(top.index, top.values))
    else:
        smalls = [("Avg. words", f"{view['words'].mean():.1f}"), ("Unique texts", fmt(view["clean"].nunique())),
                  ("With emoji", f"{view['has_emoji'].mean()*100:.0f}%")]
    while len(smalls) < 3:
        smalls.append(("—", "—"))
    icons = ["mail", "chat", "thumb"]
    small_html = "".join(
        f'<div class="kcard"><div><div class="kl">{escape(str(l))}</div>'
        f'<div class="kv">{escape(fmt(v)) if isinstance(v, (int, np.integer)) else escape(str(v))}</div></div>{ICON[icons[i]]}</div>'
        for i, (l, v) in enumerate(smalls))
    st.markdown(f'<div class="kpirow">{big}{small_html}</div>', unsafe_allow_html=True)


def donut(sub, label, key):
    vc = sub["sentiment"].value_counts().reindex(["neutral", "negative", "positive"]).fillna(0)
    fig = go.Figure(go.Pie(labels=[s.title() for s in vc.index], values=vc.values, hole=0.74, sort=False,
                           direction="clockwise", rotation=0, marker=dict(colors=[ORANGE, RED, GREEN]),
                           textinfo="none", hovertemplate="%{label}: %{percent}<extra></extra>"))
    fig.update_layout(showlegend=False, annotations=[dict(text=escape(str(label))[:18], x=0.5, y=0.5,
                                                          showarrow=False, font=dict(size=13, color="#444"))])
    show(fig, 265)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_sentiment():
    view = header("Sentiment Analysis")
    if view is None:
        return
    kpi_row(view)

    c1, c2 = st.columns([1, 1.45])
    with c1:
        pct, xtitle, xs = core.trend_frame(view)
        with card("trend", "Sentiment Trend Overview", legend=True):
            if len(pct) >= 2:
                fig = go.Figure()
                for s in BY_SENT:
                    fig.add_trace(go.Scatter(x=xs, y=pct[s], mode="lines", name=s.title(),
                                             line=dict(color=COLORS[s], width=2, shape="spline"),
                                             hovertemplate="%{y:.0f}%"))
                fig.update_layout(showlegend=False, hovermode="x unified")
                fig.update_yaxes(title="Sentiment Percentage", ticksuffix="%", gridcolor="#eee",
                                 griddash="dot", rangemode="tozero")
                fig.update_xaxes(title=xtitle, showgrid=False)
                show(fig, 275)
            else:
                st.info("Not enough data points to draw a trend.")
    with c2:
        with card("dist", "Sentiment Distribution by Channel" if "channel" in view.columns
                  else "Sentiment Distribution by Segment", legend=True):
            if "channel" in view.columns:
                groups = [(c, view[view.channel == c]) for c in view["channel"].value_counts().head(3).index]
            else:
                groups = [("All texts", view), ("With emoji", view[view.has_emoji]), ("No emoji", view[~view.has_emoji])]
            groups = [(n, g) for n, g in groups if len(g)]
            cols = st.columns(len(groups))
            for i, (n, g) in enumerate(groups):
                with cols[i]:
                    donut(g, n, f"d{i}")

    c3, c4 = st.columns([1.05, 1])
    with c3:
        with card("themes", "Top 3 Feedback Themes / Keywords"):
            kt = core.keyword_table(view, 3)
            if kt.empty:
                st.info("No keywords found.")
            else:
                mx = kt["total"].max()
                html = ""
                for _, r in kt.iterrows():
                    w = 25 + 75 * r["total"] / mx
                    html += (f'<div class="trow"><div class="tlab">{escape(r["word"])}<br>'
                             f'<span style="color:#999">{fmt(r["total"])} texts</span></div>'
                             f'<div class="tbar" style="width:{w*0.55:.0f}%;background:{COLORS[r["dominant"]]}"></div>'
                             f'<div class="tsent">Sentiment: {r["dominant"].title()}</div></div>')
                st.markdown(html, unsafe_allow_html=True)
    with c4:
        with card("words", "Word Frequency by Sentiment"):
            pick = st.segmented_control("Sentiment", ["All"] + ORDER, default="All", key="wf_pick",
                                        label_visibility="collapsed") or "All"
            tw = core.top_words(view, pick, 10)
            if tw.empty:
                st.info("No words found.")
            else:
                mx, n = tw["count"].max(), len(tw)
                html = ""
                for i, r in tw.iterrows():
                    g = int(17 + (200 - 17) * i / max(n - 1, 1))
                    html += (f'<div class="wrow"><div class="wlab">{escape(r["word"]).title()}</div>'
                             f'<div class="wtrack"><div class="wbar" style="width:{r["count"]/mx*100:.0f}%;'
                             f'background:rgb({g},{g},{g})"></div></div><div class="wnum">{fmt(r["count"])}</div></div>')
                st.markdown(html, unsafe_allow_html=True)

    with card("insights", "Key insights"):
        s = share(view)
        dom = s.idxmax()
        out = [f"<b>{dom.title()}</b> is the dominant sentiment: {s[dom]:.0f}% of {fmt(len(view))} texts."]
        neg = core.top_words(view, "negative", 1)
        if not neg.empty and (view.sentiment == "negative").any():
            out.append(f"Most mentioned word in <b>negative</b> feedback: <b>{escape(neg.word[0])}</b> ({fmt(neg['count'][0])} texts).")
        e, n_ = view[view.has_emoji], view[~view.has_emoji]
        if len(e) >= 30 and len(n_) >= 30:
            out.append(f"Texts with emojis are <b>{(e.sentiment=='positive').mean()*100:.0f}%</b> positive vs "
                       f"<b>{(n_.sentiment=='positive').mean()*100:.0f}%</b> without emojis.")
        if ss.info["source"] == "model":
            out.append("Sentiments were <b>predicted</b> by the built-in Banglish model; accuracy is best on Romanized Bangla–English text.")
        st.markdown("".join(f'<div class="insight">{o}</div>' for o in out), unsafe_allow_html=True)


def page_overview():
    view = header("Overview")
    if view is None:
        return
    kpi_row(view)
    a, b = st.columns(2)
    with a:
        with card("o1", "Texts per sentiment", legend=True):
            vc = view["sentiment"].value_counts().reindex(BY_SENT).fillna(0)
            fig = go.Figure(go.Bar(x=[s.title() for s in vc.index], y=vc.values, marker_color=[COLORS[s] for s in vc.index],
                                   text=[fmt(v) for v in vc.values], textposition="outside"))
            fig.update_yaxes(gridcolor="#eee", griddash="dot")
            show(fig, 290)
    with b:
        with card("o2", "Words per text", legend=True):
            fig = px.histogram(view, x="words", color="sentiment", barmode="overlay", opacity=.75,
                               color_discrete_map=COLORS, category_orders={"sentiment": BY_SENT},
                               labels={"words": "Words per text"})
            fig.update_layout(showlegend=False)
            fig.update_yaxes(gridcolor="#eee", griddash="dot", title="Texts")
            show(fig, 290)
    c, d = st.columns(2)
    with c:
        with card("o3", "Top emojis and their sentiment", legend=True):
            emo = (view.assign(emoji=view["text"].map(emojis_in)).explode("emoji").dropna(subset=["emoji"])
                   .groupby(["emoji", "sentiment"]).size().reset_index(name="n"))
            if emo.empty:
                st.info("No emojis in this data.")
            else:
                top = emo.groupby("emoji")["n"].sum().nlargest(12).index
                fig = px.bar(emo[emo.emoji.isin(top)], x="emoji", y="n", color="sentiment", color_discrete_map=COLORS,
                             category_orders={"sentiment": BY_SENT}, labels={"n": "Count", "emoji": ""})
                fig.update_layout(showlegend=False)
                fig.update_yaxes(gridcolor="#eee", griddash="dot")
                show(fig, 300)
    with d:
        with card("o4", "Word cloud"):
            pick = st.segmented_control("WC", ["All"] + ORDER, default="All", key="wc_pick",
                                        label_visibility="collapsed") or "All"
            sub = view if pick == "All" else view[view.sentiment == pick]
            freq = Counter(w for s in sub["clean"] for w in s.split() if w not in core.STOPWORDS and len(w) > 2)
            if freq:
                cm = {"All": "Greys", "positive": "summer", "neutral": "copper", "negative": "autumn"}[pick]
                wc = WordCloud(width=800, height=330, background_color="white", colormap=cm).generate_from_frequencies(freq)
                st.image(wc.to_array(), width="stretch")
            else:
                st.info("No words to show.")

    with card("o5", "Dataset details"):
        i = ss.info
        rows = {"Source": ss.data_name, "Rows analysed": fmt(i["rows_used"]), "Rows skipped (no usable text)": fmt(i["dropped_empty"]),
                "Text column": i["text_col"], "Sentiment": "from file column “%s”" % i["label_col"] if i["source"] == "labels" else "predicted by built-in model",
                "Date column": i["date_col"] or "—", "Channel column": i["channel_col"] or "—"}
        if i.get("agreement") is not None:
            rows["Agreement with built-in model"] = f"{i['agreement']*100:.1f}%"
        st.dataframe(pd.DataFrame({"Item": rows.keys(), "Value": [str(v) for v in rows.values()]}),
                     hide_index=True, width="stretch")
        for n in i["notes"]:
            st.warning(n)


def page_channels():
    view = header("Feedback Channels")
    if view is None:
        return
    if "channel" not in view.columns:
        with card("ch0", "No channel column"):
            st.info("This dataset has no channel / source / platform column. Upload a file that includes one "
                    "(e.g. Email, Chat, Social Media) on the **Upload & Analyze** page to see a per-channel breakdown.")
        return
    kpi_row(view)
    g = view.groupby(["channel", "sentiment"]).size().unstack(fill_value=0).reindex(columns=ORDER, fill_value=0)
    g["Total"] = g.sum(axis=1)
    g = g.sort_values("Total", ascending=False)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        with card("ch1", "Sentiment mix per channel", legend=True):
            p = g[ORDER].div(g[ORDER].sum(axis=1), axis=0) * 100
            fig = go.Figure()
            for s in BY_SENT:
                fig.add_trace(go.Bar(y=p.index, x=p[s], name=s.title(), orientation="h", marker_color=COLORS[s],
                                     hovertemplate="%{x:.0f}%"))
            fig.update_layout(barmode="stack", showlegend=False)
            fig.update_xaxes(ticksuffix="%", range=[0, 100], gridcolor="#eee", griddash="dot")
            fig.update_yaxes(autorange="reversed")
            show(fig, max(260, 55 * len(p) + 60))
    with c2:
        with card("ch2", "Channel table"):
            t = g.copy()
            t["% positive"] = (t["positive"] / t["Total"] * 100).round(1)
            t["% negative"] = (t["negative"] / t["Total"] * 100).round(1)
            st.dataframe(t[["Total", "% positive", "% negative"]], width="stretch")


def page_predict():
    header("Predict", data_page=False)
    examples = ["boss er eta to masti chilo", "assignment ta mone hoy average choltese",
                "bus e ekdom boring atke gelam", "Chayer adda ta shunlam kopa hoyeche"]
    ss.setdefault("txt", examples[0])
    c1, c2 = st.columns([1.15, 1])
    with c1:
        with card("p1", "Try your own sentence"):
            ss.txt = st.text_area("Text", ss.txt, height=110, label_visibility="collapsed")
            ec = st.columns(len(examples))
            for i, ex in enumerate(examples):
                if ec[i].button(f"Example {i+1}", width="stretch", key=f"ex{i}"):
                    ss.txt = ex
                    st.rerun()
            m1, m2 = st.columns(2)
            feat = m1.selectbox("Features", ["TF-IDF", "BoW"])
            clf = m2.selectbox("Classifier", ["Logistic Regression", "Linear SVM", "Naive Bayes"])
    vec, model = FITTED[(feat, clf)]
    text = ss.txt.strip()
    with c2:
        with card("p2", "Result"):
            if text:
                probs = core.predict_proba([text], vec, model).iloc[0]
                lab = probs.idxmax()
                st.markdown(f'<div class="result" style="background:{COLORS[lab]}"><div>Predicted sentiment</div>'
                            f'<div class="big">{lab.upper()}</div><div>confidence {probs.max()*100:.1f}%</div></div>',
                            unsafe_allow_html=True)
                fig = go.Figure(go.Bar(x=probs[BY_SENT].values * 100, y=[s.title() for s in BY_SENT], orientation="h",
                                       marker_color=[COLORS[s] for s in BY_SENT],
                                       text=[f"{probs[s]*100:.1f}%" for s in BY_SENT], textposition="auto"))
                fig.update_xaxes(range=[0, 100], title="Probability (%)", gridcolor="#eee")
                fig.update_yaxes(autorange="reversed")
                show(fig, 190)
            else:
                st.info("Type something to see a prediction.")
    if text:
        cleaned = clean_text(text)
        known = [w for w in cleaned.split() if w in vec.vocabulary_]
        with card("p3", "What the model sees"):
            st.markdown(f"**Cleaned text:** `{cleaned or '—'}`  \n**Recognised words:** "
                        f"{', '.join(f'`{w}`' for w in known) or '_none_'}")
            if not known:
                st.warning("None of these words appear in the training vocabulary, so the prediction is unreliable.")


def page_lab():
    header("Model Lab", data_page=False)
    st.caption(f"Built-in model trained on the Banglish sample: **{fmt(N_TR)}** unique training texts, **{fmt(N_TE)}** test texts "
               "(stratified 80/20 split, near-duplicates removed first).")
    best = RESULTS.sort_values(["F1", "Accuracy"], ascending=False, kind="stable").iloc[0]
    a, b = st.columns([1.2, 1])
    with a:
        with card("l1", "Macro F1: BoW vs TF-IDF"):
            fig = px.bar(RESULTS, x="Model", y="F1", color="Feature", barmode="group", text_auto=".3f",
                         color_discrete_sequence=["#111111", "#9a9a9a"])
            fig.update_yaxes(range=[max(0, RESULTS.F1.min() - .05), 1.0], gridcolor="#eee", griddash="dot")
            show(fig, 330)
    with b:
        with card("l2", "Confusion matrix"):
            m1, m2 = st.columns(2)
            pf = m1.selectbox("Feature", ["TF-IDF", "BoW"], key="cmf")
            pm = m2.selectbox("Model", ["Logistic Regression", "Linear SVM", "Naive Bayes"], key="cmm")
            fig = px.imshow(CMS[(pf, pm)], x=ORDER, y=ORDER, text_auto=True, color_continuous_scale="Greys",
                            labels=dict(x="Predicted", y="Actual"))
            fig.update_coloraxes(showscale=False)
            show(fig, 270)
    with card("l3", "All results"):
        st.dataframe(RESULTS.sort_values("F1", ascending=False).style.format(
            {c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1"]}), hide_index=True, width="stretch")
    with card("l4", "Most influential words (Logistic Regression + TF-IDF)"):
        v_, m_ = FITTED[("TF-IDF", "Logistic Regression")]
        names = np.array(v_.get_feature_names_out())
        cc = st.columns(3)
        for i, s in enumerate(m_.classes_):
            idx = np.argsort(m_.coef_[i])[-10:]
            fig = px.bar(x=m_.coef_[i][idx], y=names[idx], orientation="h", title=s.title(),
                         color_discrete_sequence=[COLORS[s]], labels={"x": "weight", "y": ""})
            with cc[i]:
                show(fig, 320)


def page_explorer():
    view = header("Data Explorer")
    if view is None:
        return
    st.caption(f"{fmt(len(view))} rows")
    cols = [c for c in ["text", "sentiment", "predicted", "confidence", "channel", "date", "words"] if c in view.columns]
    with card("ex", "Rows"):
        st.dataframe(view[cols], hide_index=True, width="stretch", height=480)


TEMPLATE = ("text,sentiment,date,channel\n"
            "boss er eta to masti chilo,positive,2026-11-01,Social Media\n"
            "bus e ekdom boring atke gelam,negative,2026-11-02,Email\n"
            "class er normal asol,neutral,2026-11-03,Chat\n").encode()


def page_upload():
    header("Upload & Analyze", data_page=False)
    with card("u1", "1 · Upload your dataset"):
        st.markdown("Upload a **CSV or Excel** file with a column of text (reviews, comments, feedback…). "
                    "Optional columns: **sentiment labels**, **date**, **channel**. If you don't have labels, "
                    "the built-in model predicts the sentiment for every row.")
        st.caption("Works best on Romanized Bangla–English text. Bangla-script text isn't supported.")
        up = st.file_uploader("Dataset", type=["csv", "tsv", "txt", "xlsx", "xls"], label_visibility="collapsed")
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("Download template", TEMPLATE, "template.csv", "text/csv", width="stretch")
        if d2.button("Use sample data", width="stretch"):
            ss.data, ss.info, ss.data_name = BUILTIN_DS, BUILTIN_INFO, "Banglish sample dataset"
            ss["_goto"] = "Sentiment Analysis"
            st.rerun()

    if not up:
        return
    try:
        raw = core.read_upload(up.name, up.getvalue())
    except Exception as e:
        st.error(f"Could not read this file: {e}")
        return
    if raw.empty or raw.shape[1] == 0:
        st.error("The file is empty.")
        return

    fid = f"{up.name}_{up.size}"
    g = core.guess_columns(raw)
    cols = list(raw.columns)
    none = "— none —"

    with card("u2", "2 · Check the columns"):
        st.dataframe(raw.head(5), hide_index=True, width="stretch")
        st.caption(f"{fmt(len(raw))} rows · {raw.shape[1]} columns")
        c = st.columns(4)

        def pick(col, label, guess, optional):
            opts = ([none] if optional else []) + cols
            idx = opts.index(guess) if guess in opts else 0
            v = col.selectbox(label, opts, index=idx, key=f"{label}_{fid}")
            return None if v == none else v

        text_col = pick(c[0], "Text column", g["text"], False)
        label_col = pick(c[1], "Sentiment column", g["label"], True)
        date_col = pick(c[2], "Date column", g["date"], True)
        chan_col = pick(c[3], "Channel column", g["channel"], True)
        go_ = st.button("Analyze dataset", type="primary", icon=":material/analytics:")

    if go_:
        with st.spinner("Analysing…"):
            try:
                ds, info = core.build_dataset(raw, text_col, label_col, date_col, chan_col, DEFAULT_VEC, DEFAULT_MODEL)
            except Exception as e:
                st.error(str(e))
                return
        ss.data, ss.info, ss.data_name = ds, info, up.name
        if info["truncated"]:
            st.toast("File truncated to the first 100,000 rows.")
        ss["_goto"] = "Sentiment Analysis"
        st.rerun()


def page_about():
    header("About", data_page=False)
    best = RESULTS.sort_values(["F1", "Accuracy"], ascending=False, kind="stable").iloc[0]
    with card("a1", "Project summary"):
        st.markdown(f"""
**SentiBangla** classifies Romanized Bangla–English (“Banglish”) text as *positive*, *neutral* or *negative*,
and turns any uploaded text dataset into an interactive sentiment dashboard.

**Pipeline:** raw text → cleaning (lower-case, strip emoji/symbols, collapse stretched letters) → de-duplication →
BoW / TF-IDF (1–2-grams) → Naive Bayes · Logistic Regression · Linear SVM → evaluation.

**Findings on the sample data**
- Classes are balanced (~33% each), so accuracy is a fair metric.
- All six model/feature combinations score within {RESULTS.F1.max() - RESULTS.F1.min():.3f} F1 of each other
  (top: **{best.Feature} + {best.Model}**, macro F1 {best.F1:.3f}).
- Cleaning reveals **{BUILTIN_INFO['rows_used'] - BUILTIN_DS['clean'].nunique():,} near-duplicate texts** that exact matching misses;
  they are removed before the train/test split to avoid inflated scores.
""")
        st.markdown('<div class="note"><b>Honest caveat:</b> ≈100% accuracy usually means the data is templated '
                    '(few sentiment words per class). The model is excellent on this dataset but will be weaker on real, messy '
                    'social-media text. Next step: evaluate on independent data or fine-tune XLM-R / BanglaBERT.</div>',
                    unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Sidebar + routing
# --------------------------------------------------------------------------- #
PAGES = {
    "Overview": (":material/space_dashboard:", page_overview),
    "Sentiment Analysis": (":material/sentiment_satisfied:", page_sentiment),
    "Feedback Channels": (":material/forum:", page_channels),
    "Predict": (":material/bolt:", page_predict),
    "Data Explorer": (":material/table_view:", page_explorer),
    "Upload & Analyze": (":material/upload_file:", page_upload),
    "Model Lab": (":material/science:", page_lab),
    "About": (":material/info:", page_about),
}
ss.setdefault("nav", "Sentiment Analysis")

with st.sidebar:
    st.markdown('<div class="logo"><svg width="26" height="26" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" fill="#fff"/>'
                '<circle cx="15" cy="12" r="6" fill="#0f0f0f"/></svg>SENTIBANGLA</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed",
                    format_func=lambda p: f"{PAGES[p][0]} {p}")
    st.markdown(f'<div class="side-foot">Dataset<br><b>{escape(ss.data_name)}</b><br>{fmt(len(ss.data))} rows</div>',
                unsafe_allow_html=True)

PAGES[page][1]()
