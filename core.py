"""
core.py — data loading, cleaning, labelling, modelling helpers (no Streamlit here).
Used by app.py; can also be imported in notebooks / tests.
"""
import io
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ORDER = ["negative", "neutral", "positive"]

STOPWORDS = {
    # Banglish
    "ta", "er", "e", "ei", "oi", "amar", "ami", "tumi", "apni", "se", "amra", "tara",
    "eta", "oita", "ekta", "hoy", "hoyeche", "hocche", "hoise", "korte", "kore",
    "korlam", "koreche", "hobe", "chilo", "hote", "diye", "niye", "jabo", "gelo",
    "gelam", "asche", "ache", "nai", "na", "ekhon", "ekdom", "sotti", "onek", "khub",
    "to", "ki", "ar", "so", "bas", "puro",
    # common English
    "the", "a", "an", "is", "are", "was", "were", "of", "and", "in", "it", "this", "that",
    "for", "i", "my", "me", "with", "on", "at", "be", "as", "have", "has", "had", "they",
    "we", "you", "he", "she", "but", "or", "its", "been", "from", "your", "our",
}


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_text(t) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)           # drops emojis / digits / punctuation
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)      # "mastiiiii" -> "mastii"
    return " ".join(t.split())


def emojis_in(t):
    return [c for c in str(t) if ord(c) > 0x2000 and c not in "\ufe0f\u200d"]


# --------------------------------------------------------------------------- #
# Reading uploads + guessing columns
# --------------------------------------------------------------------------- #
def read_upload(name: str, raw: bytes) -> pd.DataFrame:
    """Read a CSV / TSV / TXT / Excel upload into a DataFrame."""
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    last = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError as e:
            last = e
    raise ValueError(f"Could not decode the file ({last})")


def guess_columns(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    low = {c: str(c).lower() for c in cols}

    def find(keys, exclude=()):
        for k in keys:                       # keyword priority order
            for c in cols:
                if c not in exclude and k in low[c]:
                    return c
        return None

    text = find(["text", "review", "comment", "feedback", "message", "sentence",
                 "tweet", "content", "body", "post"])
    if text is None:
        obj = [c for c in cols if df[c].dtype == object]
        if obj:
            text = max(obj, key=lambda c: df[c].astype(str).str.len().mean())
    used = {text}
    label = find(["sentiment", "label", "polarity", "class", "target"], used)
    used.add(label)
    date = find(["date", "time", "created", "timestamp"], used)
    used.add(date)
    channel = find(["channel", "source", "platform", "medium"], used)
    return dict(text=text, label=label, date=date, channel=channel)


_STR_MAP = {
    "positive": "positive", "pos": "positive", "good": "positive", "happy": "positive",
    "joy": "positive", "love": "positive",
    "negative": "negative", "neg": "negative", "bad": "negative", "sad": "negative",
    "angry": "negative", "hate": "negative",
    "neutral": "neutral", "neu": "neutral", "mixed": "neutral", "normal": "neutral",
}


def map_labels(s: pd.Series) -> pd.Series:
    """Map messy label values to positive / neutral / negative (NaN if unknown)."""
    mapped = s.astype(str).str.strip().str.lower().map(_STR_MAP)
    if mapped.isna().mean() > 0.5:
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() > 0.9:
            u = set(num.dropna().unique())
            if -1 in u and u <= {-1, 0, 1}:
                mapped = num.map({-1: "negative", 0: "neutral", 1: "positive"})
            elif u <= {0, 1}:
                mapped = num.map({0: "negative", 1: "positive"})
            elif u <= {0, 1, 2}:
                mapped = num.map({0: "negative", 1: "neutral", 2: "positive"})
    return mapped


# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
def proba_clean(cleaned, vec, model) -> pd.DataFrame:
    """Class probabilities for already-cleaned texts (columns = ORDER)."""
    X = vec.transform(list(cleaned))
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
    else:                                         # LinearSVC -> softmax of margins
        d = model.decision_function(X)
        e = np.exp(d - d.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
    return pd.DataFrame(p, columns=model.classes_)[ORDER]


def predict_proba(texts, vec, model) -> pd.DataFrame:
    return proba_clean([clean_text(t) for t in texts], vec, model)


def train_all(ds: pd.DataFrame):
    """Train 2 feature sets x 3 classifiers on a cleaned, labelled DataFrame."""
    dd = ds.drop_duplicates("clean")              # near-duplicates removed -> no leakage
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
            rows.append(dict(Feature=fname, Model=mname, Accuracy=accuracy_score(y_te, pred),
                             Precision=p, Recall=r, F1=f))
            cms[(fname, mname)] = confusion_matrix(y_te, pred, labels=ORDER)
            fitted[(fname, mname)] = (vec, m)
    return pd.DataFrame(rows), fitted, cms, len(X_tr), len(X_te)


# --------------------------------------------------------------------------- #
# Build the analysis dataset (used for the sample data AND every upload)
# --------------------------------------------------------------------------- #
def build_dataset(raw, text_col, label_col=None, date_col=None, channel_col=None,
                  vec=None, model=None, max_rows=100_000):
    """Returns (df, info). df columns: text, clean, words, has_emoji, sentiment,
    predicted, confidence, source, [date], [channel]."""
    info = dict(rows_in=len(raw), text_col=text_col, label_col=None, date_col=None,
                channel_col=None, source="model", agreement=None, truncated=False,
                notes=[])
    if len(raw) > max_rows:
        raw = raw.head(max_rows)
        info["truncated"] = True

    d = pd.DataFrame({"text": raw[text_col].values})
    if label_col:
        d["label_raw"] = raw[label_col].values
    if date_col:
        d["date"] = pd.to_datetime(raw[date_col].values, errors="coerce")
    if channel_col:
        d["channel"] = pd.Series(raw[channel_col].values).astype(str).str.strip().values

    d = d.dropna(subset=["text"])
    d["text"] = d["text"].astype(str)
    d["clean"] = d["text"].map(clean_text)
    n_before = len(d)
    d = d[d["clean"] != ""].copy()
    info["dropped_empty"] = n_before - len(d)
    if len(d) == 0:
        raise ValueError("No usable text found. Romanized (Latin-letter) text is required; "
                         "Bangla-script text is not supported by this model.")
    d["words"] = d["clean"].str.split().str.len()
    d["has_emoji"] = d["text"].map(lambda s: len(emojis_in(s)) > 0)

    if date_col:
        if d["date"].notna().mean() >= 0.5:
            info["date_col"] = date_col
        else:
            d = d.drop(columns="date")
            info["notes"].append(f"Column '{date_col}' could not be read as dates, so it was ignored.")
    if channel_col:
        info["channel_col"] = channel_col

    # predictions from the built-in model
    if vec is not None and model is not None:
        P = proba_clean(d["clean"], vec, model)
        d["predicted"] = P.idxmax(axis=1).values
        d["confidence"] = (P.max(axis=1) * 100).round(1).values

    # labels from the file (if usable)
    used_labels = False
    if label_col:
        mapped = map_labels(d["label_raw"])
        coverage = mapped.notna().mean()
        if coverage >= 0.8:
            used_labels = True
            d["sentiment"] = mapped
            info["label_col"] = label_col
            if "predicted" in d:
                ok = mapped.notna()
                info["agreement"] = float((mapped[ok] == d.loc[ok, "predicted"]).mean())
            d = d[d["sentiment"].notna()].copy()
        else:
            info["notes"].append(
                f"Column '{label_col}' doesn't look like sentiment labels "
                f"(only {coverage:.0%} recognised), so sentiment was predicted instead.")
        d = d.drop(columns="label_raw")

    if used_labels:
        info["source"] = "labels"
        if "predicted" not in d:
            d["predicted"] = d["sentiment"]
            d["confidence"] = np.nan
    else:
        if "predicted" not in d:
            raise ValueError("No labels available and no model supplied.")
        d["sentiment"] = d["predicted"]
    d["source"] = info["source"]
    info["rows_used"] = len(d)
    return d.reset_index(drop=True), info


# --------------------------------------------------------------------------- #
# Analytics helpers
# --------------------------------------------------------------------------- #
def top_words(df, sentiment=None, n=10):
    sub = df if sentiment in (None, "All") else df[df["sentiment"] == sentiment]
    c = Counter(w for s in sub["clean"] for w in set(s.split())
                if w not in STOPWORDS and len(w) > 2)
    return pd.DataFrame(c.most_common(n), columns=["word", "count"])


def keyword_table(df, n=3):
    """Most frequent keywords with the sentiment they appear in most."""
    per = {s: Counter(w for t in df.loc[df["sentiment"] == s, "clean"] for w in set(t.split())
                      if w not in STOPWORDS and len(w) > 2) for s in ORDER}
    total = Counter()
    for s in ORDER:
        total.update(per[s])
    rows = []
    for w, c in total.most_common(n):
        dom = max(ORDER, key=lambda s: per[s][w])
        rows.append(dict(word=w, total=c, dominant=dom))
    return pd.DataFrame(rows)


def trend_frame(df):
    """% of each sentiment over time (if dates exist) or by text length (words)."""
    if "date" in df.columns and df["date"].notna().any():
        d = df.dropna(subset=["date"])
        span = (d["date"].max() - d["date"].min()).days
        freq, fmt = ("D", "%d %b") if span <= 45 else (("W", "%d %b") if span <= 365 else ("MS", "%b %Y"))
        g = d.groupby([d["date"].dt.to_period(freq).dt.start_time, "sentiment"]).size().unstack(fill_value=0)
        g = g.reindex(columns=ORDER, fill_value=0)
        pct = g.div(g.sum(axis=1), axis=0) * 100
        if len(pct) >= 2:
            return pct, "By " + {"D": "day", "W": "week", "MS": "month"}[freq], pct.index
    g = df.groupby(["words", "sentiment"]).size().unstack(fill_value=0).reindex(columns=ORDER, fill_value=0)
    g = g[g.sum(axis=1) >= 20]
    pct = g.div(g.sum(axis=1), axis=0) * 100
    return pct, "By text length (words)", pct.index
