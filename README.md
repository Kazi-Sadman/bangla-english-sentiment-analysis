# 💬 SentiBangla — Sentiment Analysis Dashboard

Sentiment analysis for Romanized Bangla–English (code-mixed) text, with a Jupyter notebook and a
Streamlit dashboard. **Upload any CSV/Excel dataset and the dashboard analyses it.**

## Highlights
- 25,000 labelled sample texts (positive / neutral / negative), ~33% each
- Cleaning pipeline + detection of **~10% near-duplicates** (removed before the split → no leakage)
- BoW vs TF-IDF × Naive Bayes / Logistic Regression / Linear SVM, cross-validated
- Dashboard: KPIs, sentiment trend, distribution donuts, top keywords, word frequency, insights
- **Upload & Analyze:** auto-detects text / label / date / channel columns; predicts sentiment if no labels
- Predict any sentence live, explore/search/export data, compare models

## Run it
```bash
pip install -r requirements.txt
jupyter notebook Banglish_Sentiment_Analysis.ipynb   # analysis
streamlit run app.py                                 # dashboard (first start trains models, ~20 s)
```

## Structure
```
app.py                              Streamlit UI (black sidebar, card layout)
core.py                             Cleaning, labelling, modelling, analytics helpers
Banglish_Sentiment_Analysis.ipynb   Full analysis notebook
data/Banglish_Dataset.csv           Sample dataset
.streamlit/config.toml              Theme
```

## Limitations
- The sample data is templated, so ≈100% accuracy overstates real-world performance.
- The built-in model is trained on Romanized Bangla–English. For other languages (e.g. English reviews)
  upload a file **with a sentiment column** — otherwise predictions will be unreliable.
- Bangla-script text isn't supported (only Latin letters are kept).
