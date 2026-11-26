# 💬 Banglish Sentiment Studio

Sentiment analysis for Romanized Bangla–English (code-mixed) text, with a Jupyter notebook and a Streamlit dashboard.

## Highlights
- 25,000 labelled texts (positive / neutral / negative), ~33% each
- Cleaning pipeline: lower-casing, symbol/emoji removal, stretched-letter collapsing
- Found and removed **~10% near-duplicates** that exact matching missed (prevents train/test leakage)
- BoW vs TF-IDF × Naive Bayes / Logistic Regression / Linear SVM, with cross-validation
- Sanity checks: emoji-only baseline, unseen sentences, honest discussion of why scores are ~100%
- Streamlit app: live prediction, dashboard, model lab, data explorer, batch CSV prediction

## Run it
```bash
pip install -r requirements.txt
jupyter notebook Banglish_Sentiment_Analysis.ipynb   # analysis
streamlit run app.py                                 # dashboard (first start trains models, ~20 s)
```

## Structure
```
app.py                              Streamlit app
Banglish_Sentiment_Analysis.ipynb   Full analysis notebook
data/Banglish_Dataset.csv           Dataset
.streamlit/config.toml              Theme
requirements.txt
```

## Limitations
The dataset is templated (few sentiment words and sentence patterns per class), so ~100% accuracy overstates real-world performance. Next step: test on independent real-world data or fine-tune XLM-R / BanglaBERT.
