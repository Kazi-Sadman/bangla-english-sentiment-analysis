# 💬 SentiBangla — Sentiment Analysis Dashboard

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://bangla-english-sentiment-analysis-8qqdy33acczqyxs2ihkvfr.streamlit.app/)

Sentiment analysis for Romanized Bangla–English (code-mixed) text, with a Jupyter notebook and a Streamlit dashboard. **Upload any CSV/Excel dataset and the dashboard analyses it.**

🔗 **Live App:** [bangla-english-sentiment-analysis.streamlit.app](https://bangla-english-sentiment-analysis-8qqdy33acczqyxs2ihkvfr.streamlit.app/)

![SentiBangla Dashboard Overview](assets/dashboard_overview.png)

<!-- Replace `assets/dashboard_overview.png` with the actual path where you save your screenshot in your repo -->

## Highlights

- 25,000 labelled sample texts (positive / neutral / negative), ~33% each
- Cleaning pipeline + detection of **~10% near-duplicates** (removed before the split → no leakage)
- BoW vs TF-IDF × Naive Bayes / Logistic Regression / Linear SVM, cross-validated
- **Dashboard:** KPIs (total feedback, avg. words, unique texts, emoji share), sentiment distribution, words-per-text histogram, emoji sentiment breakdown, word cloud, and channel insights
- **Upload & Analyze:** auto-detects text / label / date / channel columns; predicts sentiment if no labels
- Predict any sentence live, explore/search/export data, compare models

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Banglish_Sentiment_Analysis.ipynb   # analysis
streamlit run app.py                                 # dashboard (first start trains models, ~20 s)
```
