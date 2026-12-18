# Member 5 – Streamlit Dashboard (Egyptian-Arabic corpus, source classification)

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Python 3.10+. No Spark or Java needed.

## Demo flow (≈5 min)
1. **Overview** – headline numbers and the scope note (source classification, not quality scoring).
2. **Dataset & cleaning** – 18 sources, quality audit, funnel 3.31M → 2.28M.
3. **Exploratory analysis** – length stats, token spelling variants, 2010 dominance, class imbalance.
4. **Model results** – LR vs RF vs majority baseline (accuracy, weighted/macro F1, Cohen's κ).
5. **Per-class & confusion matrix** – interactive, raw or row-normalised, from the full 396,591 predictions.
6. **Scalability** – PySpark preprocessing time vs data size and workers.
7. **Live demo** – paste Arabic text → predicted source + probabilities.

## How it connects to the real model
`predictor.py` re-implements the saved Spark pipeline in pure Python (same regex cleaning, Tokenizer, 62-word
stopword list, HashingTF with murmur3 seed 42 / 10,000 features, IDF) and applies the saved Logistic Regression
coefficients (`data/model_params.npz`, exported from `logistic_regression_model` and `tfidf_pipeline_model`).
Verified against Spark: feature vectors identical on 3,000/3,000 test rows; predictions equal on 2,990/2,990 rows
of the saved LR prediction sample.

## Data (`data/`)
Metrics, per-class tables and confusion matrices were recomputed from the full prediction Parquet files and match the
report (acc 0.7936 / 0.6035, macro-F1 0.2422 / 0.0589, κ 0.6066 / 0.0904). EDA tables come from Member 1's CSVs.

## Known issues to resolve
* Scalability CSV (`table_iv_scalability.csv`) differs from the report's Table VI – decide which run is final.
* The RF model is not used in the live demo (only the best model, Logistic Regression).
