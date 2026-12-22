import json, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from pathlib import Path
from predictor import Predictor

D = Path(__file__).parent
st.set_page_config(page_title="Egyptian-Arabic Corpus Dashboard", page_icon="📊", layout="wide")

@st.cache_data
def csv(n): return pd.read_csv(D / n)
@st.cache_data
def js(n): return json.load(open(D / n, encoding="utf8"))
@st.cache_resource
def predictor(): return Predictor(str(D / "model_params.npz"), str(D / "labels.json"))

labels = js("labels.json"); M = js("overall_metrics.json")
PAGES = ["Overview", "Dataset & cleaning", "Exploratory analysis", "Model results",
         "Per-class & confusion matrix", "Scalability", "Live demo"]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption("Big Data Analytics project · MSA University\n\nArabic/Egyptian-dialect web corpus: source classification with PySpark MLlib")

# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Arabic / Egyptian-Dialect Web Corpus – Source Classification")
    st.caption("Big-data workflow: Excel → Parquet → PySpark preprocessing → TF-IDF → MLlib models → dashboard")
    c = st.columns(4)
    c[0].metric("Raw records", "3,312,395"); c[1].metric("After cleaning", "2,283,623", "68.9% kept")
    c[2].metric("Modelling records", "1,984,188", "1,587,597 train / 396,591 test")
    c[3].metric("Source classes", "16")
    c = st.columns(4)
    c[0].metric("Best model", "Logistic Regression")
    c[1].metric("Accuracy", f"{M['lr']['acc']:.4f}", f"{(M['lr']['acc']-M['lr']['maj'])*100:+.1f} pts vs majority baseline")
    c[2].metric("Weighted F1", f"{M['lr']['wf1']:.4f}")
    c[3].metric("Macro F1", f"{M['lr']['macro_f1']:.4f}", "weak on small classes", delta_color="off")
    st.info("**Scope note:** the models predict the **source corpus** of a text. They are *not* a direct text-quality "
            "score – the raw data has no quality labels.")
    st.markdown("""**Pages:** dataset & cleaning · exploratory analysis · model comparison · per-class results and
confusion matrices · scalability · and a **live demo** that runs the real saved TF-IDF pipeline and Logistic Regression model.""")

# ---------------------------------------------------------------- Dataset & cleaning
elif page == "Dataset & cleaning":
    st.header("Dataset & cleaning pipeline")
    src = csv("dataset_sources_table.csv").sort_values("rows", ascending=False)
    qa = csv("quality_audit.csv")
    t1, t2, t3 = st.tabs(["Sources", "Quality audit (before cleaning)", "Cleaning steps"])
    with t1:
        fig = px.bar(src, x="rows", y="file", orientation="h", log_x=True, text="rows",
                     title="Raw records per source (log scale)")
        fig.update_layout(yaxis=dict(autorange="reversed"), height=550); st.plotly_chart(fig, width="stretch")
        st.dataframe(src.rename(columns={"share_%": "share of raw (%)"}), width="stretch", hide_index=True)
    with t2:
        q = qa.copy(); q["dup_%"] = (q.exact_dups / q.rows * 100).round(1)
        q["short_<3w_%"] = (q.short_lt3_words * 100).round(1); q["non_arabic_%"] = (q.low_arabic * 100).round(1)
        m = st.selectbox("Metric", ["dup_%", "short_<3w_%", "non_arabic_%", "median_words"])
        fig = px.bar(q.sort_values(m), x=m, y="file", orientation="h", title=m); fig.update_layout(height=550)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(q[["file", "rows", "nulls", "exact_dups", "dup_%", "short_<3w_%", "non_arabic_%", "median_words", "mean_chars"]],
                     width="stretch", hide_index=True)
        st.caption(f"Overall: {qa.exact_dups.sum():,} exact duplicates ({qa.exact_dups.sum()/qa.rows.sum()*100:.1f}% of raw records).")
    with t3:
        cl = csv("cleaning_log.csv")
        fig = go.Figure(go.Funnel(y=cl.step, x=cl.rows_remaining, textinfo="value+percent initial"))
        fig.update_layout(title="Records remaining after each cleaning step", height=420)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(cl, width="stretch", hide_index=True)
        st.markdown("""**Second stage (PySpark):** strip URLs/mentions/hashtags/non-Arabic characters → remove diacritics & tatweel,
collapse letter elongation → normalise Alef (أإآ→ا), Taa Marbuta (ة→ه), Alef Maqsura (ى→ي) → drop texts with < 2 tokens
(**2,283,196** records kept) → Tokenizer → 62-word stopword list → HashingTF (10,000) → IDF (minDocFreq=5).""")

# ---------------------------------------------------------------- EDA
elif page == "Exploratory analysis":
    st.header("Exploratory analysis")
    ds = csv("descriptive_stats.csv").rename(columns={"Unnamed: 0": "stat"})
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Text length (cleaned corpus)"); st.dataframe(ds, width="stretch", hide_index=True)
    with c2:
        st.subheader("Most frequent tokens"); tw = csv("top_words.csv").head(20)
        fig = px.bar(tw, x="count", y="word", orientation="h"); fig.update_layout(yaxis=dict(autorange="reversed"), height=420)
        st.plotly_chart(fig, width="stretch")
        st.caption("فى (85,923) is almost 3× as frequent as في (31,591) – spelling variation that motivates normalisation.")
    s = csv("eda_sample.csv")
    st.caption(f"Charts below use the {len(s):,}-row cleaned sample (it is proportional to the full classes).")
    c1, c2 = st.columns(2)
    with c1:
        yr = s.dropna(subset=["Year"]).Year.astype(int).value_counts().sort_index().reset_index()
        yr.columns = ["Year", "share_of_sample"]
        fig = px.bar(yr, x="Year", y="share_of_sample", title="Texts per year (sample)"); fig.update_xaxes(type="category")
        st.plotly_chart(fig, width="stretch")
        st.caption("The corpus is dominated by 2010 news comments (AOC); a model trained on it reflects that period.")
    with c2:
        top = s.Source.value_counts().index[:12]
        fig = px.box(s[s.Source.isin(top) & (s.words < 200)], x="words", y="Source", title="Words per text by source (sample, <200 words)")
        st.plotly_chart(fig, width="stretch")
    td = csv("train_class_distribution.csv")
    fig = px.bar(td, x="count", y="Source", orientation="h", log_x=True, title="Training-set class distribution (log scale)", text="count")
    fig.update_layout(yaxis=dict(autorange="reversed"), height=500); st.plotly_chart(fig, width="stretch")
    st.warning(f"Strong imbalance: the two Youm7 classes hold {td['count'][:2].sum()/td['count'].sum()*100:.1f}% of the training data.")

# ---------------------------------------------------------------- Model results
elif page == "Model results":
    st.header("Model comparison")
    tr = csv("model_results.csv").set_index("model").training_time_seconds
    rows = [("Majority-class baseline", M["lr"]["maj"], None, None, None, 0.0, None),
            ("Logistic Regression", *[M["lr"][k] for k in ["acc", "wp", "wr", "wf1", "macro_f1", "kappa"]], tr["Logistic Regression"]),
            ("Random Forest", *[M["rf"][k] for k in ["acc", "wp", "wr", "wf1", "macro_f1", "kappa"]], tr["Random Forest"])]
    df = pd.DataFrame(rows, columns=["Model", "Accuracy", "W-Precision", "W-Recall", "W-F1", "Macro F1", "Cohen κ", "Train time (s)"])
    st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns[1:7]} | {"Train time (s)": "{:.1f}"}, na_rep="–"),
                 width="stretch", hide_index=True)
    long = df.iloc[1:].melt(id_vars="Model", value_vars=["Accuracy", "W-Precision", "W-Recall", "W-F1", "Macro F1", "Cohen κ"])
    fig = px.bar(long, x="variable", y="value", color="Model", barmode="group", title="Test-set metrics (396,591 records)")
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"""* **Logistic Regression** (full 1,587,597 train records; maxIter=50, regParam=0.01, L2) is clearly stronger:
accuracy {M['lr']['acc']:.2%}, κ {M['lr']['kappa']:.2f}.
* **Random Forest** (30 trees, depth 12, trained on a **158,601-record (~10 %) subset**) is only {(M['rf']['acc']-M['rf']['maj'])*100:.1f} pts above
the majority baseline and predicts just 3 of 16 classes.
* Training times are **not like-for-like** (different training sizes).
* Weighted metrics are dominated by the two big classes – macro F1 ({M['lr']['macro_f1']:.3f} vs {M['rf']['macro_f1']:.3f}) shows how weak both are on small ones.""")
    fi = csv("rf_feature_importance.csv")
    fig = px.bar(fi.head(20), x="importance", y=fi.head(20).hashed_feature_index.astype(str), orientation="h",
                 title="Random Forest – top 20 hashed TF-IDF features"); fig.update_layout(yaxis=dict(autorange="reversed", title="hashed index"), height=520)
    st.plotly_chart(fig, width="stretch"); st.caption("Hashed indices cannot be mapped back to words.")

# ---------------------------------------------------------------- Per-class & CM
elif page == "Per-class & confusion matrix":
    st.header("Per-class results and confusion matrices")
    lr, rf = csv("perclass_lr.csv"), csv("perclass_rf.csv")
    t = lr[["class_id", "source", "support"]].copy()
    for n, d in [("LR", lr), ("RF", rf)]:
        t[f"{n} P"], t[f"{n} R"], t[f"{n} F1"] = d.precision, d.recall, d.f1
    st.dataframe(t.style.format({c: "{:.3f}" for c in t.columns[3:]}),
                 width="stretch", hide_index=True, height=600)
    f = pd.concat([lr.assign(Model="Logistic Regression"), rf.assign(Model="Random Forest")])
    f["cls"] = f.class_id.astype(str) + " " + f.source
    fig = px.bar(f, x="f1", y="cls", color="Model", barmode="group", orientation="h", title="Per-class F1"); fig.update_layout(height=700, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Confusion matrix")
    c1, c2 = st.columns([1, 3])
    mdl = c1.radio("Model", ["Logistic Regression", "Random Forest"]); norm = c1.radio("View", ["Row-normalised (recall)", "Raw counts"])
    cm = np.load(D / ("cm_lr.npy" if mdl.startswith("Log") else "cm_rf.npy"))
    z = cm / cm.sum(1, keepdims=True) if norm.startswith("Row") else cm
    names = [f"{i} {l[:18]}" for i, l in enumerate(labels)]
    fig = go.Figure(go.Heatmap(z=z, x=names, y=names, colorscale="Blues", hovertemplate="actual %{y}<br>predicted %{x}<br>%{z}<extra></extra>"))
    fig.update_layout(height=700, xaxis_title="Predicted", yaxis_title="Actual", yaxis=dict(autorange="reversed"))
    c2.plotly_chart(fig, width="stretch")
    off = [(cm[i, j], labels[i], labels[j]) for i in range(16) for j in range(16) if i != j]
    off.sort(reverse=True); st.markdown("**Largest errors:** " + "; ".join(f"{a} → {b} ({v:,})" for v, a, b in off[:5]))

# ---------------------------------------------------------------- Scalability
elif page == "Scalability":
    st.header("Preprocessing scalability (PySpark, local mode)")
    sc = csv("scalability.csv"); sc["Data_Size"] = sc.Data_Size.str.rstrip("%").astype(int); sc = sc.sort_values("Data_Size")
    long = sc.melt(id_vars="Data_Size", value_vars=["1", "2", "4"], var_name="Workers", value_name="Time (s)")
    fig = px.line(long, x="Data_Size", y="Time (s)", color="Workers", markers=True, title="Execution time vs data size")
    fig.update_xaxes(title="Dataset size (%)", tickvals=[25, 50, 100]); st.plotly_chart(fig, width="stretch")
    st.dataframe(sc.rename(columns={"Data_Size": "Data size (%)", "1": "1 worker (s)", "2": "2 workers (s)", "4": "4 workers (s)"}), hide_index=True, width="stretch")
    st.markdown("Time grows roughly linearly with data size. Adding workers gives almost no speed-up because the Colab runtime has only 2 physical vCPUs.")
    st.warning("These values come from `table_iv_scalability.csv`. The report's Table VI shows slightly different timings "
               "(e.g. 25 %: 57.36 / 51.40 / 52.57 s) – confirm which run is final before submission.")

# ---------------------------------------------------------------- Live demo
else:
    st.header("Live demo – predict the source of a text")
    st.caption("Runs the **real saved** TF-IDF pipeline (stopwords, HashingTF-10,000, IDF) and Logistic Regression coefficients. "
               "Verified to reproduce Spark's features and predictions exactly.")
    P = predictor(); smp = csv("lr_predictions_sample.csv")
    if "txt" not in st.session_state: st.session_state.txt = ""
    c1, c2 = st.columns([3, 1])
       with c2:
        pick = st.selectbox("Example from class", ["Any class"] + labels[:9])
        if st.button("Load random example"):
            pool = smp if pick == "Any class" else smp[smp.Source == pick]
            pool = pool.dropna(subset=["clean_text"])
            if pool.empty:
                st.warning("No saved examples for this class.")
            else:
                st.session_state.txt = pool.sample(1).clean_text.iloc[0]
    txt = c1.text_area("Arabic text", key="txt", height=140, placeholder="اكتب نص بالعربي أو بالمصري هنا…")
    if st.button("Classify", type="primary"):
        r = P.predict(txt)
        if r is None: st.error("Text too short after cleaning (needs at least 2 valid Arabic tokens).")
        else:
            order = np.argsort(-r["probs"]); top = order[0]
            st.success(f"Predicted source: **{r['pred']}** – confidence {r['probs'][top]:.1%}")
            pdf = pd.DataFrame({"source": [r["labels"][i] for i in order[:8]], "probability": r["probs"][order[:8]]})
            fig = px.bar(pdf, x="probability", y="source", orientation="h", title="Top-8 class probabilities"); fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch")
            with st.expander("Preprocessing details"):
                st.write("**Normalised text:**", r["clean"]); st.write("**Tokens after stopword removal:**", r["tokens"])
            st.caption("This predicts which *corpus* the text resembles – not its quality. Most texts lean towards the two dominant Youm7 classes because of class imbalance.")
