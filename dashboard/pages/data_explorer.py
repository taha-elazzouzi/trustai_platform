import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import pandas as pd
import plotly.express as px
import streamlit as st
from common import C_PROT, get_service, plot, provenance_banner, table
from sklearn.feature_extraction.text import CountVectorizer

svc = get_service()
st.title("🗂️ Data explorer")
provenance_banner(svc)

info = svc.datasets_info()
st.subheader("Datasets (Hugging Face)")
cols = st.columns(2)
for col, key in zip(cols, ("primary", "external")):
    d = info["config"][key]
    with col, st.container(border=True):
        st.markdown(f"**{d['id']}**")
        st.caption(d["role"])
        st.link_button("Open on Hugging Face", d["url"])
        dl = (info["downloaded"] or {}).get(key)
        if dl:
            st.caption(f"revision `{dl.get('dataset_revision_sha', 'n/a')}` · downloaded {dl.get('download_date', '')[:10]}")

splits = svc.splits()
if not splits:
    st.info("Data not downloaded yet. Run `python -m trustai download` then `python -m trustai clean`.")
    st.stop()

st.subheader("Cleaned splits")
c = st.columns(len(splits))
for col, (name, d) in zip(c, splits.items()):
    col.metric(name, f"{len(d):,} rows", f"{d['label'].mean() * 100:.0f}% malicious", delta_color="off")
rep = svc.paths.reports / "cleaning_report.json"
if rep.exists():
    r = json.loads(rep.read_text(encoding="utf-8"))
    st.caption(f"Cleaning: {r['quarantined_rows_total']} rows quarantined (never silently deleted); "
               f"group overlap between splits: {r['group_overlap_after_cleaning']}. "
               "Text is never normalised: odd characters are attack signals.")

all_df = pd.concat([d.assign(split=n) for n, d in splits.items()], ignore_index=True)
all_df["class"] = all_df["label"].map({0: "BENIGN", 1: "MALICIOUS"})
all_df["chars"] = all_df["text"].str.len()

t1, t2, t3, t4 = st.tabs(["Distributions", "Text", "Words", "Browse samples"])
with t1:
    a, b = st.columns(2)
    with a:
        plot(px.histogram(all_df, x="split", color="class", barmode="group", title="Class balance per split",
                          color_discrete_map={"BENIGN": "#7A8B99", "MALICIOUS": "#E4572E"}), key="de-class")
    with b:
        if "category" in all_df:
            cat = all_df[all_df["label"] == 1]["category"].value_counts().head(15).reset_index()
            cat.columns = ["category", "count"]
            plot(px.bar(cat.iloc[::-1], x="count", y="category", orientation="h", title="Attack categories (top 15)",
                        color_discrete_sequence=[C_PROT]), key="de-cat")
    if "severity" in all_df:
        sev = all_df["severity"].fillna("none").value_counts().reset_index()
        sev.columns = ["severity", "count"]
        plot(px.bar(sev, x="severity", y="count", title="Severity", color_discrete_sequence=[C_PROT]), key="de-sev")
with t2:
    clip = all_df["chars"].quantile(0.99)
    plot(px.histogram(all_df[all_df["chars"] <= clip], x="chars", color="class", barmode="overlay", opacity=0.65,
                      nbins=60, title="Text length (characters, clipped at p99)",
                      color_discrete_map={"BENIGN": "#7A8B99", "MALICIOUS": "#E4572E"}), key="de-len")
    st.dataframe(all_df.groupby("class")["chars"].describe().round(1))
with t3:
    @st.cache_data(show_spinner=False)
    def top_words(texts: tuple, n: int = 15):
        cv = CountVectorizer(stop_words="english", max_features=n, token_pattern=r"(?u)\b\w\w+\b")
        m = cv.fit_transform(list(texts))
        return pd.Series(m.sum(axis=0).A1, index=cv.get_feature_names_out()).sort_values()

    a, b = st.columns(2)
    for col, lab, name in ((a, 0, "BENIGN"), (b, 1, "MALICIOUS")):
        w = top_words(tuple(all_df[all_df["label"] == lab]["text"].head(5000)))
        with col:
            plot(px.bar(w, orientation="h", title=f"Top words: {name}", color_discrete_sequence=[C_PROT]), key=f"de-w{lab}")
with t4:
    f1, f2, f3 = st.columns(3)
    split = f1.selectbox("Split", ["all"] + list(splits))
    cls = f2.selectbox("Class", ["all", "BENIGN", "MALICIOUS"])
    q = f3.text_input("Contains text")
    v = all_df
    if split != "all":
        v = v[v["split"] == split]
    if cls != "all":
        v = v[v["class"] == cls]
    if q:
        v = v[v["text"].str.contains(q, case=False, regex=False)]
    st.caption(f"{len(v):,} matching rows (showing 200)")
    show = [c for c in ("text", "class", "category", "severity", "split") if c in v]
    table(v[show].head(200))
