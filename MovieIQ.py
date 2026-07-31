"""
MovieIQ — Predictive Analytics on Film Success
Stage 5: Streamlit Dashboard & Deployment

Run locally with:  streamlit run MovieIQ.py
"""

import json

import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from scipy import stats

st.set_page_config(page_title="MovieIQ", page_icon="🎬", layout="wide")

# ---------------------------------------------------------------------------
# Load data & model (cached so the app stays snappy)
# ---------------------------------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("data/movies_clean.csv")
    return df


@st.cache_resource
def load_model():
    model = joblib.load("model/rf_model.joblib")
    feature_columns = joblib.load("model/feature_columns.joblib")
    with open("model/genre_options.json") as f:
        genre_options = json.load(f)
    return model, feature_columns, genre_options


df = load_data()
model, feature_columns, genre_options = load_model()

st.title("🎬 MovieIQ — Predictive Analytics on Film Success")
st.caption(
    "A movie is labeled **successful** when its revenue exceeds its budget "
    "(success = revenue > budget)."
)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------

st.sidebar.header("Filters")
selected_genres = st.sidebar.multiselect(
    "Genre", options=sorted(df["primary_genre"].unique()), default=[]
)
min_vote = st.sidebar.slider(
    "Minimum vote average", float(df["vote_average"].min()), float(df["vote_average"].max()), float(df["vote_average"].min())
)

filtered = df.copy()
if selected_genres:
    filtered = filtered[filtered["primary_genre"].isin(selected_genres)]
filtered = filtered[filtered["vote_average"] >= min_vote]

st.sidebar.markdown(f"**{len(filtered)}** movies match your filters.")

# ---------------------------------------------------------------------------
# Key metrics
# ---------------------------------------------------------------------------

col1, col2, col3 = st.columns(3)
col1.metric("Movies (filtered)", len(filtered))
col2.metric("Success rate", f"{filtered['success'].mean():.1%}" if len(filtered) else "n/a")
col3.metric("Avg. budget", f"${filtered['budget'].mean():,.0f}" if len(filtered) else "n/a")

# ---------------------------------------------------------------------------
# EDA charts (rebuilt live from the filtered data)
# ---------------------------------------------------------------------------

st.header("Exploratory Data Analysis")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Budget vs Revenue", "Genre Trends", "Feature vs Success", "Correlation Heatmap"]
)

with tab1:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=filtered, x="budget", y="revenue", hue="success",
        palette={0: "#d64545", 1: "#3f9142"}, alpha=0.6, ax=ax,
    )
    max_val = max(filtered["budget"].max(), filtered["revenue"].max()) if len(filtered) else 1
    ax.plot([0, max_val], [0, max_val], linestyle="--", color="gray")
    ax.set_title("Budget vs. Revenue")
    st.pyplot(fig)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 5))
        counts = filtered["primary_genre"].value_counts()
        sns.barplot(x=counts.values, y=counts.index, ax=ax, palette="viridis")
        ax.set_title("Movie Count by Genre")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 5))
        rates = filtered.groupby("primary_genre")["success"].mean().sort_values(ascending=False)
        sns.barplot(x=rates.values, y=rates.index, ax=ax, palette="magma")
        ax.set_title("Success Rate by Genre")
        st.pyplot(fig)

with tab3:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["popularity", "runtime", "vote_average"]):
        sns.boxplot(data=filtered, x="success", y=col, hue="success", ax=ax,
                    palette={0: "#d64545", 1: "#3f9142"}, legend=False)
        ax.set_title(col)
        ax.set_xticklabels(["Failure", "Success"])
    st.pyplot(fig)

with tab4:
    fig, ax = plt.subplots(figsize=(6, 5))
    numeric_cols = ["budget", "revenue", "popularity", "runtime", "vote_average", "success"]
    corr = filtered[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)

# ---------------------------------------------------------------------------
# Statistical tests (recomputed on the filtered slice)
# ---------------------------------------------------------------------------

st.header("Statistical Tests")

c1, c2 = st.columns(2)

with c1:
    st.subheader("T-Test — vote_average vs success")
    succ = filtered.loc[filtered["success"] == 1, "vote_average"]
    fail = filtered.loc[filtered["success"] == 0, "vote_average"]
    if len(succ) > 1 and len(fail) > 1:
        t_stat, p_val = stats.ttest_ind(succ, fail, equal_var=False)
        st.write(f"t = {t_stat:.3f}, p-value = {p_val:.4f}")
        st.write("Significant difference" if p_val < 0.05 else "No significant difference")
    else:
        st.write("Not enough data in both groups for this filter selection.")

with c2:
    st.subheader("Chi-Square — genre vs success")
    if filtered["primary_genre"].nunique() > 1:
        contingency = pd.crosstab(filtered["primary_genre"], filtered["success"])
        chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
        st.write(f"chi2 = {chi2:.3f}, dof = {dof}, p-value = {p_val:.4f}")
        st.write("Significant association" if p_val < 0.05 else "No significant association")
    else:
        st.write("Select more than one genre to run this test.")

# ---------------------------------------------------------------------------
# Prediction form
# ---------------------------------------------------------------------------

st.header("Predict a New Movie's Success")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    budget = c1.number_input("Budget ($)", min_value=1000, value=50_000_000, step=1_000_000)
    popularity = c2.number_input("Popularity", min_value=0.0, value=50.0, step=1.0)
    runtime = c3.number_input("Runtime (minutes)", min_value=1, value=110, step=1)
    c4, c5 = st.columns(2)
    vote_average = c4.slider("Vote average", 0.0, 10.0, 6.5)
    genre = c5.selectbox("Primary genre", options=genre_options)

    submitted = st.form_submit_button("Predict")

if submitted:
    row = {col: 0 for col in feature_columns}
    row["budget"] = budget
    row["popularity"] = popularity
    row["runtime"] = runtime
    row["vote_average"] = vote_average
    genre_col = f"genre_{genre}"
    if genre_col in row:
        row[genre_col] = 1

    input_df = pd.DataFrame([row])[feature_columns]
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.success(f"Predicted: SUCCESS ✅  (model confidence: {proba:.1%})")
    else:
        st.error(f"Predicted: NOT SUCCESSFUL ❌  (model confidence of success: {proba:.1%})")

st.divider()
st.caption(
    "Model: Random Forest Classifier trained on budget, popularity, runtime, "
    "vote_average, and primary genre. See ANSWERS.md for full methodology, "
    "test results, and limitations."
)
