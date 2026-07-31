"""
MovieIQ — Predictive Analytics on Film Success
Stages 1-4: Data Preparation, EDA, Statistical Testing, Predictive Modeling

Run this once to reproduce every chart (saved to assets/) and every printed
statistic referenced in ANSWERS.md. It also trains and saves the Random
Forest model used by the Streamlit app (MovieIQ.py).
"""

import ast
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

ASSETS = "assets"
DATA_PATH = "data/movies.csv"

# ---------------------------------------------------------------------------
# STAGE 1 — DATA PREPARATION
# ---------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("STAGE 1 — DATA PREPARATION")
print("=" * 70)

print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nSummary statistics (numeric columns):")
print(df[["budget", "revenue", "popularity", "runtime", "vote_average"]].describe())

# Missing values
print("\nMissing values per column:")
print(df.isna().sum())

# Zero budgets/revenues are a real-world data problem: a $0 budget or
# revenue almost always means "unknown", not "actually zero" — leaving
# them in would corrupt the success ratio and mislead the model.
zero_budget = (df["budget"] == 0).sum()
zero_revenue = (df["revenue"] == 0).sum()
print(f"\nRows with budget == 0: {zero_budget}")
print(f"Rows with revenue == 0: {zero_revenue}")

before = len(df)
df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()
after = len(df)
print(f"Dropped {before - after} rows with zero budget/revenue. Remaining: {after}")

# Target variable: success = 1 if revenue > budget else 0
df["success"] = (df["revenue"] > df["budget"]).astype(int)
success_rate = df["success"].mean()
print(f"\nProportion of successful movies: {success_rate:.2%}")
print(
    "Balanced?" ,
    "Roughly balanced" if 0.4 <= success_rate <= 0.6 else "Imbalanced — skews toward one class",
)

# Parse genres: stored as a stringified list of dicts, e.g. "[{'id': 18, 'name': 'Drama'}]"
def parse_genres(cell):
    try:
        items = ast.literal_eval(cell)
        return [d["name"] for d in items]
    except (ValueError, SyntaxError, TypeError):
        return []


df["genre_list"] = df["genres"].apply(parse_genres)
df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")

print("\nSample of parsed genres:")
print(df[["title", "genres", "genre_list", "primary_genre"]].head(3))

# ---------------------------------------------------------------------------
# STAGE 2 — EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 2 — EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# 1. Budget vs Revenue scatter
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="budget", y="revenue", hue="success", alpha=0.6, palette={0: "#d64545", 1: "#3f9142"})
max_val = max(df["budget"].max(), df["revenue"].max())
plt.plot([0, max_val], [0, max_val], linestyle="--", color="gray", label="revenue = budget")
plt.title("Budget vs. Revenue")
plt.xlabel("Budget ($)")
plt.ylabel("Revenue ($)")
plt.legend(title="Success")
plt.tight_layout()
plt.savefig(f"{ASSETS}/budget_vs_revenue.png", dpi=150)
plt.close()

budget_revenue_corr = df["budget"].corr(df["revenue"])
print(f"\nCorrelation between budget and revenue: {budget_revenue_corr:.3f}")

# 2. Genre trends
plt.figure(figsize=(10, 6))
genre_counts = df["primary_genre"].value_counts()
sns.barplot(x=genre_counts.values, y=genre_counts.index, palette="viridis")
plt.title("Most Common Genres")
plt.xlabel("Number of Movies")
plt.tight_layout()
plt.savefig(f"{ASSETS}/genre_counts.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 6))
genre_success = df.groupby("primary_genre")["success"].mean().sort_values(ascending=False)
sns.barplot(x=genre_success.values, y=genre_success.index, palette="magma")
plt.title("Success Rate by Genre")
plt.xlabel("Proportion Successful")
plt.tight_layout()
plt.savefig(f"{ASSETS}/genre_success_rate.png", dpi=150)
plt.close()

print("\nTop genres by count:")
print(genre_counts.head())
print("\nTop genres by success rate:")
print(genre_success.head())

# 3. Popularity / runtime / vote_average vs success
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col in zip(axes, ["popularity", "runtime", "vote_average"]):
    sns.boxplot(data=df, x="success", y=col, hue="success", ax=ax, palette={0: "#d64545", 1: "#3f9142"}, legend=False)
    ax.set_title(f"{col} by success")
    ax.set_xticklabels(["Failure", "Success"])
plt.tight_layout()
plt.savefig(f"{ASSETS}/features_vs_success.png", dpi=150)
plt.close()

for col in ["popularity", "runtime", "vote_average"]:
    means = df.groupby("success")[col].mean()
    print(f"\nMean {col}: failure={means[0]:.2f}, success={means[1]:.2f}")

# 4. Correlation heatmap
plt.figure(figsize=(8, 6))
numeric_cols = ["budget", "revenue", "popularity", "runtime", "vote_average", "success"]
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{ASSETS}/correlation_heatmap.png", dpi=150)
plt.close()

print("\nCorrelation matrix:")
print(corr.round(2))

# ---------------------------------------------------------------------------
# STAGE 3 — STATISTICAL TESTING
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 3 — STATISTICAL TESTING")
print("=" * 70)

# 1. T-test: does vote_average differ between successful and unsuccessful movies?
success_votes = df.loc[df["success"] == 1, "vote_average"]
fail_votes = df.loc[df["success"] == 0, "vote_average"]
t_stat, t_pvalue = stats.ttest_ind(success_votes, fail_votes, equal_var=False)

print("\nT-Test: vote_average, successful vs. unsuccessful movies")
print("H0: mean vote_average is the same for successful and unsuccessful movies")
print(f"t-statistic = {t_stat:.4f}, p-value = {t_pvalue:.4f}")
print(
    "Conclusion:",
    "Reject H0 — vote_average differs significantly by success"
    if t_pvalue < 0.05
    else "Fail to reject H0 — no significant difference detected",
)

# 2. Chi-square: genre vs success
contingency = pd.crosstab(df["primary_genre"], df["success"])
chi2, chi_pvalue, dof, expected = stats.chi2_contingency(contingency)

print("\nChi-Square Test: genre vs. success")
print("H0: genre and success are independent (no association)")
print(f"chi2 = {chi2:.4f}, dof = {dof}, p-value = {chi_pvalue:.4f}")
print(
    "Conclusion:",
    "Reject H0 — genre is associated with success"
    if chi_pvalue < 0.05
    else "Fail to reject H0 — no significant association detected",
)

print(
    "\nA p-value is the probability of seeing a difference this large (or larger) "
    "purely by chance if H0 were actually true. We use the conventional "
    "threshold alpha = 0.05: below that, the result is unlikely to be chance "
    "and we call it statistically significant."
)

# ---------------------------------------------------------------------------
# STAGE 4 — PREDICTIVE MODELING (RANDOM FOREST)
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 4 — PREDICTIVE MODELING (RANDOM FOREST)")
print("=" * 70)

# Features: budget, popularity, runtime, vote_average, primary_genre (one-hot)
# Excluded: title (identifier, no predictive value), revenue (this is what
# defines the target — using it would leak the answer directly), genres/
# genre_list (raw, redundant with primary_genre / one-hot columns)
feature_df = df[["budget", "popularity", "runtime", "vote_average", "primary_genre"]].copy()
feature_df = pd.get_dummies(feature_df, columns=["primary_genre"], prefix="genre")

X = feature_df
y = df["success"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)} (80/20 split, stratified on success)")

model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\nAccuracy:  {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall:    {rec:.3f}")
print("\nConfusion matrix ([[TN, FP], [FN, TP]]):")
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Failure", "Success"], yticklabels=["Failure", "Success"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{ASSETS}/confusion_matrix.png", dpi=150)
plt.close()

# Feature importance
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 feature importances:")
print(importances.head(10))

plt.figure(figsize=(9, 6))
sns.barplot(x=importances.head(10).values, y=importances.head(10).index, palette="crest")
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{ASSETS}/feature_importance.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Save model + supporting artifacts for the Streamlit app
# ---------------------------------------------------------------------------

joblib.dump(model, "model/rf_model.joblib")
joblib.dump(list(X.columns), "model/feature_columns.joblib")

genre_options = sorted(df["primary_genre"].unique().tolist())
with open("model/genre_options.json", "w") as f:
    json.dump(genre_options, f)

# Save the cleaned dataframe (with success + primary_genre) for the app to reuse
df.to_csv("data/movies_clean.csv", index=False)

print("\nSaved model artifacts to model/ and cleaned dataset to data/movies_clean.csv")
print("\nAll charts written to assets/. Analysis complete.")
