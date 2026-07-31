# MovieIQ — Written Answers

All numbers below come straight from running `analysis.py` against `data/movies.csv`
(2,000 movies). Re-run the script yourself to reproduce every figure.

## Stage 0 — Problem Statement

**1. Definition of "success".**
A movie is labeled **successful (`success = 1`)** when `revenue > budget`,
and **unsuccessful (`success = 0`)** otherwise. This is a simplification —
real profitability also depends on marketing spend and distributor cuts —
but it's a clean, reproducible rule from the two columns we have.

**2. Why this matters, and to whom.**
- **Studios / production companies** — before greenlighting a film, they can
  gauge whether a proposed budget, genre, and runtime combination looks like
  past successes, informing the green-light decision.
- **Investors / financiers** — predicted success probability is a rough
  risk signal when deciding whether to back a project, similar to how a
  credit score informs a loan decision.

**3. Objective and steps.**
Objective: build a model that predicts whether a movie will be profitable
from its pre-release / early metrics, and ship it as an interactive tool.
Steps: (1) clean and label the data, (2) explore relationships between
features and success, (3) statistically test which features matter,
(4) train and evaluate a Random Forest classifier, (5) wrap it in a
Streamlit dashboard.

**4. Classification problem.**
This is **binary classification**: the target variable is `success`
(0 or 1), and the model outputs a class label (plus a probability) rather
than a continuous number like predicted revenue.

## Stage 1 — Data Preparation

**1. Shape & summary stats.**
The dataset has **2,000 rows and 7 columns** (`budget, revenue, popularity,
runtime, vote_average, title, genres`). Summary statistics for the numeric
columns are printed by `analysis.py` (e.g. mean budget ≈ $102M, mean revenue
≈ $178M, mean runtime ≈ 130 min, mean vote_average ≈ 6.0).

**2. Missing values and zeros.**
No missing values were found. No rows had `budget == 0` or `revenue == 0`
in this particular dataset — but the code still explicitly filters them out
(`df[(df.budget > 0) & (df.revenue > 0)]`) because a zero in either column
in real-world data almost always means "unknown/not reported," not "the
movie made literally $0." Leaving such rows in would (a) automatically mark
every zero-budget movie as "successful" by our rule and (b) distort every
statistic derived from budget or revenue.

**3. Target column and balance.**
`success = 1` for **80.7%** of movies in this dataset. That is **imbalanced**
— skewed heavily toward "success" — which matters for modeling: a model
that always predicts "success" would already be ~81% accurate without
learning anything. This is why `class_weight="balanced"` is used in the
Random Forest, and why accuracy alone is evaluated alongside precision and
recall.

**4. Processing genres.**
The `genres` column stores a stringified list of dictionaries, e.g.
`"[{'id': 18, 'name': 'Drama'}]"`. It's parsed with `ast.literal_eval` into
a Python list of genre names (`genre_list`), and a `primary_genre` column
(the first listed genre) is derived for filtering, grouping, and one-hot
encoding in the model.

## Stage 2 — Exploratory Data Analysis

**1. Budget vs. Revenue** (`assets/budget_vs_revenue.png`).
There's a **positive relationship** — correlation of **0.76** — bigger
budgets do tend to come with bigger revenues. But the scatter also shows
plenty of high-budget movies that fall below the "revenue = budget" line,
so a large budget is far from a guarantee of profitability.

**2. Genre trends** (`assets/genre_counts.png`, `assets/genre_success_rate.png`).
The most common genres are Romance, Adventure, Science Fiction, Animation,
and Comedy (each with 200+ movies). By success rate, Drama, Horror, and
Animation edge out slightly (~81-82%), but the spread across genres is
narrow — genre alone doesn't separate winners from losers much in this data
(confirmed statistically in Stage 3).

**3. Popularity, runtime, vote_average vs. success** (`assets/features_vs_success.png`).
Mean values by outcome:
- popularity: failure = 47.40, success = 50.73
- runtime: failure = 131.6, success = 129.1
- vote_average: failure = 6.12, success = 6.02

**Popularity** shows the largest (though still modest) gap between
successful and unsuccessful movies; runtime and vote_average barely differ.

**4. Correlation heatmap** (`assets/correlation_heatmap.png`).
The one strong pairwise correlation is **budget–revenue (0.76)**, which
is expected since bigger productions tend to be bigger earners. All other
pairs (popularity, runtime, vote_average vs. everything else) are close to
zero. The budget-revenue correlation is worth flagging for modeling: since
`success` is derived directly from revenue, and revenue is excluded from
the model, this isn't leakage — but it does mean budget alone carries some
of revenue's signal.

## Stage 3 — Statistical Testing

**1. T-Test — vote_average by success.**
- H0: mean `vote_average` is equal for successful and unsuccessful movies.
- Result: t = -1.05, **p = 0.294**.
- Conclusion: **fail to reject H0** — in this dataset, vote average does
  not differ significantly between successful and unsuccessful movies.

**2. Chi-Square — genre vs. success.**
- H0: genre and success are independent (no association).
- Result: chi² = 1.77, dof = 9, **p = 0.995**.
- Conclusion: **fail to reject H0** — genre shows no significant
  association with success here.

**3. What a p-value means.**
A p-value is the probability of observing a difference at least as extreme
as the one measured, *if the null hypothesis were actually true* (i.e., if
there were really no effect). A small p-value means the observed pattern
would be unlikely to arise by chance alone, so we treat it as evidence
against H0. We used the standard **α = 0.05** threshold: p < 0.05 counts as
statistically significant. Neither test here crossed that line, suggesting
this particular dataset's success outcomes are not strongly driven by
rating or genre — budget and popularity carry more signal (see Stage 4).

## Stage 4 — Predictive Modeling (Random Forest)

**1. Features and target.**
Features used: `budget, popularity, runtime, vote_average`, plus
one-hot-encoded `primary_genre`. Target: `success`.
- `title` was excluded — it's a unique identifier with no predictive
  signal (and would just let the model "memorize" the training set).
- `revenue` was excluded — it's literally what defines `success`
  (`success = revenue > budget`), so including it would leak the answer
  and produce a trivially perfect but meaningless model.

**2. Train/test split.**
An **80/20 split**, stratified on `success` to preserve the class
imbalance in both sets. A held-out test set is essential because
evaluating on the same data the model trained on would overstate
performance — the model could simply be memorizing training examples
rather than generalizing.

**3. How a Random Forest predicts.**
A Random Forest trains many individual decision trees, each on a random
bootstrap sample of the data and a random subset of features at each
split. Each tree "votes" success or failure for a new movie, and the
forest's final prediction is the majority vote (or averaged probability)
across all trees. Averaging many imperfect, decorrelated trees reduces
overfitting compared to any single tree.

**4. Evaluation.**
- Accuracy: **0.743**
- Precision: **0.806**
- Recall: **0.898**
- Confusion matrix: `[[TN=7, FP=70], [FN=33, TP=290]]`

The model catches most actual successes (high recall) but leans toward
over-predicting success — it misclassifies the majority of true failures
as successes (70 of 77 actual failures, FP=70 vs TN=7). That's a direct
consequence of the 81/19 class imbalance: even with class weighting, the
model has few failure examples to learn from.

**5. Feature importance** (`assets/feature_importance.png`).
Ranked: **popularity (0.24) > budget (0.23) > vote_average (0.22) >
runtime (0.20)**, with every individual genre dummy contributing only
~1% each. This broadly agrees with the EDA and stats: popularity showed
the clearest (if modest) separation between classes, genre showed
essentially none (confirmed non-significant by chi-square), and the model
ends up spreading importance fairly evenly across the four numeric
features rather than leaning on any single "silver bullet" predictor.

## Stage 5 — Streamlit Dashboard

`MovieIQ.py` implements:
- Sidebar filters for genre (multi-select) and minimum vote average,
  which live-update all charts, metrics, and re-run both statistical tests
  on the filtered subset.
- The four Stage 2 EDA charts, reproduced live in tabs.
- Both Stage 3 statistical tests, recomputed on the current filter
  selection.
- A prediction form (budget, popularity, runtime, vote average, genre)
  that returns a success / not-success call plus the model's confidence.

Run locally:
```bash
pip install -r requirements.txt
streamlit run MovieIQ.py
```
Confirmed to launch cleanly (tested with `streamlit run` in a headless
session, returned HTTP 200).

**Bonus — deployment.** To deploy on Streamlit Community Cloud: push this
folder to a public GitHub repo, then point Streamlit Cloud at
`MovieIQ.py` with `requirements.txt` in the repo root. The main things
that typically need adjusting for a cloud deploy: (a) make sure
`data/movies_clean.csv` and `model/*.joblib` are committed to the repo
(or regenerated by running `analysis.py` as a build step) since the cloud
filesystem starts empty each deploy, and (b) pin library versions in
`requirements.txt` if the cloud's default versions of scikit-learn/pandas
ever diverge from what the model was trained with, since a pickled/joblib
model can be sensitive to version mismatches.

## Reflection

If a studio asked "Will our next film succeed?", I'd trust MovieIQ as a
**rough directional signal, not a verdict** — its recall is decent (it
rarely misses a true success) but its precision on the *failure* side is
weak, so a "success" prediction should be read with real skepticism. One
clear **limitation**: the dataset's numeric features barely correlate with
success (only budget-revenue is strong, and revenue is excluded), so the
model has limited real signal to work with — no marketing spend, release
date/season, cast/director, or franchise/sequel status, all of which
matter a lot in reality. With more time, I'd **add those external
features** (marketing budget, release window, star power, franchise
flag) and try gathering a larger, less class-imbalanced sample, since
right now the model is starved for negative (failure) examples.
