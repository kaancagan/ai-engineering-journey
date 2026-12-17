# Predicting Student Failure at the Start of the School Year

An end-to-end classic machine-learning project: SQL + pandas exploration → regression → classification → an honest evaluation and a recommendation a non-technical decision-maker can act on.

**Stack:** Python · pandas · scikit-learn · SQLite · matplotlib

## The problem

A high-school principal wants to offer early tutoring to students who are likely to **fail Portuguese**, and to do it **in September**, using only what is on the enrollment form: school, family background, past failures, study habits, plans for university. No grades are available yet.

Two questions:
1. **Regression:** what final grade (0–20) will each student get?
2. **Classification:** who will fail (final grade below 10)?

**Data:** [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance), 649 students at two Portuguese schools, 33 columns, no missing values. 15.4 % of students fail.

## Results at a glance

| Task | Model | Result (5-fold cross-validation) | Baseline |
|---|---|---|---|
| Who will fail? | Logistic regression | **ROC-AUC 0.78**; finds **7 in 10** failing students | Finds 0 (predicts "everyone passes") |
| Final grade | Linear regression | **MAE 1.8 points** (R² 0.28) | MAE 2.2 points |

**Recommendation:** flag every student whose predicted risk is at least 0.15. That invites about 30 % of students to tutoring and catches 70 of the 100 who would fail. About 1 in 3 invited students is genuinely at risk.

![Threshold trade-off](figures/threshold_tradeoff.png)

## What I found

**1. The most obvious features would have been cheating.** The 1st- and 2nd-term grades (`G1`, `G2`) predict the final grade almost perfectly, but they don't exist in September. With them, R² jumps from 0.16 to 0.85, and a model using **only** the 2nd-term grade does just as well. That is data leakage: a great score in the notebook that would collapse in real use. I removed both, and also `absences`, which builds up during the year and added almost nothing (+0.015 R²).

![Leakage](figures/leakage.png)

**2. Accuracy is the wrong metric here.** A model that says "everyone passes" is 85 % accurate and finds none of the failing students. I judged models on **recall** (how many failing students we catch) and **ROC-AUC** (how well the model ranks students by risk).

**3. A good model can look useless at the default threshold.** Logistic regression ranked students well (AUC 0.78) but at the default 0.5 threshold it caught only 2 of the 20 failing students in the test set (27 % across all students). With only 15 % failing, almost no risk score reaches 0.5. Moving the threshold, not changing the model, fixed it. I chose the threshold as a **business decision**: below 0.15, each extra student caught costs 8 unnecessary invitations instead of 3.

**4. A small test set can mislead in either direction.** On the 130-student test set (20 failing), the 0.15 threshold seemed to catch 55 %. Re-checked with out-of-fold predictions on all 649 students, it catches **70 %**. With 20 positives, a single student moves recall by 5 points.

**5. Simple beat complex.** Linear and logistic regression matched or beat decision trees at every depth. With 649 rows the effects simply add up (more past failures → lower grade), and deeper trees memorised individual students: an unrestricted tree scored R² 1.0 on training data and −0.38 on test data.

**6. "Zero" didn't mean zero.** 15 students have a final grade of 0, but scored 4–11 in the first term and show 0 absences. They most likely dropped out. I removed them for grade prediction (there is no real grade to predict) and **kept** them for failure prediction, where they are the highest-risk students.

## What drives the risk score

![Risk drivers](figures/risk_drivers.png)

Attending school **MS** and **past failures** raise the predicted risk most. **Wanting to go to university** is the only strong protective factor. These are signals, not causes: students taking **paid extra classes** look riskier because struggling students are the ones who take them, not because the classes hurt.

## Limitations

- Small data: 649 students, 2 schools, 1 country.
- Enrollment data explains only part of a student's grade (R² 0.28). Motivation, teaching quality and exam-day factors aren't on the form.
- The threshold was chosen and evaluated on the same data (out-of-fold). A real deployment should be validated on the next school year.
- The model uses sex, address and family background. Before any real use, error rates should be compared across these groups.

## Notebooks

| # | Notebook | What it covers |
|---|---|---|
| 1 | [Problem & EDA](notebooks/01_eda.ipynb) | SQLite queries, group comparisons, the `G3 = 0` anomaly, spotting leakage |
| 2 | [Regression](notebooks/02_regression.ipynb) | One-hot encoding, cost of leakage, linear vs. tree, cross-validation, data decisions |
| 3 | [Classification](notebooks/03_classification.ipynb) | Class imbalance, recall, ROC-AUC, threshold selection |
| 4 | [Threshold check & insights](notebooks/04_threshold_and_insights.ipynb) | Out-of-fold threshold evaluation, risk drivers, message to the principal |

## Run it

```bash
pip install pandas scikit-learn matplotlib jupyter
cd notebooks
jupyter notebook
```

Run the notebooks in order. Notebook 1 builds the SQLite database (`data/students.db`) from the CSV.
