# AI Engineering Journey

A structured 6-month self-study program to become an AI engineer: from Python, math and classic machine learning to deep learning, LLMs, agents and MLOps. Started September 2026.

## Featured project

### [Predicting student failure at the start of the school year →](projects/student-performance/)

End-to-end classic ML on 649 students: SQL exploration, regression and classification with scikit-learn, and a recommendation a school principal can act on.

- Caught and removed **data leakage** that inflated R² from 0.16 to 0.85.
- Logistic regression with **ROC-AUC 0.78**. A tuned decision threshold catches **7 in 10** failing students, vs. fewer than 3 in 10 at the default threshold.
- Chose the threshold as a **business trade-off**, then re-checked it with out-of-fold predictions on the full dataset.

`Python` `pandas` `scikit-learn` `SQLite` `matplotlib`

## Roadmap

| Month | Topic | Status |
|---|---|---|
| 1 | Foundations: Python, NumPy/pandas, linear algebra, statistics, classic ML | In progress |
| 2 | Deep learning basics | — |
| 3 | NLP, Transformers, intro to LLMs | — |
| 4 | LLM engineering: fine-tuning, RAG | — |
| 5 | AI agents | — |
| 6 | MLOps / LLMOps + capstone project | — |

## Month 1 highlights

- **Python & data:** NumPy vectorization vs. Python loops (~75× faster), pandas fundamentals.
- **Linear algebra & statistics:** PCA from scratch with NumPy (first 2 components explain 58.7 % of variance).
- **First models (Titanic):** decision tree and logistic regression, 81 % test accuracy vs. a 61.5 % baseline.
- **Model evaluation:** cross-validation, confusion matrix, precision / recall / F1, ROC-AUC, threshold tuning, regression metrics (MAE, RMSE, R²) on California Housing.
- **SQL:** SELECT, GROUP BY, HAVING, JOIN / LEFT JOIN on Titanic and Chinook; SQL-based feature engineering lifted tree accuracy from 81.0 % to 84.9 %.

## Repository structure

```
projects/   portfolio projects (English)
kod/        weekly exercise notebooks and SQL practice
notlar/     study notes (Turkish)
```
