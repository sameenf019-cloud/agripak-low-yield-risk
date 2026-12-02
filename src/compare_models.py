"""
compare_models.py  (Week 2)

Compares five scikit-learn models fairly:
  1. Stratified 5-fold cross-validation on the TRAINING set only
     (mean and std of accuracy, precision, recall, F1).
  2. Each model is then refit on the full training set and scored once on
     the held-out test set (same split as Week 1).

Every model sits in the same Pipeline (scaling + one-hot encoding fitted
inside each fold), so no statistics leak from validation/test data.
The test set is NOT used to pick the model; it is only reported.

Outputs:
  data/model_comparison.csv   full table (CV mean/std + test scores)
  data/model_comparison.md    same table in Markdown for the README
"""

import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from load_and_clean import NUMERIC_COLS, BINARY_COLS, CATEGORICAL_COLS, TARGET_COL

TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
CSV_OUT = "data/model_comparison.csv"
MD_OUT = "data/model_comparison.md"

RANDOM_SEED = 42
SCORING = ["accuracy", "precision", "recall", "f1"]


def make_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS + BINARY_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_SEED),
        "SVM (RBF)": SVC(kernel="rbf", random_state=RANDOM_SEED),
    }


if __name__ == "__main__":
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    feature_cols = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    rows = []
    for name, model in get_models().items():
        start = time.time()
        pipe = make_pipeline(model)

        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        row = {"model": name}
        for m in SCORING:
            scores = cv_res[f"test_{m}"]
            row[f"cv_{m}_mean"] = scores.mean()
            row[f"cv_{m}_std"] = scores.std()
        row["test_accuracy"] = accuracy_score(y_test, y_pred)
        row["test_precision"] = precision_score(y_test, y_pred)
        row["test_recall"] = recall_score(y_test, y_pred)
        row["test_f1"] = f1_score(y_test, y_pred)
        row["cv_vs_test_f1_gap"] = row["test_f1"] - row["cv_f1_mean"]
        rows.append(row)
        print(f"{name:20s} CV F1 {row['cv_f1_mean']:.4f} +/- {row['cv_f1_std']:.4f} | "
              f"Test F1 {row['test_f1']:.4f}  ({time.time() - start:.0f}s)")

    results = pd.DataFrame(rows)
    results.round(4).to_csv(CSV_OUT, index=False)

    # Markdown table for the README
    md = ["| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | Test Acc | Test Prec | Test Recall | Test F1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(
            f"| {r['model']} "
            f"| {r['cv_accuracy_mean']:.4f} ± {r['cv_accuracy_std']:.4f} "
            f"| {r['cv_precision_mean']:.4f} ± {r['cv_precision_std']:.4f} "
            f"| {r['cv_recall_mean']:.4f} ± {r['cv_recall_std']:.4f} "
            f"| {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f} "
            f"| {r['test_accuracy']:.4f} | {r['test_precision']:.4f} "
            f"| {r['test_recall']:.4f} | {r['test_f1']:.4f} |"
        )
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"\nSaved {CSV_OUT} and {MD_OUT}")
