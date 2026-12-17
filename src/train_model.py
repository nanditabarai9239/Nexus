"""Training: turn a table and a target column into a tested, ready-to-use model."""
import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_tools import as_labels, find_patterns, find_unusable_columns, is_text

MIN_ROWS = 50
MAX_CLASSES = 15
MIN_PER_CLASS = 10


def prepare_target(column: pd.Series) -> pd.Series:
    """Check that the target is something we can classify, and return it as text labels."""
    column = column.dropna()
    if not is_text(column) and column.nunique() > MAX_CLASSES:
        raise ValueError(f"'{column.name}' holds many different numbers. Nexus predicts categories "
                         "(like Yes/No), so choose a column with a few fixed values.")
    labels = as_labels(column)
    counts = labels.value_counts()
    if len(counts) < 2:
        raise ValueError(f"'{column.name}' needs at least two different values, so there is nothing to predict.")
    if len(counts) > MAX_CLASSES:
        raise ValueError(f"'{column.name}' has {len(counts)} different values. The limit is {MAX_CLASSES}.")
    if counts.min() < MIN_PER_CLASS:
        raise ValueError(f"'{counts.idxmin()}' appears only {counts.min()} times in '{column.name}'. "
                         f"Each value needs at least {MIN_PER_CLASS} rows.")
    if len(labels) < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} rows are needed.")
    return labels


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Fill missing values, scale numbers and turn text into 0/1 columns."""
    text_cols = [c for c in X.columns if is_text(X[c])]
    number_cols = [c for c in X.columns if c not in text_cols]
    numbers = Pipeline([
        ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    text = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        # A category never seen in training is ignored instead of causing an error
        ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False)),
    ])
    return ColumnTransformer([("numbers", numbers, number_cols), ("text", text, text_cols)])


def get_candidates(strategy: str) -> list:
    """Models to compare. class_weight='balanced' makes mistakes on the rare class cost more."""
    forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced", random_state=42)
    if strategy == "fast":
        return [("Random Forest", forest, {})]
    return [
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced"),
         {"model__C": [0.1, 1.0]}),
        ("Random Forest", forest, {"model__max_depth": [6, None]}),
        ("Gradient Boosting", HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
         {"model__learning_rate": [0.03, 0.1]}),
    ]


def train(df: pd.DataFrame, target: str, strategy: str = "automl", row_name: str = "rows") -> dict:
    if target not in df.columns:
        raise ValueError(f"There is no column called '{target}' in this file.")

    y = prepare_target(df[target])
    # Check the columns only in the rows used for training: a column can be empty in exactly those rows
    rows = df.loc[y.index]
    X = rows.drop(columns=[target, *find_unusable_columns(rows, target)])
    if X.shape[1] == 0:
        raise ValueError("No usable columns are left to learn from.")

    # With two classes, the rarer one (e.g. customers who leave) is the one we want to find
    counts = y.value_counts()
    focus = counts.idxmin() if len(counts) == 2 else None
    if focus is not None:
        scorer = make_scorer(f1_score, pos_label=focus, zero_division=0)
    else:
        scorer = "f1_macro"

    # The test rows are put aside first and used only once, for the final scores
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    leaderboard, best = [], None
    for name, model, params in get_candidates(strategy):
        started = time.time()
        # Preprocessing is inside the pipeline, so it learns only from the training rows
        pipeline = Pipeline([("prepare", build_preprocessor(X_train)), ("model", model)])
        search = GridSearchCV(pipeline, params, scoring=scorer, cv=3)
        search.fit(X_train, y_train)
        leaderboard.append({"model": name, "cv_f1": round(float(search.best_score_), 4),
                            "time_sec": round(time.time() - started, 2)})
        if best is None or search.best_score_ > best[1]:
            best = (name, search.best_score_, search.best_estimator_)
    name, _, pipeline = best

    predicted = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)
    classes = [str(c) for c in pipeline.classes_]
    average = {"pos_label": focus, "average": "binary"} if focus is not None else {"average": "macro"}
    if focus is not None:
        roc_auc = roc_auc_score(y_test == focus, probabilities[:, classes.index(focus)])
    else:
        roc_auc = roc_auc_score(y_test, probabilities, multi_class="ovr", labels=classes)

    metrics = {
        "best_model_name": name,
        "focus_class": focus,
        "test_rows": len(y_test),
        "accuracy": float(accuracy_score(y_test, predicted)),
        # Score you would get by always answering with the most common value
        "baseline_accuracy": float(y_test.value_counts(normalize=True).iloc[0]),
        "precision": float(precision_score(y_test, predicted, zero_division=0, **average)),
        "recall": float(recall_score(y_test, predicted, zero_division=0, **average)),
        "f1": float(f1_score(y_test, predicted, zero_division=0, **average)),
        "roc_auc": float(roc_auc),
        "classes": classes,
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=classes).tolist(),
        "leaderboard": sorted(leaderboard, key=lambda row: row["cv_f1"], reverse=True),
        "feature_importance": feature_importance(pipeline, X_test, y_test, scorer),
        "target_counts": {str(k): int(v) for k, v in counts.items()},
    }
    important = [col for col, score in metrics["feature_importance"].items() if score >= 0.005]
    metrics["patterns"] = find_patterns(df, target, focus, important, row_name)
    return {"pipeline": pipeline, "metrics": metrics, "schema": build_schema(X, metrics["feature_importance"])}


def feature_importance(pipeline, X, y, scorer) -> dict:
    """Shuffle one column at a time and see how much the score drops."""
    if len(X) > 1500:
        X, _, y, _ = train_test_split(X, y, train_size=1500, random_state=42, stratify=y)
    result = permutation_importance(pipeline, X, y, scoring=scorer, n_repeats=5, random_state=42)
    pairs = sorted(zip(X.columns, result.importances_mean), key=lambda p: p[1], reverse=True)
    return {col: round(max(float(score), 0.0), 4) for col, score in pairs[:10]}


def build_schema(X: pd.DataFrame, importance: dict) -> list:
    """Describe each input so the website can draw the prediction form, most important first."""
    schema = []
    for col in sorted(X.columns, key=lambda c: importance.get(c, 0), reverse=True):
        # A few real values, used later to measure how much this column mattered in one prediction
        samples = X[col].dropna().sample(20, replace=True, random_state=42).tolist()
        if is_text(X[col]):
            values = X[col].value_counts()
            schema.append({"name": col, "type": "categorical", "options": [str(v) for v in values.index[:100]], "samples": samples})
        else:
            schema.append({"name": col, "type": "numerical", "default": float(X[col].median()),
                           "min": float(X[col].min()), "max": float(X[col].max()), "samples": samples})
    return schema


def to_bytes(pipeline) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer, compress=3)
    return buffer.getvalue()


def from_bytes(data: bytes):
    return joblib.load(io.BytesIO(data))


def to_table(schema: list, rows: pd.DataFrame) -> pd.DataFrame:
    """Give the rows exactly the columns and types the model was trained on."""
    table = pd.DataFrame(index=rows.index)
    for column in schema:
        name = column["name"]
        values = rows[name] if name in rows.columns else pd.Series(np.nan, index=rows.index)
        if column["type"] == "numerical":
            table[name] = pd.to_numeric(values, errors="coerce").astype(float)
        else:
            table[name] = values.where(values.isna(), values.astype(str).str.strip()).astype(object)
    return table


def predict_one(pipeline, schema: list, inputs: dict) -> dict:
    """Predict for one set of inputs. Anything left blank is filled by the pipeline."""
    row = {}
    for column in schema:
        value = inputs.get(column["name"])
        if value is None or str(value).strip() == "":
            value = np.nan
        elif column["type"] == "numerical":
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = np.inf
            if not np.isfinite(value):
                raise ValueError(f"{column['name']} must be a number.")
        row[column["name"]] = value

    table = to_table(schema, pd.DataFrame([row]))
    probabilities = pipeline.predict_proba(table)[0]
    best = int(np.argmax(probabilities))
    return {"prediction": str(pipeline.classes_[best]), "confidence": float(probabilities[best]),
            "reasons": find_reasons(pipeline, schema, table, best, probabilities[best])}


def find_reasons(pipeline, schema, table, answer, score) -> list:
    """Which inputs pushed the model towards its answer?

    Swap one input for 20 values from other rows. If the score drops on average,
    the original value was pushing towards this answer.
    """
    known = [c for c in schema if pd.notna(table.iloc[0][c["name"]])]
    if not known:
        return []
    versions = []
    for column in known:
        copies = pd.concat([table] * len(column["samples"]), ignore_index=True)
        copies[column["name"]] = column["samples"]
        versions.append(copies)
    scores = pipeline.predict_proba(to_table(schema, pd.concat(versions, ignore_index=True)))[:, answer]

    reasons, start = [], 0
    for column in known:
        end = start + len(column["samples"])
        reasons.append({"column": column["name"], "value": str(inputs_text(table.iloc[0][column["name"]])),
                        "effect": round(float(score - scores[start:end].mean()), 3)})
        start = end
    reasons.sort(key=lambda r: r["effect"], reverse=True)
    return [r for r in reasons if r["effect"] >= 0.02][:3]


def inputs_text(value):
    return f"{value:g}" if isinstance(value, float) else value


def predict_list(pipeline, schema: list, df: pd.DataFrame, focus) -> tuple[pd.DataFrame, list]:
    """Predict every row and sort them, so the ones to look at first are on top."""
    names = [c["name"] for c in schema]
    missing = [n for n in names if n not in df.columns]
    if df.empty:
        raise ValueError("This file has no rows.")
    if len(missing) > len(names) / 2:
        raise ValueError(f"This file needs the same columns as the training data. Missing: {', '.join(missing[:8])}"
                         + ("..." if len(missing) > 8 else "."))
    probabilities = pipeline.predict_proba(to_table(schema, df))
    classes = [str(c) for c in pipeline.classes_]
    result = df.copy()
    answers = np.array(classes)[probabilities.argmax(axis=1)]
    scores = probabilities[:, classes.index(focus)] if focus is not None else probabilities.max(axis=1)
    result.insert(0, "Nexus score", scores.round(3))
    result.insert(0, "Nexus answer", answers)
    if focus is not None:
        result = result.sort_values("Nexus score", ascending=False, kind="stable")
    else:
        result = result.sort_values(["Nexus answer", "Nexus score"], ascending=[True, False], kind="stable")
    return result, missing
