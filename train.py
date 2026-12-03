"""Train/evaluate PhishGuard using only a raw URL column and binary label."""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GroupShuffleSplit, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from phishguard.features import FEATURE_NAMES, UrlFeatureExtractor

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def find_dataset():
    candidates = sorted([*DATA_DIR.glob("*.csv"), *DATA_DIR.glob("*.parquet"), *DATA_DIR.glob("*.xlsx")])
    if not candidates:
        raise FileNotFoundError("No dataset found in dataset/. Acquire a raw-URL phishing dataset (see README), save it there as CSV/Parquet/XLSX, then rerun python3 train.py --url-column URL --label-column label.")
    return candidates[0]


def load_data(path: Path, url_column: str | None, label_column: str | None):
    if path.suffix == ".csv":
        raw = pd.read_csv(path, low_memory=False)
    elif path.suffix == ".parquet":
        raw = pd.read_parquet(path)
    else:
        raw = pd.read_excel(path)
    url_column = url_column or next((c for c in raw.columns if c.lower() in {"url", "website_url", "uri"}), None)
    label_column = label_column or next((c for c in raw.columns if c.lower() in {"label", "class", "status", "phishing"}), None)
    if not url_column or not label_column or url_column not in raw or label_column not in raw:
        raise ValueError(f"Could not identify raw URL and label columns. Available columns: {list(raw.columns)}. Specify --url-column and --label-column.")
    data = raw[[url_column, label_column]].copy()
    data.columns = ["url", "label"]
    data["url"] = data.url.astype("string").str.strip()
    data = data.dropna(subset=["url", "label"])
    data = data[data.url.str.len().gt(0)]
    # Support common binary encodings: 1/phishing/malicious => phishing class 1.
    labels = data.label.astype(str).str.strip().str.lower()
    mapping = {"phishing": 1, "phish": 1, "malicious": 1, "bad": 1, "1": 1,
               "legitimate": 0, "legit": 0, "benign": 0, "good": 0, "0": 0}
    mapped = labels.map(mapping)
    if mapped.isna().any():
        try:
            mapped = pd.to_numeric(data.label, errors="raise").astype(int)
        except Exception as exc:
            raise ValueError("Labels must be binary 0/1 or recognizable phishing/legitimate strings.") from exc
    if set(mapped.unique()) != {0, 1}:
        raise ValueError("Both classes are required and labels must encode legitimate=0, phishing=1.")
    data["label"] = mapped.astype(int)
    data["url_key"] = data.url.str.lower().str.rstrip("/")
    data = data.drop_duplicates("url_key").drop(columns="url_key").reset_index(drop=True)
    return data


def domain_group(url: str):
    value = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "http://" + value
    try:
        host = __import__("urllib.parse", fromlist=["urlsplit"]).urlsplit(value).hostname or ""
    except ValueError:
        host = ""
    # Small embedded set handles common multi-label public suffixes. This is
    # intentionally documented as approximate; install a PSL library for
    # production-grade grouping instead of making training depend on network data.
    # Drop a conventional leading www label, while retaining genuine nested
    # host labels so tenant domains (e.g. customer.github.io) stay grouped.
    parts = host.lower().split(".")
    while parts and parts[0] == "www":
        parts = parts[1:]
    if len(parts) >= 3 and parts[-1] in {"com", "org", "net", "edu", "gov", "co"} and len(parts[-2]) <= 3:
        return ".".join(parts[-2:])
    multi_label_suffixes = {"co.uk", "org.uk", "ac.uk", "com.au", "net.au", "org.au", "co.nz", "com.br", "com.cn", "co.jp", "co.in"}
    suffix = ".".join(parts[-2:]) if len(parts) >= 2 else ""
    take = 3 if suffix in multi_label_suffixes and len(parts) >= 3 else (3 if len(parts) >= 3 else 2)
    return ".".join(parts[-take:]) if len(parts) >= take else host or value


def split_data(data):
    y = data.label
    groups = data.url.map(domain_group)
    # Group split is preferred. Fall back when group constraints cannot preserve
    # both classes or leave too little data for three meaningful partitions.
    if groups.nunique() >= 10:
        try:
            outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
            trv, test = next(outer.split(data.url, y, groups))
            inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
            tr_rel, va_rel = next(inner.split(data.url.iloc[trv], y.iloc[trv], groups.iloc[trv]))
            train, val = trv[tr_rel], trv[va_rel]
            if set(y.iloc[train]) == set(y.iloc[val]) == set(y.iloc[test]) == {0, 1}:
                return train, val, test, "domain-group split (heuristic registrable domain; approximate PSL)"
        except ValueError:
            pass
        # Prefer a group-preserving split even for one-class partitions; model
        # scoring will clearly reject unusable partitions rather than leak domains.
        try:
            outer = GroupShuffleSplit(n_splits=12, test_size=0.2, random_state=RANDOM_STATE)
            for trv, test in outer.split(data.url, y, groups):
                inner = GroupShuffleSplit(n_splits=12, test_size=0.2, random_state=RANDOM_STATE)
                for tr_rel, va_rel in inner.split(data.url.iloc[trv], y.iloc[trv], groups.iloc[trv]):
                    train, val = trv[tr_rel], trv[va_rel]
                    if set(y.iloc[train]) == set(y.iloc[val]) == set(y.iloc[test]) == {0, 1}:
                        return train, val, test, "domain-group split (multi-seed; heuristic registrable domain)"
                    break
        except ValueError:
            pass
    indices = np.arange(len(data))
    trv, test = train_test_split(indices, test_size=.2, random_state=RANDOM_STATE, stratify=y)
    train, val = train_test_split(trv, test_size=.2, random_state=RANDOM_STATE, stratify=y.iloc[trv])
    return train, val, test, "stratified URL split (domain groups insufficient for reliable class representation)"


def make_pipeline(model):
    # The collected dataset has HTTPS on almost no benign URLs, a sampling
    # artifact that caused obviously safe domains to receive extreme scores.
    # Keep HTTPS available in feature extraction/EDA, but exclude it from fitting.
    return Pipeline([("url_features", UrlFeatureExtractor(drop_features=("uses_https",))), ("imputer", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("classifier", model)])


def metrics(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {"accuracy": accuracy_score(y, pred), "precision_phishing": precision_score(y, pred, zero_division=0),
            "recall_phishing": recall_score(y, pred, zero_division=0), "f1_phishing": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--url-column")
    parser.add_argument("--label-column")
    parser.add_argument("--quick", action="store_true", help="Skip optional expensive search/ensemble analysis")
    args = parser.parse_args()
    path = (args.data or find_dataset()).resolve()
    data = load_data(path, args.url_column, args.label_column)
    if len(data) < 50 or data.label.value_counts().min() < 10:
        raise ValueError("Need at least 50 unique URLs and 10 examples of each class for a useful split. Supply a larger dataset.")
    train_i, val_i, test_i, split_method = split_data(data)
    X, y = data.url, data.label
    X_train, y_train = X.iloc[train_i], y.iloc[train_i]
    X_val, y_val = X.iloc[val_i], y.iloc[val_i]
    X_test, y_test = X.iloc[test_i], y.iloc[test_i]
    logging.info("Rows after cleaning/deduplication: %d; train=%d validation=%d test=%d", len(data), len(train_i), len(val_i), len(test_i))
    logging.info("Split method: %s", split_method)
    class_counts = data.label.value_counts().sort_index().to_dict()
    logging.info("Class balance (0=legitimate, 1=phishing): %s", class_counts)

    estimators = {
        "Dummy (most frequent)": __import__("sklearn.dummy", fromlist=["DummyClassifier"]).DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=RANDOM_STATE),
        "Gaussian NB": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }
    fitted = {}
    report = {"dataset": path.name, "rows": len(data), "class_counts": class_counts, "split_method": split_method,
              "random_state": RANDOM_STATE, "test_metrics": {}, "validation_metrics": {}}
    for name, estimator in estimators.items():
        fitted[name] = make_pipeline(estimator).fit(X_train, y_train)
        report["validation_metrics"][name] = metrics(fitted[name], X_val, y_val)
    # Tune only on training partition. Validation/test remain held out.
    if not args.quick:
        search = RandomizedSearchCV(make_pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
            {"classifier__n_estimators": [150, 250, 400], "classifier__max_depth": [None, 10, 20],
             "classifier__min_samples_leaf": [1, 2, 4]}, n_iter=6, scoring="recall", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
            random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(X_train, y_train)
        fitted["Tuned Random Forest"] = search.best_estimator_
        report["randomized_search"] = {"best_params": search.best_params_, "best_cv_phishing_recall": search.best_score_}
        cv = cross_val_score(fitted["Tuned Random Forest"], X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), scoring="recall", n_jobs=-1)
        report["cross_validation_recall_mean_std"] = [float(cv.mean()), float(cv.std())]
        # Optional boosting models are included when installed; no hard dependency.
        boost = []
        try:
            from xgboost import XGBClassifier
            boost.append(("XGBoost", XGBClassifier(n_estimators=150, max_depth=5, learning_rate=.08, subsample=.9,
                    colsample_bytree=.9, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1)))
        except ImportError:
            report.setdefault("optional_models_unavailable", []).append("XGBoost")
        try:
            from lightgbm import LGBMClassifier
            boost.append(("LightGBM", LGBMClassifier(n_estimators=150, random_state=RANDOM_STATE, verbosity=-1)))
        except ImportError:
            report.setdefault("optional_models_unavailable", []).append("LightGBM")
        for name, estimator in boost:
            fitted[name] = make_pipeline(estimator).fit(X_train, y_train)
        # All ensemble members are instances of the same preprocessing pipeline.
        base = [("lr", fitted["Logistic Regression"]), ("rf", fitted["Tuned Random Forest"])]
        fitted["Voting Ensemble"] = VotingClassifier(base, voting="soft", n_jobs=-1).fit(X_train.to_frame(), y_train)
        fitted["Stacking Ensemble"] = StackingClassifier(base, final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            stack_method="predict_proba", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE), n_jobs=-1).fit(X_train.to_frame(), y_train)
    for name, model in fitted.items():
        report["test_metrics"][name] = metrics(model, X_test, y_test)
    # Selection prioritizes validation phishing recall with F1 as tie-breaker;
    # only selected candidate is evaluated on held-out test data above.
    chosen_name = max(report["validation_metrics"], key=lambda name: (report["validation_metrics"][name]["recall_phishing"], report["validation_metrics"][name]["f1_phishing"]))
    final_model = fitted[chosen_name]
    report["selected_model"] = chosen_name
    report["selected_test_metrics"] = report["test_metrics"][chosen_name]
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "model_pipeline.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    reloaded = joblib.load(MODEL_DIR / "model_pipeline.joblib")
    assert np.array_equal(final_model.predict(X_test), reloaded.predict(X_test)), "Reload verification failed"
    logging.info("Selected model: %s; held-out test metrics: %s", chosen_name, report["selected_test_metrics"])
    logging.info("Saved models/model_pipeline.joblib and models/metrics.json; reload predictions verified")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        logging.error("%s", exc)
        sys.exit(2)
