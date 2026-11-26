"""Train the HEAVY baseline (Pipeline A): 47 numeric (lexical+NLP+network) + TF-IDF features.

Outputs:
    models/baseline_rf.pkl        - trained model (joblib)
    models/baseline_metrics.json  - accuracy, precision, recall, F1, latency (model-only and end-to-end)
"""
import json
import os
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

try:
    from backend.core.feature_extractor import HeavyFeatureExtractor, load_datasets
    from backend.core.network_features import NetworkFeatureExtractor
except ImportError:
    from feature_extractor import HeavyFeatureExtractor, load_datasets
    from network_features import NetworkFeatureExtractor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FEATURES_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "heavy_features.csv")
TFIDF_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "tfidf_matrix.npz")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "baseline_rf.pkl")
METRICS_PATH = os.path.join(PROJECT_ROOT, "models", "baseline_metrics.json")
RANDOM_STATE = 42


def _stats(times_ms) -> dict:
    a = np.array(times_ms)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "min": float(a.min()), "max": float(a.max()), "runs": int(len(a))}


def benchmark_latency(model, X, n_runs: int = 1000, warmup: int = 50) -> dict:
    """Model-only single-instance predict() latency in ms via time.perf_counter_ns()."""
    n_runs = min(n_runs, X.shape[0])
    rows = [X[i] for i in range(n_runs)]
    for r in rows[:warmup]:
        model.predict(r)
    times = []
    for r in rows:
        t0 = time.perf_counter_ns()
        model.predict(r)
        times.append((time.perf_counter_ns() - t0) / 1e6)
    return _stats(times)


def benchmark_end_to_end(model, extractor: HeavyFeatureExtractor, raw_rows: pd.DataFrame) -> dict:
    """Full Pipeline-A latency per email: feature extraction (incl. LIVE DNS/WHOIS/SSL/HTTP) + predict."""
    with tempfile.TemporaryDirectory() as tmp:
        extractor.network = NetworkFeatureExtractor(cache_path=os.path.join(tmp, "empty_cache.json"), workers=1)
        times = []
        for i in range(len(raw_rows)):
            one = raw_rows.iloc[[i]]
            t0 = time.perf_counter_ns()
            numeric = extractor._numeric_features(one)
            tfidf = extractor.vectorizer.transform(one["email_body"].fillna("").astype(str))
            x = sparse.hstack([sparse.csr_matrix(numeric.values.astype(float)), tfidf]).tocsr()
            model.predict(x)
            times.append((time.perf_counter_ns() - t0) / 1e6)
    return _stats(times)


def _scores(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "n": int(len(y_true)),
    }


def main():
    df = pd.read_csv(FEATURES_PATH)
    tfidf = sparse.load_npz(TFIDF_PATH)
    y = df["label"].astype(int).values
    source = df["source"].values if "source" in df.columns else np.array(["all"] * len(df))
    numeric = df.drop(columns=[c for c in ("label", "source") if c in df.columns])
    numeric_names = list(numeric.columns)
    X = sparse.hstack([sparse.csr_matrix(numeric.values.astype(float)), tfidf]).tocsr()
    print(f"Loaded {X.shape[0]} rows | {len(numeric_names)} numeric + {tfidf.shape[1]} TF-IDF features")

    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    X_train, X_test, y_train, y_test, src_test = X[tr], X[te], y[tr], y[te], source[te]

    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    model.set_params(n_jobs=1)  # avoid thread-pool overhead skewing single-instance latency
    model_latency = benchmark_latency(model, X_test)

    # End-to-end latency on held-out raw emails: 30 with a URL (real network I/O) + 30 without
    full = load_datasets()
    test_raw = full.iloc[te]
    with_url = test_raw[test_raw["url"] != ""].head(30)
    without_url = test_raw[test_raw["url"] == ""].head(30)
    extractor = HeavyFeatureExtractor(use_network=False)
    extractor.vectorizer = joblib.load(os.path.join(PROJECT_ROOT, "models", "tfidf_baseline.pkl"))
    extractor._is_fitted = True
    e2e_url = benchmark_end_to_end(model, extractor, with_url)
    e2e_nourl = benchmark_end_to_end(model, extractor, without_url)

    metrics = {
        "model": "RandomForestClassifier",
        "pipeline": "A_heavy_baseline",
        "n_estimators": 100,
        "n_numeric_features": len(numeric_names),
        "n_tfidf_features": int(tfidf.shape[1]),
        "train_size": int(len(tr)),
        "test_size": int(len(te)),
        **_scores(y_test, y_pred),
        "per_source": {s: _scores(y_test[src_test == s], y_pred[src_test == s]) for s in np.unique(src_test)},
        "latency_ms_mean": model_latency["mean"],
        "latency_ms_median": model_latency["median"],
        "latency_ms_p95": model_latency["p95"],
        "latency_ms_min": model_latency["min"],
        "latency_ms_max": model_latency["max"],
        "latency_runs": model_latency["runs"],
        "e2e_latency_ms_with_url": e2e_url,
        "e2e_latency_ms_without_url": e2e_nourl,
        "numeric_feature_names": numeric_names,
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    summary = {k: v for k, v in metrics.items() if k != "numeric_feature_names"}
    print(json.dumps(summary, indent=2))
    print(f"Saved {MODEL_PATH}\nSaved {METRICS_PATH}")


if __name__ == "__main__":
    main()
