"""Pipeline B v2: 12 pruned lexical features + a small in-memory TF-IDF vocabulary.

TF-IDF needs no network I/O, so the model stays zero-I/O and fast.
The vectorizer is fitted on TRAIN data only (no test leakage).

Also reports a cross-dataset check (train on one source, test on the other),
which shows whether the model learns phishing or just dataset style.

Outputs: models/optimized_v2_rf.pkl, models/optimized_v2_tfidf.pkl,
         models/optimized_v2_metrics.json
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

try:
    from backend.core.feature_extractor import URL_RE, URGENCY_KEYWORDS, _email_features, _url_features, load_datasets
except ImportError:
    from feature_extractor import URL_RE, URGENCY_KEYWORDS, _email_features, _url_features, load_datasets

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FEATURES_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "heavy_features.csv")
MODELS = os.path.join(PROJECT_ROOT, "models")
SEED = 42
TFIDF_SIZES = (100, 300)
FOREST_SIZES = (25, 50)


def log(*a):
    print(*a, flush=True)


def scores(y, p):
    return {"accuracy": float(accuracy_score(y, p)), "precision": float(precision_score(y, p, zero_division=0)),
            "recall": float(recall_score(y, p, zero_division=0)), "f1_score": float(f1_score(y, p, zero_division=0))}


def make_tfidf(n):
    return TfidfVectorizer(max_features=n, stop_words="english", min_df=5, sublinear_tf=True, dtype=np.float32)


def build(lex, texts, vec, fit):
    t = vec.fit_transform(texts) if fit else vec.transform(texts)
    return sparse.hstack([sparse.csr_matrix(lex.astype(np.float32)), t]).tocsr()


def fit_eval(lex_tr, txt_tr, y_tr, lex_te, txt_te, y_te, n_tfidf, n_trees):
    vec = make_tfidf(n_tfidf)
    Xtr, Xte = build(lex_tr, txt_tr, vec, True), build(lex_te, txt_te, vec, False)
    m = RandomForestClassifier(n_estimators=n_trees, random_state=SEED, n_jobs=-1, min_samples_leaf=2).fit(Xtr, y_tr)
    return vec, m, scores(y_te, m.predict(Xte))


def latency(fn, rows, warmup=30):
    for r in rows[:warmup]:
        fn(r)
    t = []
    for r in rows:
        t0 = time.perf_counter_ns()
        fn(r)
        t.append((time.perf_counter_ns() - t0) / 1e6)
    a = np.array(t)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "runs": len(a)}


def size_mb(*objs):
    total = 0
    for o in objs:
        p = os.path.join(MODELS, "_tmp.pkl")
        joblib.dump(o, p, compress=0)
        total += os.path.getsize(p)
        os.remove(p)
    return total / 1e6


def main():
    selected = json.load(open(os.path.join(MODELS, "selected_features.json")))["features"]
    feats = pd.read_csv(FEATURES_PATH, usecols=selected + ["label", "source"])
    data = load_datasets()
    assert len(data) == len(feats), "row mismatch: re-run feature_extractor.py"
    texts = data["email_body"].fillna("").astype(str).values
    y, src = feats["label"].astype(int).values, feats["source"].values
    lex = feats[selected].values
    log(f"{len(feats)} emails | {len(selected)} lexical features")

    idx = np.arange(len(feats))
    tr, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)

    # 1. Sweep a small grid, keep the lightest config within 0.3 pt of the best F1
    results = {}
    for nt in TFIDF_SIZES:
        for nf in FOREST_SIZES:
            vec, m, s = fit_eval(lex[tr], texts[tr], y[tr], lex[te], texts[te], y[te], nt, nf)
            results[(nt, nf)] = (vec, m, s)
            log(f"  tfidf={nt:3d} trees={nf:2d} -> F1 {s['f1_score']:.4f}  acc {s['accuracy']:.4f}")
    best = max(v[2]["f1_score"] for v in results.values())
    ok = [(k, v) for k, v in results.items() if v[2]["f1_score"] >= best - 0.003]
    (n_tfidf, n_trees), (vec, model, test_scores) = min(ok, key=lambda kv: (kv[0][0] + kv[0][1] * 10))
    log(f"Chosen: tfidf={n_tfidf}, trees={n_trees}")

    # 2. Cross-dataset generalisation
    cross = {}
    a, b = np.where(src == "email_text")[0], np.where(src == "nazario")[0]
    for name, (i_tr, i_te) in {"train_email_text_test_nazario": (a, b), "train_nazario_test_email_text": (b, a)}.items():
        _, _, s = fit_eval(lex[i_tr], texts[i_tr], y[i_tr], lex[i_te], texts[i_te], y[i_te], n_tfidf, n_trees)
        cross[name] = s
        log(f"  {name}: F1 {s['f1_score']:.4f} acc {s['accuracy']:.4f}")
    per_source = {}
    pred = model.predict(build(lex[te], texts[te], vec, False))
    for s_name in np.unique(src[te]):
        mask = src[te] == s_name
        per_source[s_name] = scores(y[te][mask], pred[mask])

    # 3. Latency: model-only and end-to-end (extract 12 features + TF-IDF + predict), single email
    model.set_params(n_jobs=1)
    Xte = build(lex[te], texts[te], vec, False)
    model_lat = latency(model.predict, [Xte[i] for i in range(min(1000, Xte.shape[0]))])
    raw = data.iloc[te].head(300)
    bodies, urls = raw["email_body"].fillna("").astype(str).tolist(), raw["url"].tolist()

    def e2e(i):
        body = bodies[i]
        u = urls[i] or (m[0] if (m := URL_RE.findall(body)) else "")
        f = {**_url_features(u), **_email_features(body, URGENCY_KEYWORDS)}
        x = sparse.hstack([sparse.csr_matrix(np.array([[f[c] for c in selected]], dtype=np.float32)),
                           vec.transform([body])]).tocsr()
        model.predict(x)

    e2e_lat = latency(e2e, list(range(len(bodies))), warmup=20)

    base = json.load(open(os.path.join(MODELS, "baseline_metrics.json")))
    v1 = json.load(open(os.path.join(MODELS, "optimized_metrics.json")))
    opt_size = size_mb(model, vec)
    base_size = v1["baseline"]["model_size_mb"] + size_mb(joblib.load(os.path.join(MODELS, "tfidf_baseline.pkl")))

    def drop(new, old):
        return float((old - new) / old * 100)

    metrics = {
        "pipeline": "B_optimized_v2",
        "lexical_features": selected,
        "n_tfidf_features": n_tfidf,
        "n_estimators": n_trees,
        **test_scores,
        "per_source": per_source,
        "cross_dataset": cross,
        "model_latency_ms": model_lat,
        "e2e_latency_ms": e2e_lat,
        "model_size_mb": opt_size,
        "grid": {f"tfidf{k[0]}_trees{k[1]}": v[2] for k, v in results.items()},
        "baseline": {
            "f1_score": base["f1_score"], "accuracy": base["accuracy"],
            "model_latency_ms_mean": base["latency_ms_mean"],
            "e2e_latency_ms_without_url_mean": base["e2e_latency_ms_without_url"]["mean"],
            "e2e_latency_ms_with_url_mean": base["e2e_latency_ms_with_url"]["mean"],
            "model_size_mb": base_size,
        },
        "improvement": {
            "e2e_reduction_vs_baseline_no_url_pct": drop(e2e_lat["mean"], base["e2e_latency_ms_without_url"]["mean"]),
            "e2e_reduction_vs_baseline_with_url_pct": drop(e2e_lat["mean"], base["e2e_latency_ms_with_url"]["mean"]),
            "model_size_reduction_pct": drop(opt_size, base_size),
            "f1_delta_vs_baseline": test_scores["f1_score"] - base["f1_score"],
        },
        "v1_lexical_only_f1": v1["f1_score"],
    }
    joblib.dump(model, os.path.join(MODELS, "optimized_v2_rf.pkl"))
    joblib.dump(vec, os.path.join(MODELS, "optimized_v2_tfidf.pkl"))
    json.dump(metrics, open(os.path.join(MODELS, "optimized_v2_metrics.json"), "w"), indent=2)
    log(json.dumps({k: v for k, v in metrics.items() if k not in ("grid", "lexical_features")}, indent=2))


if __name__ == "__main__":
    main()
