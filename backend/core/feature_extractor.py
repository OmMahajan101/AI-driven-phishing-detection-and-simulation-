"""Heavy feature extraction (35 lexical/NLP + 12 real network features + TF-IDF).

Input DataFrame columns:
    * ``email_body`` - raw email text
    * ``url``        - optional; if missing/empty the first URL found in the body is used
    * ``label``      - optional; passed through to the saved CSV

Run as a script to process ``email_text.csv`` and ``Nazario_5.csv``.
"""
import math
import os
import pickle
import re
from collections import Counter
from typing import List, Optional
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

try:  # allow both `python backend/core/feature_extractor.py` and package import
    from backend.core.network_features import NetworkFeatureExtractor
except ImportError:
    from network_features import NetworkFeatureExtractor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_FEATURES_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "heavy_features.csv")
DEFAULT_VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "models", "tfidf_baseline.pkl")
DEFAULT_TFIDF_MATRIX_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "tfidf_matrix.npz")

URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
IP_RE = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
HTML_RE = re.compile(r"<\s*(html|body|div|span|table|a|p|br|img|form|script|style|font|td|tr)\b[^>]*>", re.I)
MONEY_RE = re.compile(r"[$€£]\s?\d|\b\d+\s?(usd|dollars|eur)\b", re.I)

URGENCY_KEYWORDS = [
    "urgent", "immediately", "asap", "action required", "attention", "important",
    "verify", "suspended", "expire", "within 24 hours", "act now", "final notice",
]
CREDENTIAL_KEYWORDS = ["password", "login", "log in", "account", "username", "bank", "ssn", "credit card", "pin"]


def shannon_entropy(s: str) -> float:
    """Shannon entropy (bits per character) of a string."""
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _count_kw(text_lower: str, keywords: List[str]) -> int:
    return sum(text_lower.count(k) for k in keywords)


def _url_features(url: str) -> dict:
    url = url or ""
    try:
        parsed = urlparse(url if "://" in url else "http://" + url) if url else urlparse("")
        host, path = parsed.netloc, parsed.path
    except ValueError:
        host, path = "", ""
    host_parts = [p for p in host.split(".") if p]
    return {
        "url_length": len(url),
        "url_entropy": shannon_entropy(url),
        "url_at_count": url.count("@"),
        "url_dash_count": url.count("-"),
        "url_qmark_count": url.count("?"),
        "url_dot_count": url.count("."),
        "url_contains_ip": int(bool(IP_RE.search(host or url))),
        "url_eq_count": url.count("="),
        "url_amp_count": url.count("&"),
        "url_pct_count": url.count("%"),
        "url_slash_count": url.count("/"),
        "url_underscore_count": url.count("_"),
        "url_digit_count": sum(ch.isdigit() for ch in url),
        "url_https": int(url.lower().startswith("https")),
        "url_host_length": len(host),
        "url_path_length": len(path),
        "url_subdomain_count": max(len(host_parts) - 2, 0),
    }


def _email_features(text: str, urgency_keywords: List[str]) -> dict:
    text = text or ""
    low = text.lower()
    words = text.split()
    n_words = len(words)
    n_chars = len(text)
    return {
        "email_word_count": n_words,
        "email_char_count": n_chars,
        "email_has_html": int(bool(HTML_RE.search(text))),
        "email_urgency_count": _count_kw(low, urgency_keywords),
        "email_num_urls": len(URL_RE.findall(text)),
        "email_exclaim_count": text.count("!"),
        "email_upper_ratio": sum(c.isupper() for c in text) / n_chars if n_chars else 0.0,
        "email_digit_ratio": sum(c.isdigit() for c in text) / n_chars if n_chars else 0.0,
        "email_avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "email_unique_word_ratio": len({w.lower() for w in words}) / n_words if n_words else 0.0,
        "email_line_count": text.count("\n") + 1 if text else 0,
        "email_has_form": int("<form" in low),
        "email_has_script": int("<script" in low),
        "email_has_img": int("<img" in low),
        "email_anchor_count": low.count("<a "),
        "email_money_count": len(MONEY_RE.findall(text)),
        "email_credential_count": _count_kw(low, CREDENTIAL_KEYWORDS),
        "email_question_count": text.count("?"),
    }


class HeavyFeatureExtractor:
    """Extracts 35 lexical/NLP numeric features plus a baseline TF-IDF representation."""

    def __init__(
        self,
        urgency_keywords: Optional[List[str]] = None,
        tfidf_max_features: int = 5000,
        tfidf_ngram_range: tuple = (1, 2),
        features_path: str = DEFAULT_FEATURES_PATH,
        vectorizer_path: str = DEFAULT_VECTORIZER_PATH,
        use_network: bool = True,
        tfidf_matrix_path: str = DEFAULT_TFIDF_MATRIX_PATH,
    ):
        self.use_network = use_network
        self.tfidf_matrix_path = tfidf_matrix_path
        self.network = NetworkFeatureExtractor() if use_network else None
        self.urgency_keywords = urgency_keywords or URGENCY_KEYWORDS
        self.features_path = features_path
        self.vectorizer_path = vectorizer_path
        self.vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features, ngram_range=tfidf_ngram_range,
            stop_words="english", sublinear_tf=True, min_df=2,
        )
        self._is_fitted = False

    def _numeric_features(self, df: pd.DataFrame) -> pd.DataFrame:
        bodies = df["email_body"].fillna("").astype(str)
        if "url" in df.columns:
            urls = df["url"].fillna("").astype(str)
        else:
            urls = pd.Series([""] * len(df), index=df.index)
        # Fall back to first URL embedded in the body
        urls = [u if u else (m[0] if (m := URL_RE.findall(b)) else "") for u, b in zip(urls, bodies)]
        if self.network is not None:
            self.network.prefetch(urls)
            rows = [
                {**_url_features(u), **_email_features(b, self.urgency_keywords), **self.network.features(u)}
                for u, b in zip(urls, bodies)
            ]
        else:
            rows = [{**_url_features(u), **_email_features(b, self.urgency_keywords)} for u, b in zip(urls, bodies)]
        return pd.DataFrame(rows, index=df.index)

    def _combine(self, numeric: pd.DataFrame, tfidf) -> pd.DataFrame:
        names = [f"tfidf_{t}" for t in self.vectorizer.get_feature_names_out()]
        mat = sparse.hstack([sparse.csr_matrix(numeric.values.astype(float)), tfidf]).tocsr()
        return pd.DataFrame.sparse.from_spmatrix(mat, index=numeric.index, columns=list(numeric.columns) + names)

    def fit_transform(self, df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
        """Fit TF-IDF, extract features, and (optionally) save the CSV and vectorizer."""
        numeric = self._numeric_features(df)
        tfidf = self.vectorizer.fit_transform(df["email_body"].fillna("").astype(str))
        self._is_fitted = True
        if save:
            out = numeric.copy()
            if "label" in df.columns:
                out["label"] = df["label"].values
            if "source" in df.columns:
                out["source"] = df["source"].values
            os.makedirs(os.path.dirname(self.features_path), exist_ok=True)
            out.to_csv(self.features_path, index=False)
            os.makedirs(os.path.dirname(self.vectorizer_path), exist_ok=True)
            with open(self.vectorizer_path, "wb") as f:
                pickle.dump(self.vectorizer, f)
            sparse.save_npz(self.tfidf_matrix_path, tfidf.tocsr())
        return self._combine(numeric, tfidf)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data with the fitted (or previously saved) vectorizer."""
        if not self._is_fitted:
            if os.path.exists(self.vectorizer_path):
                with open(self.vectorizer_path, "rb") as f:
                    self.vectorizer = pickle.load(f)
                self._is_fitted = True
            else:
                raise RuntimeError("HeavyFeatureExtractor must be fitted before calling transform().")
        numeric = self._numeric_features(df)
        tfidf = self.vectorizer.transform(df["email_body"].fillna("").astype(str))
        return self._combine(numeric, tfidf)


def load_datasets(root: str = PROJECT_ROOT) -> pd.DataFrame:
    """Load and unify email_text.csv and Nazario_5.csv into [email_body, url, label]."""
    et = pd.read_csv(os.path.join(root, "email_text.csv"))
    et = et.rename(columns={"text": "email_body"})[["email_body", "label"]]
    et["url"] = ""
    nz = pd.read_csv(os.path.join(root, "Nazario_5.csv"))
    nz["email_body"] = nz["body"]
    # 'urls' column in Nazario is a 0/1 flag, not a URL -> take first real URL from the body
    nz["url"] = nz["body"].fillna("").apply(lambda t: (m[0] if (m := URL_RE.findall(t)) else ""))
    nz["source"] = "nazario"
    et["source"] = "email_text"
    nz = nz[["email_body", "url", "label", "source"]]
    df = pd.concat([et[["email_body", "url", "label", "source"]], nz], ignore_index=True)
    return df.dropna(subset=["email_body"]).drop_duplicates(subset=["email_body"]).reset_index(drop=True)


if __name__ == "__main__":
    data = load_datasets()
    print(f"Loaded {len(data)} emails")
    extractor = HeavyFeatureExtractor()
    feats = extractor.fit_transform(data)
    n_numeric = len(pd.read_csv(DEFAULT_FEATURES_PATH, nrows=1).columns) - 1
    print(f"Numeric features: {n_numeric}, TF-IDF features: {len(extractor.vectorizer.vocabulary_)}")
    print(f"Saved {DEFAULT_FEATURES_PATH}\nSaved {DEFAULT_VECTORIZER_PATH}")
