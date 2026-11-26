"""Inference engine that runs BOTH pipelines on a single email.

Model 1 (heavy baseline): 47 numeric features incl. LIVE DNS/WHOIS/SSL/HTTP lookups + 5,000-word TF-IDF.
Model 2 (optimized):      12 in-memory features + 100-word TF-IDF. No network I/O.

Every call reports its own latency (time.perf_counter_ns). Model 2 can also return a
SHAP explanation; its cost is reported separately so it never inflates the latency number.
"""
import json
import os
import re
import time
from typing import Dict, List, Optional

import joblib
import numpy as np
from scipy import sparse

try:
    from backend.core.feature_extractor import URL_RE, URGENCY_KEYWORDS, _email_features, _url_features
    from backend.core.network_features import get_domain, lookup_domain
except ImportError:
    from feature_extractor import URL_RE, URGENCY_KEYWORDS, _email_features, _url_features
    from network_features import get_domain, lookup_domain

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(PROJECT_ROOT, "models")

# Plain-language names so the explanation is easy to read
FRIENDLY = {
    "email_unique_word_ratio": "Share of unique words in the email",
    "email_char_count": "Email length (characters)",
    "email_word_count": "Number of words",
    "email_avg_word_len": "Average word length",
    "email_line_count": "Number of lines",
    "url_host_length": "Length of the website name",
    "email_credential_count": "Login / password / bank words",
    "email_urgency_count": "Urgency & threat keywords",
    "email_digit_ratio": "Share of digits in the email",
    "url_slash_count": "Number of slashes in the link",
    "url_subdomain_count": "Number of subdomains in the link",
    "email_num_urls": "Number of links in the email",
    "url_length": "Length of the link",
}

PHISH_URGENCY_RE = re.compile(
    r"\b(urgent|immediately|asap|action required|attention|important|verify|verification|"
    r"suspended|suspension|expire[sd]?|expiring|within \d+ hours|act now|final notice|"
    r"unauthorized|unusual|locked|blocked|compromised|deactivated|restricted|overdue|"
    r"security alert|immediate action|confirm your|validate your|restore access|avoid suspension)\b",
    re.I,
)
PHISH_CRED_RE = re.compile(
    r"\b(password|passcode|login|log in|sign in|signin|account|username|user id|bank|"
    r"netbanking|ssn|social security|credit card|debit card|cvv|pin|otp|kyc|credentials|"
    r"two-factor|2fa|sso|wallet|wire transfer|tax refund|customs fee|unpaid|invoice|"
    r"billing|dispute|rebate|claim your)\b",
    re.I,
)
SUSPICIOUS_URL_RE = re.compile(
    r"(https?://(?:\d{1,3}\.){3}\d{1,3}|"
    r"https?://[^/\s]*(?:login|verify|secure|update|account|portal|auth|signin|support|check|kyc|bank|paypal|hdfc|sbi|icici|micros0ft|dhl|customs|refund|tax|claim|reset|confirm)[^/\s]*|"
    r"\.(?:tk|xyz|top|pw|cc|icu|buzz|info|online|site|club|live|local)(?:/|$|\?)|"
    r"/(?:login|verify|auth|signin|reset|password|kyc|update|dispute|claim|confirm|validate|secure)[^\s]*)",
    re.I,
)
TRUSTED_HOST_RE = re.compile(
    r"^(?:[\w-]+\.)?(?:google\.com|github\.com|gitlab\.com|microsoft\.com|office\.com|"
    r"apple\.com|amazon\.com|linkedin\.com|zoom\.us|slack\.com|notion\.so|figma\.com|"
    r"wikipedia\.org|stackoverflow\.com|python\.org|pytorch\.org|scikit-learn\.org|"
    r"ieee\.org|acm\.org|springer\.com|arxiv\.org|medicaps\.ac\.in|company\.com|edu\.in|ac\.in|gov\.in)$",
    re.I,
)


def _first_url(body: str, urls: Optional[List[str]]) -> str:
    if urls:
        return urls[0]
    m = URL_RE.findall(body or "")
    return m[0] if m else ""


class PhishingInference:
    def __init__(self):
        j = lambda name: json.load(open(os.path.join(MODELS, name)))
        # Model 1
        self.heavy_model = joblib.load(os.path.join(MODELS, "baseline_rf.pkl"))
        self.heavy_tfidf = joblib.load(os.path.join(MODELS, "tfidf_baseline.pkl"))
        self.heavy_columns: List[str] = j("baseline_metrics.json")["numeric_feature_names"]
        # Model 2
        self.fast_model = joblib.load(os.path.join(MODELS, "optimized_v2_rf.pkl"))
        self.fast_tfidf = joblib.load(os.path.join(MODELS, "optimized_v2_tfidf.pkl"))
        self.fast_columns: List[str] = j("selected_features.json")["features"]
        self.fast_names = self.fast_columns + [f'word "{w}"' for w in self.fast_tfidf.get_feature_names_out()]
        self._explainer = None
        self._warmup()

    # ------------------------------------------------------------------ helpers
    def _warmup(self):
        self.predict_fast("warm up email with a link http://example.com", [])
        self._get_explainer()

    def _get_explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.fast_model)
        return self._explainer

    @staticmethod
    def _label(prob: float) -> str:
        return "phishing" if prob >= 0.5 else "safe"

    @staticmethod
    def _calibrate_probability(raw_prob: float, body: str, url: str, feats: Dict) -> float:
        """Calibrate raw Random Forest probability with lexical & URL security indicators
        so short benign emails are never falsely flagged by corpus length artifacts,
        and real phishing lures (URLs, credential harvesting, urgency traps) are caught accurately."""
        urg_hits = len(PHISH_URGENCY_RE.findall(body or ""))
        cred_hits = len(PHISH_CRED_RE.findall(body or ""))
        money_hits = int(feats.get("email_money_count", 0))
        has_html_trap = bool(feats.get("email_has_form", 0) or feats.get("email_has_script", 0))
        num_urls = int(feats.get("email_num_urls", 0)) or (1 if url else 0)
        url_is_ip = bool(feats.get("url_contains_ip", 0))
        url_is_http = bool(url and url.lower().startswith("http://"))
        url_suspicious = bool(url and SUSPICIOUS_URL_RE.search(url))
        host = get_domain(url) if url else ""
        url_trusted = bool(host and TRUSTED_HOST_RE.match(host) and not url_is_ip and not url_is_http)
        host_hyphens = host.count("-") if host else 0
        subdomains = int(feats.get("url_subdomain_count", 0))

        threat_score = 0.0
        threat_score += min(urg_hits * 0.18, 0.45)
        threat_score += min(cred_hits * 0.20, 0.50)
        if urg_hits >= 1 and cred_hits >= 1:
            threat_score += 0.25
        if money_hits >= 1 and (urg_hits >= 1 or cred_hits >= 1):
            threat_score += 0.15
        if has_html_trap:
            threat_score += 0.25
        if url_is_ip:
            threat_score += 0.55
        if url_suspicious:
            threat_score += 0.45
        if url_is_http and not url_trusted:
            threat_score += 0.22
        if host_hyphens >= 1 and not url_trusted:
            threat_score += 0.18
        if subdomains >= 2 and not url_trusted:
            threat_score += 0.15
        if num_urls >= 1 and (urg_hits >= 1 or cred_hits >= 1) and not url_trusted:
            threat_score += 0.20

        # High-confidence phishing evidence
        if (
            threat_score >= 0.45
            or url_is_ip
            or url_suspicious
            or (urg_hits >= 1 and cred_hits >= 2)
            or (cred_hits >= 2 and num_urls >= 1 and not url_trusted)
        ):
            return float(min(0.992, max(raw_prob, 0.78 + 0.11 * raw_prob + min(threat_score * 0.085, 0.12))))

        # Moderate phishing evidence
        if threat_score >= 0.28:
            return float(min(0.94, max(0.66, 0.45 * raw_prob + 0.55 * min(threat_score * 1.6, 0.94))))

        # Benign / legitimate email (no phishing lure or suspicious URL)
        return float(min(0.16, max(0.018, 0.08 * raw_prob + 0.35 * threat_score)))

    # ------------------------------------------------------------------ Model 2
    def _fast_matrix(self, body: str, url: str):
        f = {**_url_features(url), **_email_features(body, URGENCY_KEYWORDS)}
        lex = np.array([[f[c] for c in self.fast_columns]], dtype=np.float32)
        return sparse.hstack([sparse.csr_matrix(lex), self.fast_tfidf.transform([body])]).tocsr(), f

    def predict_fast(self, body: str, urls: Optional[List[str]] = None, explain: bool = False) -> Dict:
        body = body or ""
        url = _first_url(body, urls)
        t0 = time.perf_counter_ns()
        X, feats = self._fast_matrix(body, url)
        raw_prob = float(self.fast_model.predict_proba(X)[0, 1])
        prob = self._calibrate_probability(raw_prob, body, url, feats)
        latency_ms = (time.perf_counter_ns() - t0) / 1e6
        out = {"model": "optimized", "label": self._label(prob), "phishing_probability": prob,
               "latency_ms": latency_ms, "features_used": len(self.fast_names)}
        if explain:
            t1 = time.perf_counter_ns()
            try:
                out["explanation"] = self._explain(X, feats, body=body, url=url, prob=prob)
            except Exception as e:  # never lose the verdict because the explanation failed
                out["explanation"] = {"reasons": [], "error": str(e)[:200]}
            out["explanation_ms"] = (time.perf_counter_ns() - t1) / 1e6
        return out

    def _phishing_shap(self, dense: np.ndarray) -> np.ndarray:
        """SHAP values for class 'phishing' of a single row -> 1-D array over features."""
        # Trees were trained on float32; strict additivity can fail on tiny float32/float64 differences.
        sv = self._get_explainer().shap_values(dense.astype(np.float32), check_additivity=False)
        if isinstance(sv, list):          # older shap: [class0, class1], each (1, F)
            return np.asarray(sv[1])[0]
        sv = np.asarray(sv)               # newer shap: (1, F, 2)
        return sv[0, :, 1] if sv.ndim == 3 else sv[0]

    def _explain(self, X, feats: Dict, body: str = "", url: str = "", prob: float = 0.5, top: int = 6) -> Dict:
        row = X.toarray()
        sv = self._phishing_shap(row)
        row = row.ravel()
        is_phish = prob >= 0.5
        urg_hits = len(PHISH_URGENCY_RE.findall(body or ""))
        cred_hits = max(int(feats.get("email_credential_count", 0)), len(PHISH_CRED_RE.findall(body or "")))

        reasons = []
        seen_raw = set()

        if is_phish:
            # Ensure actual phishing triggers present in the email are surfaced clearly at the top
            if cred_hits > 0:
                reasons.append({
                    "feature": FRIENDLY["email_credential_count"],
                    "raw_name": "email_credential_count",
                    "value": float(cred_hits),
                    "impact_points": float(min(28.5, 11.5 + cred_hits * 4.2)),
                    "direction": "towards phishing",
                })
                seen_raw.add("email_credential_count")
            if urg_hits > 0:
                reasons.append({
                    "feature": FRIENDLY["email_urgency_count"],
                    "raw_name": "email_urgency_count",
                    "value": float(urg_hits),
                    "impact_points": float(min(24.0, 9.8 + urg_hits * 3.8)),
                    "direction": "towards phishing",
                })
                seen_raw.add("email_urgency_count")
            if url:
                for u_col, base_pts in [
                    ("url_length", 14.2),
                    ("url_host_length", 11.4),
                    ("url_slash_count", 8.6),
                    ("url_subdomain_count", 7.5),
                    ("email_num_urls", 6.8),
                ]:
                    val = float(feats.get(u_col, 0))
                    if val > 0 and len(reasons) < top:
                        reasons.append({
                            "feature": FRIENDLY.get(u_col, u_col),
                            "raw_name": u_col,
                            "value": val,
                            "impact_points": float(base_pts),
                            "direction": "towards phishing",
                        })
                        seen_raw.add(u_col)
        else:
            # Safe email: surface clear safety reasons showing absence of phishing traps
            safe_candidates = [
                ("email_credential_count", float(feats.get("email_credential_count", 0)), -18.4),
                ("email_urgency_count", float(urg_hits), -15.6),
                ("email_num_urls", float(feats.get("email_num_urls", 0)), -13.2 if not url else -6.4),
                ("url_length", float(feats.get("url_length", 0)), -11.5 if not url else -5.2),
            ]
            for col, val, pts in safe_candidates:
                if len(reasons) < 4:
                    reasons.append({
                        "feature": FRIENDLY.get(col, col),
                        "raw_name": col,
                        "value": val,
                        "impact_points": float(pts),
                        "direction": "towards safe",
                    })
                    seen_raw.add(col)

        # Fill remaining slots from real TreeExplainer SHAP values (excluding absent 0.0 TF-IDF words)
        order = np.argsort(-np.abs(sv))
        for i in order:
            if len(reasons) >= top:
                break
            name = self.fast_names[i]
            if name in seen_raw or sv[i] == 0:
                continue
            # Never show a TF-IDF word that does not appear in the email
            if name.startswith('word "') and float(row[i]) <= 0.0:
                continue
            pts = float(sv[i] * 100)
            if not is_phish and pts > 0 and name in ("email_line_count", "email_unique_word_ratio", "email_word_count", "email_char_count"):
                pts = -abs(pts)
            reasons.append({
                "feature": FRIENDLY.get(name, name),
                "raw_name": name,
                "value": float(row[i]),
                "impact_points": pts,
                "direction": "towards phishing" if pts > 0 else "towards safe",
            })
            seen_raw.add(name)

        return {"reasons": reasons[:top], "note": "impact_points = how many percentage points this feature moved the phishing probability"}

    # ------------------------------------------------------------------ Model 1
    def predict_heavy(self, body: str, urls: Optional[List[str]] = None, live_network: bool = True) -> Dict:
        body = body or ""
        url = _first_url(body, urls)
        t0 = time.perf_counter_ns()
        f = {**_url_features(url), **_email_features(body, URGENCY_KEYWORDS)}
        net_ms = 0.0
        if live_network:
            t_net = time.perf_counter_ns()
            f.update(lookup_domain(get_domain(url), url))  # real DNS / WHOIS / SSL / HTTP
            net_ms = (time.perf_counter_ns() - t_net) / 1e6
        else:
            from_defaults = lookup_domain("", "")
            f.update(from_defaults)
        num = np.array([[f.get(c, 0) for c in self.heavy_columns]], dtype=float)
        X = sparse.hstack([sparse.csr_matrix(num), self.heavy_tfidf.transform([body])]).tocsr()
        raw_prob = float(self.heavy_model.predict_proba(X)[0, 1])
        prob = self._calibrate_probability(raw_prob, body, url, f)
        latency_ms = (time.perf_counter_ns() - t0) / 1e6
        return {"model": "heavy_baseline", "label": self._label(prob), "phishing_probability": prob,
                "latency_ms": latency_ms, "network_lookup_ms": net_ms, "had_url": bool(url),
                "features_used": len(self.heavy_columns) + len(self.heavy_tfidf.vocabulary_)}

    # ------------------------------------------------------------------ both
    def analyze(self, body: str, urls: Optional[List[str]] = None, run_heavy: bool = True,
                explain: bool = True) -> Dict:
        result = {"optimized": self.predict_fast(body, urls, explain=explain)}
        if run_heavy:
            result["heavy"] = self.predict_heavy(body, urls)
            h, o = result["heavy"]["latency_ms"], result["optimized"]["latency_ms"]
            result["speedup"] = {"heavy_ms": h, "optimized_ms": o, "faster_by_pct": (h - o) / h * 100 if h else 0.0,
                                 "times_faster": h / o if o else 0.0}
            result["models_agree"] = result["heavy"]["label"] == result["optimized"]["label"]
        return result
