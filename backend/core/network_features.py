"""Real network-based ("heavy") features: DNS, WHOIS, SSL and HTTP redirect lookups.

These need external I/O and are intentionally slow - they are what the
optimized (feature-pruned, zero-I/O) pipeline avoids. Results are cached per
domain in data/cache/network_cache.json so batch extraction is repeatable.
"""
import json
import os
import socket
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional
from urllib.parse import urlparse

import dns.resolver
import requests
import whois

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE_PATH = os.path.join(PROJECT_ROOT, "data", "cache", "network_cache.json")
TIMEOUT = 4

NETWORK_FEATURE_NAMES = [
    "net_dns_resolves",
    "net_dns_a_count",
    "net_dns_has_mx",
    "net_dns_min_ttl",
    "net_whois_ok",
    "net_domain_age_days",
    "net_domain_expiry_days",
    "net_ssl_valid",
    "net_ssl_days_left",
    "net_http_redirects",
    "net_http_status",
    "net_response_ms",
]
DEFAULTS = {k: 0 for k in NETWORK_FEATURE_NAMES}
DEFAULTS["net_domain_age_days"] = -1
DEFAULTS["net_domain_expiry_days"] = -1
DEFAULTS["net_ssl_days_left"] = -1
DEFAULTS["net_http_status"] = -1
DEFAULTS["net_dns_min_ttl"] = -1


def get_domain(url: str) -> str:
    if not url:
        return ""
    try:
        host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    except ValueError:
        return ""
    return host.lower()


def _to_dt(value) -> Optional[datetime]:
    if isinstance(value, list):
        value = [v for v in value if v]
        value = min(value) if value else None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def lookup_domain(domain: str, url: str = "") -> Dict[str, float]:
    """Run all real lookups for one domain. Never raises; failures give defaults."""
    f = dict(DEFAULTS)
    if not domain:
        return f
    now = datetime.now(timezone.utc)

    # DNS
    resolver = dns.resolver.Resolver()
    resolver.lifetime = resolver.timeout = TIMEOUT
    try:
        ans = resolver.resolve(domain, "A")
        f["net_dns_resolves"] = 1
        f["net_dns_a_count"] = len(ans)
        f["net_dns_min_ttl"] = int(ans.rrset.ttl)
    except Exception:
        pass
    try:
        resolver.resolve(domain, "MX")
        f["net_dns_has_mx"] = 1
    except Exception:
        pass

    # WHOIS
    try:
        w = whois.whois(domain)
        created, expires = _to_dt(w.creation_date), _to_dt(w.expiration_date)
        if created:
            f["net_whois_ok"] = 1
            f["net_domain_age_days"] = max((now - created).days, 0)
        if expires:
            f["net_domain_expiry_days"] = (expires - now).days
    except Exception:
        pass

    # SSL certificate
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((domain, 443), timeout=TIMEOUT) as sock:
            with ctx.wrap_socket(sock, server_hostname=domain) as s:
                cert = s.getpeercert()
        exp = datetime.strptime(cert["notAfter"], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
        f["net_ssl_valid"] = 1
        f["net_ssl_days_left"] = (exp - now).days
    except Exception:
        pass

    # HTTP: redirects, status, response time
    try:
        t0 = time.perf_counter()
        r = requests.get(url if "://" in url else "http://" + url, timeout=TIMEOUT, allow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0"}, stream=True)
        f["net_response_ms"] = (time.perf_counter() - t0) * 1000
        f["net_http_redirects"] = len(r.history)
        f["net_http_status"] = r.status_code
        r.close()
    except Exception:
        pass
    return f


class NetworkFeatureExtractor:
    """Cached, multithreaded wrapper over lookup_domain()."""

    def __init__(self, cache_path: str = CACHE_PATH, workers: int = 32):
        self.cache_path = cache_path
        self.workers = workers
        self.cache: Dict[str, Dict[str, float]] = {}
        if os.path.exists(cache_path):
            with open(cache_path) as fh:
                self.cache = json.load(fh)

    def save_cache(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w") as fh:
            json.dump(self.cache, fh)

    def prefetch(self, urls: Iterable[str]):
        """Look up all uncached domains in parallel and persist the cache."""
        todo: Dict[str, str] = {}
        for u in urls:
            d = get_domain(u)
            if d and d not in self.cache and d not in todo:
                todo[d] = u
        if not todo:
            return
        print(f"Network lookups for {len(todo)} new domains ({self.workers} threads)...")
        with ThreadPoolExecutor(self.workers) as ex:
            results = list(ex.map(lambda kv: lookup_domain(kv[0], kv[1]), todo.items()))
        for d, res in zip(todo, results):
            self.cache[d] = res
        self.save_cache()

    def features(self, url: str) -> Dict[str, float]:
        d = get_domain(url)
        if not d:
            return dict(DEFAULTS)
        if d not in self.cache:
            self.cache[d] = lookup_domain(d, url)
        return self.cache[d]
