"""Tiny SQLite store for analysed emails (one file, no server needed)."""
import json
import os
import sqlite3
import threading
from datetime import datetime
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "phish_soc.db")
_lock = threading.Lock()


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


MAX_EMAILS = 15


def init_db():
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            received_at TEXT, sender TEXT, recipients TEXT, subject TEXT, body TEXT, urls TEXT,
            campaign TEXT, source TEXT,
            opt_label TEXT, opt_prob REAL, opt_ms REAL,
            heavy_label TEXT, heavy_prob REAL, heavy_ms REAL,
            result_json TEXT)""")
        c.execute(f"DELETE FROM emails WHERE id NOT IN (SELECT id FROM emails ORDER BY id DESC LIMIT {MAX_EMAILS})")


def save_email(meta: Dict, result: Dict) -> int:
    o, h = result.get("optimized", {}), result.get("heavy", {})
    with _lock, _conn() as c:
        cur = c.execute(
            """INSERT INTO emails (received_at, sender, recipients, subject, body, urls, campaign, source,
               opt_label, opt_prob, opt_ms, heavy_label, heavy_prob, heavy_ms, result_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now().isoformat(timespec="seconds"), meta.get("sender"), json.dumps(meta.get("recipients", [])),
             meta.get("subject"), meta.get("body"), json.dumps(meta.get("urls", [])), meta.get("campaign"),
             meta.get("source", "api"), o.get("label"), o.get("phishing_probability"), o.get("latency_ms"),
             h.get("label"), h.get("phishing_probability"), h.get("latency_ms"), json.dumps(result)))
        new_id = cur.lastrowid
        c.execute(f"DELETE FROM emails WHERE id NOT IN (SELECT id FROM emails ORDER BY id DESC LIMIT {MAX_EMAILS})")
        return new_id


def _row(r: sqlite3.Row, full: bool) -> Dict:
    d = dict(r)
    d["recipients"] = json.loads(d["recipients"] or "[]")
    d["urls"] = json.loads(d["urls"] or "[]")
    result = json.loads(d.pop("result_json"))
    if full:
        d["result"] = result
    else:
        d["body"] = (d["body"] or "")[:200]
    return d


def list_emails(limit: int = MAX_EMAILS, campaign: Optional[str] = None) -> List[Dict]:
    limit = min(limit, MAX_EMAILS)
    q, args = "SELECT * FROM emails", []
    if campaign:
        q += " WHERE campaign = ?"
        args.append(campaign)
    q += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    with _lock, _conn() as c:
        c.execute(f"DELETE FROM emails WHERE id NOT IN (SELECT id FROM emails ORDER BY id DESC LIMIT {MAX_EMAILS})")
        return [_row(r, False) for r in c.execute(q, args).fetchall()]


def get_email(email_id: int) -> Optional[Dict]:
    with _lock, _conn() as c:
        r = c.execute("SELECT * FROM emails WHERE id = ?", (email_id,)).fetchone()
        return _row(r, True) if r else None


def stats() -> Dict:
    with _lock, _conn() as c:
        row = c.execute("""SELECT COUNT(*) n,
            SUM(opt_label='phishing') opt_phish, SUM(heavy_label='phishing') heavy_phish,
            AVG(opt_ms) opt_avg, AVG(heavy_ms) heavy_avg,
            SUM(heavy_label IS NOT NULL AND heavy_label = opt_label) agree,
            SUM(heavy_label IS NOT NULL) n_heavy FROM emails""").fetchone()
        camps = c.execute("""SELECT COALESCE(campaign,'(none)') campaign, COUNT(*) received,
            SUM(opt_label='phishing') flagged FROM emails GROUP BY campaign""").fetchall()
        timeline = c.execute("""SELECT id, opt_ms, heavy_ms FROM emails ORDER BY id DESC LIMIT 30""").fetchall()
    n = row["n"] or 0
    return {
        "total_emails": n,
        "optimized_flagged": row["opt_phish"] or 0,
        "heavy_flagged": row["heavy_phish"] or 0,
        "optimized_avg_ms": row["opt_avg"],
        "heavy_avg_ms": row["heavy_avg"],
        "agreement_pct": (row["agree"] / row["n_heavy"] * 100) if row["n_heavy"] else None,
        "campaigns": [dict(r) for r in camps],
        "recent_latency": [dict(r) for r in reversed(timeline)],
    }
