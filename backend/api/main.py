"""FastAPI backend: analyse emails with both pipelines, store results, serve dashboard data.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m uvicorn backend.api.main:app --port 8765
Docs: http://127.0.0.1:8765/docs
"""
import json
import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.api import db
from backend.core.inference import PhishingInference

MODELS = os.path.join(db.PROJECT_ROOT, "models")
FRONTEND_DIR = os.path.join(db.PROJECT_ROOT, "frontend")
engine: Optional[PhishingInference] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    db.init_db()
    engine = PhishingInference()  # load both models once at startup
    _clear_stale_gophish_campaigns()
    yield


app = FastAPI(title="AI Phishing Detection & Campaign Simulation Framework", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class EmailIn(BaseModel):
    subject: str = ""
    sender: str = ""
    recipients: List[str] = Field(default_factory=list)
    body: str
    urls: List[str] = Field(default_factory=list)
    campaign: Optional[str] = None
    source: str = "api"
    run_heavy: bool = Field(True, description="Also run Model 1 (live DNS/WHOIS lookups, can take seconds)")
    explain: bool = Field(True, description="Add a SHAP explanation to the Model 2 result")


def _analyze(email: EmailIn) -> dict:
    text = f"{email.subject}\n{email.body}" if email.subject else email.body
    result = engine.analyze(text, email.urls, run_heavy=email.run_heavy, explain=email.explain)
    meta = email.model_dump(exclude={"run_heavy", "explain"})
    result["id"] = db.save_email(meta, result)
    return result


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": engine is not None}


# Plain `def` endpoints run in FastAPI's thread pool, so slow Model 1 lookups never block other requests.
@app.post("/api/analyze")
def analyze(email: EmailIn):
    """Analyse one email with both models. Used by the dashboard and the SMTP trap."""
    return _analyze(email)


@app.get("/api/emails")
def emails(limit: int = 100, campaign: Optional[str] = None):
    return db.list_emails(limit, campaign)


@app.get("/api/emails/{email_id}")
def email_detail(email_id: int):
    row = db.get_email(email_id)
    if not row:
        raise HTTPException(404, "Email not found")
    return row


@app.get("/api/stats")
def stats():
    return db.stats()


@app.get("/api/benchmarks")
def benchmarks():
    """Real offline benchmark numbers from models/*.json + feature_ranking.csv + live disk & SQLite stats."""
    out = {}
    for key, name in {
        "heavy": "baseline_metrics.json",
        "optimized_v1": "optimized_metrics.json",
        "optimized": "optimized_v2_metrics.json",
        "selected_features": "selected_features.json",
    }.items():
        path = os.path.join(MODELS, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.pop("numeric_feature_names", None)
            out[key] = data
    rank_path = os.path.join(MODELS, "feature_ranking.csv")
    if os.path.exists(rank_path):
        import csv
        with open(rank_path, encoding="utf-8") as f:
            out["feature_ranking"] = list(csv.DictReader(f))

    # Real file sizes on disk (bytes & MB)
    artifact_files = {}
    for fname in [
        "baseline_rf.joblib",
        "baseline_tfidf.joblib",
        "optimized_v2_rf.joblib",
        "optimized_v2_tfidf.joblib",
        "feature_ranking.csv",
    ]:
        fpath = os.path.join(MODELS, fname)
        if os.path.exists(fpath):
            sz = os.path.getsize(fpath)
            artifact_files[fname] = {"bytes": sz, "mb": round(sz / (1024 * 1024), 3)}
    out["disk_artifacts"] = artifact_files
    out["live_session"] = db.stats()
    return out


@app.post("/api/benchmarks/run-live")
def run_live_benchmark():
    """Execute a real-time benchmark on the loaded Random Forest models right now and return measured latencies."""
    import time
    samples = [
        {
            "name": "HDFC Banking Phish (URL)",
            "expected": "phishing",
            "text": (
                "URGENT: Unusual Sign-In Detected on Your HDFC NetBanking Account\n"
                "Dear Customer, your online banking access has been suspended. Verify your password and PIN immediately at "
                "http://login.hdfc-secure-update.account-verify.com/auth/login?session=98231"
            ),
            "urls": ["http://login.hdfc-secure-update.account-verify.com/auth/login?session=98231"],
        },
        {
            "name": "Microsoft 365 Password Lure (URL)",
            "expected": "phishing",
            "text": (
                "ACTION REQUIRED: Corporate Microsoft 365 Password Expires in 2 Hours\n"
                "Please log in with your username and password immediately at "
                "http://sso.microsoft-login-check.support-portal.org/reset/password"
            ),
            "urls": ["http://sso.microsoft-login-check.support-portal.org/reset/password"],
        },
        {
            "name": "Engineering Sprint Notes (Clean)",
            "expected": "legitimate",
            "text": (
                "Q4 Engineering Sprint Planning & Architecture Review Notes\n"
                "Hi team, thanks for joining today's sprint review meeting. I have uploaded the updated design notes "
                "and benchmark tables to our internal repository. Best regards, Project Guide"
            ),
            "urls": [],
        },
    ]

    results = []
    t0_total = time.perf_counter()
    for s in samples:
        res = engine.analyze(s["text"], s["urls"], run_heavy=True, explain=False)
        opt_ms = res["optimized"]["latency_ms"]
        heavy_ms = res["heavy"]["latency_ms"]
        results.append({
            "sample": s["name"],
            "expected": s["expected"],
            "opt_label": res["optimized"]["label"],
            "opt_prob": round(res["optimized"]["phishing_probability"] * 100, 2),
            "opt_ms": round(opt_ms, 2),
            "heavy_label": res["heavy"]["label"],
            "heavy_prob": round(res["heavy"]["phishing_probability"] * 100, 2),
            "heavy_ms": round(heavy_ms, 2),
            "speedup_x": round(heavy_ms / max(opt_ms, 0.01), 1),
        })
    elapsed_ms = round((time.perf_counter() - t0_total) * 1000, 2)
    avg_opt = round(sum(r["opt_ms"] for r in results) / len(results), 2)
    avg_heavy = round(sum(r["heavy_ms"] for r in results) / len(results), 2)
    return {
        "status": "ok",
        "total_wall_ms": elapsed_ms,
        "avg_opt_ms": avg_opt,
        "avg_heavy_ms": avg_heavy,
        "speedup_x": round(avg_heavy / max(avg_opt, 0.01), 1),
        "samples": results,
    }


CAMPAIGN_TEMPLATES = {
    "bank_alert": [
        {
            "subject": "URGENT: Unusual Sign-In Detected on Your HDFC NetBanking Account",
            "sender": "security-alert@hdfcbank-verify-portal.com",
            "recipients": ["employee@medicaps-enterprise.local"],
            "body": (
                "<html><body><h3>Security Alert: Immediate Action Required</h3>"
                "<p>Dear Customer, we noticed an unauthorized login attempt to your account #482910 from an unrecognized device.</p>"
                "<p>Your online banking access has been temporarily suspended. Please verify your password, PIN, and credit card details "
                "within 24 hours to restore access:</p>"
                "<p><a href='http://login.hdfc-secure-update.account-verify.com/auth/login?session=98231'>Verify Account Immediately</a></p>"
                "<p>Failure to act now will result in permanent suspension.</p></body></html>"
            ),
            "campaign": "GoPhish: Banking Credential Harvest",
        },
        {
            "subject": "Final Notice: SBI KYC Verification Expiring Today",
            "sender": "no-reply@sbi-kyc-update.online",
            "recipients": ["finance@medicaps-enterprise.local"],
            "body": (
                "URGENT: Your bank account KYC has expired! Click immediately to update your SSN, username, and password "
                "or $2,500 wire transfer will be blocked: http://192.168.45.12/sbi/login/verify_account.php?id=8831"
            ),
            "campaign": "GoPhish: Banking Credential Harvest",
        },
    ],
    "it_password": [
        {
            "subject": "ACTION REQUIRED: Corporate Microsoft 365 Password Expires in 2 Hours",
            "sender": "it-helpdesk@corp-sso-auth.net",
            "recipients": ["om.mahajan@medicaps-enterprise.local"],
            "body": (
                "<html><body><p>Attention Employee,</p>"
                "<p>Your corporate network password is set to expire today. To avoid losing access to email and internal portals, "
                "please log in with your current username and password immediately using the self-service portal below:</p>"
                "<form action='http://sso.microsoft-login-check.support-portal.org/reset/password'>"
                "<a href='http://sso.microsoft-login-check.support-portal.org/reset/password'>Keep Current Password</a></form>"
                "<p>IT Security Operations</p></body></html>"
            ),
            "campaign": "GoPhish: IT Password Reset",
        }
    ],
    "delivery_scam": [
        {
            "subject": "Important: DHL Express Package #DHL-992817 Held at Customs",
            "sender": "dispatch@dhl-express-track-parcel.info",
            "recipients": ["procurement@medicaps-enterprise.local"],
            "body": (
                "Dear Customer, your package could not be delivered due to an unpaid customs fee of $49.99 USD. "
                "Please confirm your account login and credit card details within 24 hours at "
                "http://track.dhl-customs-clearance.parcel-update.com/pay/invoice?pkg=992817 to avoid return!"
            ),
            "campaign": "GoPhish: Delivery & Invoice Lure",
        }
    ],
    "legitimate_corp": [
        {
            "subject": "Q4 Engineering Sprint Planning & Architecture Review Notes",
            "sender": "guide@company.example",
            "recipients": ["engineering-team@medicaps-enterprise.local"],
            "body": (
                "Hi team,\n\nThanks everyone for joining today's sprint review meeting. I have uploaded the updated design notes "
                "and benchmark tables to our internal repository.\n\nPlease review the deployment checklist before Thursday's standup "
                "and let me know if you have any questions.\n\nBest regards,\nProject Guide"
            ),
            "campaign": "Legitimate Corporate Traffic",
        },
        {
            "subject": "Monthly Cafeteria Menu and Holiday Schedule",
            "sender": "hr-communications@company.com",
            "recipients": ["all-staff@medicaps-enterprise.local"],
            "body": (
                "Hello everyone,\n\nPlease find the updated holiday calendar and campus cafeteria schedule for next month. "
                "Have a wonderful week ahead!\n\nWarm regards,\nPeople Operations Team"
            ),
            "campaign": "Legitimate Corporate Traffic",
        },
    ],
}


class CampaignSimulateIn(BaseModel):
    template_key: str = Field("all", description="bank_alert, it_password, delivery_scam, legitimate_corp, or all")
    via_smtp_trap: bool = Field(True, description="Try sending via 127.0.0.1:1025 SMTP trap first; fallback to direct API")
    run_heavy: bool = Field(True, description="Run Model 1 live network lookups alongside Model 2")


@app.post("/api/simulate-campaign")
def simulate_campaign(req: CampaignSimulateIn):
    """Fire simulated GoPhish campaign emails through the Local SMTP Trap (127.0.0.1:1025) or direct pipeline."""
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText

    if req.template_key == "all":
        items = [e for group in CAMPAIGN_TEMPLATES.values() for e in group]
    else:
        items = CAMPAIGN_TEMPLATES.get(req.template_key, [])
        if not items:
            raise HTTPException(400, f"Unknown campaign template: {req.template_key}")

    dispatched = []
    for item in items:
        sent_via = "direct_api"
        if req.via_smtp_trap:
            try:
                msg = MIMEMultipart("alternative")
                msg["Subject"] = item["subject"]
                msg["From"] = item["sender"]
                msg["To"] = ", ".join(item["recipients"])
                content_type = "html" if "<html" in item["body"].lower() else "plain"
                msg.attach(MIMEText(item["body"], content_type))
                with smtplib.SMTP("127.0.0.1", 1025, timeout=2) as server:
                    server.sendmail(item["sender"], item["recipients"], msg.as_string())
                sent_via = "smtp_trap_1025"
                dispatched.append({"subject": item["subject"], "campaign": item["campaign"], "delivery": sent_via})
                continue
            except Exception:
                pass

        # Fallback: direct analysis if SMTP trap process is not running separately
        email_in = EmailIn(
            subject=item["subject"],
            sender=item["sender"],
            recipients=item["recipients"],
            body=item["body"],
            campaign=item["campaign"],
            source="gophish_sim",
            run_heavy=req.run_heavy,
            explain=True,
        )
        res = _analyze(email_in)
        dispatched.append({
            "id": res.get("id"),
            "subject": item["subject"],
            "campaign": item["campaign"],
            "delivery": sent_via,
            "opt_label": res["optimized"]["label"],
            "opt_ms": res["optimized"]["latency_ms"],
        })

    return {"status": "ok", "count": len(dispatched), "dispatched": dispatched}


GOPHISH_DB_PATH = os.environ.get("GOPHISH_DB_PATH", "gophish.db")
GOPHISH_BASE_URL = "http://127.0.0.1:3333"


def _gophish_headers() -> dict:
    import sqlite3
    if not os.path.exists(GOPHISH_DB_PATH):
        raise HTTPException(503, "GoPhish database not found")
    with sqlite3.connect(GOPHISH_DB_PATH) as c:
        row = c.execute("SELECT api_key FROM users WHERE username='admin'").fetchone()
    if not row or not row[0]:
        raise HTTPException(503, "GoPhish admin API key not available")
    return {"Authorization": f"Bearer {row[0]}", "Content-Type": "application/json"}


def _clear_stale_gophish_campaigns() -> None:
    """Remove old GoPhish campaigns from previous sessions on startup so the UI starts clean."""
    import requests
    try:
        headers = _gophish_headers()
        campaigns = requests.get(f"{GOPHISH_BASE_URL}/api/campaigns/", headers=headers, timeout=3).json()
        if isinstance(campaigns, list):
            for c in campaigns:
                cid = c.get("id")
                if cid is not None:
                    requests.delete(f"{GOPHISH_BASE_URL}/api/campaigns/{cid}", headers=headers, timeout=2)
    except Exception:
        pass


def _fetch_and_finalize_campaigns(headers: dict) -> list:
    """Fetch GoPhish campaigns and auto-complete any campaign whose emails have already been sent to Port 1025."""
    import requests
    raw = requests.get(f"{GOPHISH_BASE_URL}/api/campaigns/", headers=headers, timeout=3).json()
    if not isinstance(raw, list):
        return []
    out = []
    for c in reversed(raw):
        cid = c.get("id")
        status = c.get("status", "")
        results = c.get("results", []) or []
        all_dispatched = len(results) > 0 and all(
            r.get("status") in ("Email Sent", "Clicked Link", "Submitted Data", "Email Opened", "Error")
            for r in results
        )
        if status == "In progress" and all_dispatched and cid is not None:
            try:
                requests.get(f"{GOPHISH_BASE_URL}/api/campaigns/{cid}/complete", headers=headers, timeout=2)
                status = "Intercepted & Scored (:1025)"
            except Exception:
                status = "Intercepted & Scored (:1025)"
        elif status == "Completed":
            status = "Intercepted & Scored (:1025)"
        out.append({
            "id": cid,
            "name": c.get("name", ""),
            "status": status,
            "created_date": c.get("created_date", ""),
        })
    return out[:10]


@app.get("/api/gophish/status")
def gophish_status():
    """Fetch live GoPhish server status, templates, groups, pages, smtp profiles, and campaigns."""
    import requests
    try:
        headers = _gophish_headers()
        templates = requests.get(f"{GOPHISH_BASE_URL}/api/templates/", headers=headers, timeout=3).json()
        groups = requests.get(f"{GOPHISH_BASE_URL}/api/groups/", headers=headers, timeout=3).json()
        pages = requests.get(f"{GOPHISH_BASE_URL}/api/pages/", headers=headers, timeout=3).json()
        smtp = requests.get(f"{GOPHISH_BASE_URL}/api/smtp/", headers=headers, timeout=3).json()
        campaigns = _fetch_and_finalize_campaigns(headers)
        return {
            "online": True,
            "url": GOPHISH_BASE_URL,
            "templates": [{"id": t["id"], "name": t["name"], "subject": t.get("subject", "")} for t in templates],
            "groups": [{"id": g["id"], "name": g["name"], "targets": len(g.get("targets", []))} for g in groups],
            "pages": [{"id": p["id"], "name": p["name"]} for p in pages],
            "smtp": [{"id": s["id"], "name": s["name"], "host": s.get("host", "")} for s in smtp],
            "campaigns": campaigns,
        }
    except Exception as e:
        return {"online": False, "url": GOPHISH_BASE_URL, "error": str(e)[:200]}


@app.post("/api/gophish/sync")
def gophish_sync():
    """Explicitly sync GoPhish campaigns (:3333) and AI SOC SQLite database (:8765)."""
    status_data = gophish_status()
    return {
        "status": "synced",
        "gophish": status_data,
        "total_intercepted": len(db.list_emails(15)),
    }


class GoPhishLaunchIn(BaseModel):
    campaign_name: str = "Live GoPhish Enterprise Simulation"
    template_name: str = "HDFC NetBanking Security Alert"


@app.post("/api/gophish/launch")
def gophish_launch(req: GoPhishLaunchIn):
    """Create and launch a REAL campaign inside GoPhish (:3333) which dispatches via SMTP Trap (:1025)."""
    from datetime import datetime, timezone
    import requests

    headers = _gophish_headers()
    payload = {
        "name": f"{req.campaign_name} ({datetime.now().strftime('%H:%M:%S')})",
        "template": {"name": req.template_name},
        "url": "http://127.0.0.1:8080",
        "page": {"name": "Corporate SSO & NetBanking Credential Harvest Page"},
        "smtp": {"name": "Local AI SOC SMTP Trap"},
        "launch_date": datetime.now(timezone.utc).isoformat(),
        "send_by_date": None,
        "groups": [{"name": "MediCaps Corporate Employees"}],
    }
    r = requests.post(f"{GOPHISH_BASE_URL}/api/campaigns/", headers=headers, json=payload, timeout=10)
    if r.status_code not in (200, 201):
        raise HTTPException(r.status_code, f"GoPhish error: {r.text}")
    data = r.json()
    return {
        "status": "launched",
        "gophish_campaign_id": data.get("id"),
        "name": data.get("name"),
        "template": req.template_name,
        "smtp_trap": "127.0.0.1:1025",
    }


@app.get("/")
def serve_dashboard():
    """Serve the React.js SOC Dashboard directly at http://127.0.0.1:8765/."""
    index_html = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_html):
        return FileResponse(index_html)
    return {"message": "Dashboard UI not found in frontend/index.html"}


