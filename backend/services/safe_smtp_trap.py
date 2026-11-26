import sys

# Windows consoles default to cp1252 and crash on emoji; force UTF-8 output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import asyncio
import email
from email.message import Message
import re
import time
import logging
from datetime import datetime
from aiosmtpd.controller import Controller

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

API_URL = "http://127.0.0.1:8765/api/analyze"


def _forward_to_api(data: dict) -> dict:
    """Blocking call (run via a thread): send the trapped email to the AI backend."""
    import requests
    payload = {
        "subject": data.get("subject") or "",
        "sender": data.get("sender") or "",
        "recipients": data.get("recipients", []),
        "body": data.get("body", ""),
        "urls": data.get("urls", []),
        "campaign": data.get("subject"),
        "source": "smtp_trap",
    }
    return requests.post(API_URL, json=payload, timeout=180).json()

def extract_urls(text: str) -> list:
    """Extracts all unique HTTP/HTTPS URLs from a given text."""
    url_pattern = re.compile(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    )
    urls = url_pattern.findall(text)
    return list(set(urls))

async def process_incoming_email(data: dict):
    """
    Async hook to process incoming email data.
    In the future, this can pipe data to a FastAPI backend or an AI inference model.
    """
    print("\n" + "═"*60)
    print("🔔 NEW PHISHING CAMPAIGN INTERCEPTED 🔔".center(60))
    print("═"*60)
    print(f"Timestamp : {data.get('timestamp')}")
    print(f"Sender    : {data.get('sender')}")
    print(f"Recipient : {', '.join(data.get('recipients', []))}")
    print(f"Subject   : {data.get('subject')}")
    print("-" * 60)
    print("URLS EXTRACTED:")
    urls = data.get('urls', [])
    if urls:
        for url in urls:
            print(f" 🔗 {url}")
    else:
        print(" 🚫 No URLs found.")
    print("-" * 60)
    print("BODY CONTENT:")
    body = data.get('body', '')
    if len(body) > 500:
        print(body[:500] + "\n\n... [TRUNCATED]")
    else:
        print(body)
    print("═"*60 + "\n")

    # Send to the AI backend (Model 1 + Model 2). The SMTP reply is never blocked by this.
    try:
        result = await asyncio.to_thread(_forward_to_api, data)
        o, h = result.get("optimized", {}), result.get("heavy", {})
        print(f"🤖 AI verdict  -> Model 2: {o.get('label')} ({o.get('latency_ms', 0):.1f} ms)"
              f" | Model 1: {h.get('label')} ({h.get('latency_ms', 0):.1f} ms)  [stored as id {result.get('id')}]\n")
    except Exception as e:
        logger.warning(f"AI backend not reachable ({e}). Is uvicorn running on port 8765?")


class SMTPSinkHandler:
    async def handle_DATA(self, server, session, envelope):
        try:
            msg: Message = email.message_from_bytes(envelope.content)
            
            subject = msg.get("Subject", "No Subject")
            sender = envelope.mail_from
            recipients = envelope.rcpt_tos
            timestamp = datetime.now().isoformat()
            
            body_content = ""
            if msg.is_multipart():
                for part in msg.walk():
                    content_type = part.get_content_type()
                    content_disposition = str(part.get("Content-Disposition"))
                    
                    if content_type in ("text/plain", "text/html") and "attachment" not in content_disposition:
                        payload = part.get_payload(decode=True)
                        if payload:
                            # Decode ignoring errors to bypass encoding glitches
                            body_content += payload.decode(errors="ignore") + "\n"
            else:
                payload = msg.get_payload(decode=True)
                if payload:
                    body_content = payload.decode(errors="ignore")

            extracted_urls = extract_urls(body_content)
            
            email_data = {
                "timestamp": timestamp,
                "sender": sender,
                "recipients": recipients,
                "subject": subject,
                "body": body_content.strip(),
                "urls": extracted_urls
            }
            
            # Fire the async hook without blocking SMTP responses
            asyncio.create_task(process_incoming_email(email_data))
            
            return '250 Message accepted for delivery'
        except Exception as e:
            logger.error(f"Error processing email: {e}")
            return '500 Internal server error'

if __name__ == '__main__':
    handler = SMTPSinkHandler()
    # Listen strictly on loopback to prevent external exposure
    controller = Controller(handler, hostname='127.0.0.1', port=1025)
    
    try:
        controller.start()
        print("✅ Safe In-Memory SMTP Trap Server started.")
        print("Listening strictly on 127.0.0.1:1025 (Local Isolation)")
        print("Waiting for simulated phishing campaigns...")
        print("Press Ctrl+C to shut down.")
        
        # Keep the main thread alive while Controller runs in its own thread
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n🛑 Signal received. Initiating graceful shutdown...")
    finally:
        controller.stop()
        print("✅ Server shut down successfully. Port 1025 released.")
