"""Alerts and the audit log.

* Escalation rules: alert when the venue status gets worse, or stays DANGER/CRITICAL past a cool-down.
  The message names the worst zone, the time to critical and the single best action, so a steward on
  the ground knows what to do without opening the dashboard.
* Channels: dashboard log (always), Telegram, email (SMTP), SMS (Twilio) and any webhook
  (Slack / Discord incoming webhooks work). Settings live in data/alerts.json; secrets are masked
  in the browser.
* Audit log (SQLite): every alert, scenario event, camera reading and operator action, with time.
"""
import json
import smtplib
import sqlite3
import threading
import urllib.parse
import urllib.request
from base64 import b64encode
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

ORDER = {"SAFE": 0, "WATCH": 1, "DANGER": 2, "CRITICAL": 3}
COOLDOWN_MIN = 3.0          # simulated minutes before the same level can alert again
MASK = "********"
SECRET_FIELDS = {"bot_token", "password", "auth_token"}
CHANNELS = ("telegram", "email", "sms", "webhook")
DEFAULTS = {
    "min_level": "DANGER",
    "telegram": {"enabled": False, "bot_token": "", "chat_id": ""},
    "email": {"enabled": False, "host": "", "port": 587, "username": "", "password": "",
              "sender": "", "recipients": ""},
    "sms": {"enabled": False, "account_sid": "", "auth_token": "", "from_number": "", "to_number": ""},
    "webhook": {"enabled": False, "url": ""},
}


# ---------------------------------------------------------------- channel settings
class AlertSettings:
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        s = json.loads(json.dumps(DEFAULTS))
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text())
            except ValueError:
                saved = {}
            if saved.get("min_level") in ORDER:
                s["min_level"] = saved["min_level"]
            for ch in CHANNELS:
                s[ch].update(saved.get(ch, {}))
        return s

    def public(self):
        s = self.load()
        for ch in CHANNELS:
            for f in SECRET_FIELDS & s[ch].keys():
                if s[ch][f]:
                    s[ch][f] = MASK
        return s

    def save(self, new):
        cur = self.load()
        if new.get("min_level") in ORDER:
            cur["min_level"] = new["min_level"]
        for ch in CHANNELS:
            for f, v in (new.get(ch) or {}).items():
                if f not in cur[ch] or (f in SECRET_FIELDS and v == MASK):
                    continue
                cur[ch][f] = bool(v) if f == "enabled" else (int(v) if f == "port" else str(v).strip())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(cur, indent=2))
        return self.public()


def _post(url, data=None, headers=None, json_body=None, timeout=8):
    body = json.dumps(json_body).encode() if json_body is not None else (
        urllib.parse.urlencode(data).encode() if data is not None else None)
    req = urllib.request.Request(url, data=body, headers=headers or {}, method="POST")
    if json_body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


def send_telegram(cfg, text):
    _post(f"https://api.telegram.org/bot{cfg['bot_token']}/sendMessage", data={"chat_id": cfg["chat_id"], "text": text})


def send_email(cfg, text):
    msg = EmailMessage()
    msg["Subject"] = text.splitlines()[0][:120]
    msg["From"] = cfg["sender"] or cfg["username"]
    msg["To"] = cfg["recipients"]
    msg.set_content(text)
    with smtplib.SMTP(cfg["host"], int(cfg["port"]), timeout=15) as server:
        server.starttls()
        if cfg["username"]:
            server.login(cfg["username"], cfg["password"])
        server.send_message(msg)


def send_sms(cfg, text):
    token = b64encode(f"{cfg['account_sid']}:{cfg['auth_token']}".encode()).decode()
    _post(f"https://api.twilio.com/2010-04-01/Accounts/{cfg['account_sid']}/Messages.json",
          data={"From": cfg["from_number"], "To": cfg["to_number"], "Body": text[:600]},
          headers={"Authorization": f"Basic {token}"})


def send_webhook(cfg, text):
    _post(cfg["url"], json_body={"text": text})


SENDERS = {"telegram": send_telegram, "email": send_email, "sms": send_sms, "webhook": send_webhook}


# ---------------------------------------------------------------- event log + escalation
class EventLog:
    def __init__(self, path=":memory:", settings_path=None, background=True):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        if settings_path is None:
            settings_path = Path(path).with_name("alerts.json") if path != ":memory:" else Path("alerts.json")
        self.settings = AlertSettings(settings_path)
        self.background = background
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, ts TEXT, sim_t REAL, kind TEXT, level TEXT, message TEXT)""")
        self.db.commit()
        self.last_level, self.last_alert_t = "SAFE", -1e9

    def add(self, sim_t, kind, message, level=""):
        with self.lock:
            self.db.execute("INSERT INTO events (ts, sim_t, kind, level, message) VALUES (?,?,?,?,?)",
                            (datetime.now().isoformat(timespec="seconds"), sim_t, kind, level, message))
            self.db.commit()

    def recent(self, limit=30, kinds=None):
        q = "SELECT ts, sim_t, kind, level, message FROM events"
        args = []
        if kinds:
            q += f" WHERE kind IN ({','.join('?' * len(kinds))})"
            args = list(kinds)
        q += " ORDER BY id DESC LIMIT ?"
        with self.lock:
            rows = self.db.execute(q, args + [limit]).fetchall()
        return [{"ts": r[0], "t": r[1], "kind": r[2], "level": r[3], "message": r[4]} for r in rows]

    def clear(self):
        with self.lock:
            self.db.execute("DELETE FROM events")
            self.db.commit()
        self.last_level, self.last_alert_t = "SAFE", -1e9

    def check(self, sim_t, status, worst_zone, recommendation, venue_name=""):
        """Raise an alert when the status gets worse (or stays bad past the cool-down)."""
        worse = ORDER[status] > ORDER[self.last_level]
        repeat = status in ("DANGER", "CRITICAL") and sim_t - self.last_alert_t >= COOLDOWN_MIN
        alert = None
        if ORDER[status] >= 1 and (worse or repeat):
            alert = f"{status}: {worst_zone}."
            if recommendation:
                alert += f" Do now: {recommendation['text']} (cuts modelled risk {recommendation['reduction_pct']}%)."
            self.add(sim_t, "alert", alert, status)
            self.last_alert_t = sim_t
            if ORDER[status] >= ORDER[self.settings.load()["min_level"]]:
                self.dispatch(f"CrowdSense {venue_name}\n{alert}")
        elif status == "SAFE" and self.last_level != "SAFE":
            self.add(sim_t, "info", "Back to SAFE", "SAFE")
        self.last_level = status
        return alert

    def deliver(self, text):
        """Send to every enabled channel now. Returns {channel: 'sent' | error}."""
        settings, results = self.settings.load(), {}
        for ch in CHANNELS:
            if not settings[ch]["enabled"]:
                continue
            try:
                SENDERS[ch](settings[ch], text)
                results[ch] = "sent"
            except Exception as exc:              # a failing channel must never stop the dashboard
                results[ch] = f"failed: {exc}"
                self.add(0, "error", f"{ch} alert failed: {exc}")
        return results

    def dispatch(self, text):
        if self.background:
            threading.Thread(target=self.deliver, args=(text,), daemon=True).start()
        else:
            self.deliver(text)
