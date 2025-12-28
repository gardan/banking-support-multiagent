import os
import re
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    st.error("OPENAI_API_KEY not found. Add it to your environment or a .env file.")
    st.stop()

client = OpenAI(api_key=API_KEY)

DB_PATH = Path("./support_tickets.db").resolve()
TICKET_REGEX = re.compile(r"(?:ticket\s*#?\s*|#)(\d{6})", re.IGNORECASE)

def db_connect():
    return sqlite3.connect(DB_PATH)

def now_iso():
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"

def db_init():
    with db_connect() as con:
        cur = con.cursor()
        cur.execute('''
        CREATE TABLE IF NOT EXISTS support_tickets (
            ticket_number TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            issue_summary TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        ''')
        cur.execute('''
        CREATE TABLE IF NOT EXISTS ticket_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_number TEXT NOT NULL,
            event_type TEXT NOT NULL,
            message TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(ticket_number) REFERENCES support_tickets(ticket_number)
        );
        ''')
        con.commit()

def ticket_exists(ticket_number: str) -> bool:
    with db_connect() as con:
        cur = con.cursor()
        cur.execute("SELECT 1 FROM support_tickets WHERE ticket_number=? LIMIT 1", (ticket_number,))
        return cur.fetchone() is not None

def generate_unique_ticket_number() -> str:
    import random
    for _ in range(1000):
        t = f"{random.randint(0, 999999):06d}"
        if not ticket_exists(t):
            return t
    raise RuntimeError("Could not generate unique ticket number.")

def add_event(ticket_number: str, event_type: str, message: str=""):
    ts = now_iso()
    with db_connect() as con:
        cur = con.cursor()
        cur.execute(
            "INSERT INTO ticket_events(ticket_number, event_type, message, created_at) VALUES (?, ?, ?, ?)",
            (ticket_number, event_type, message, ts)
        )
        con.commit()

def create_ticket(user_id: str, issue_summary: str, status: str="unresolved") -> str:
    ticket_number = generate_unique_ticket_number()
    ts = now_iso()
    with db_connect() as con:
        cur = con.cursor()
        cur.execute(
            "INSERT INTO support_tickets(ticket_number, user_id, issue_summary, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (ticket_number, user_id, issue_summary, status, ts, ts)
        )
        con.commit()
    add_event(ticket_number, "created", issue_summary)
    return ticket_number

def get_ticket(ticket_number: str):
    with db_connect() as con:
        cur = con.cursor()
        cur.execute(
            "SELECT ticket_number, user_id, issue_summary, status, created_at, updated_at FROM support_tickets WHERE ticket_number=?",
            (ticket_number,)
        )
        row = cur.fetchone()
        if not row:
            return None
        keys = ["ticket_number","user_id","issue_summary","status","created_at","updated_at"]
        return dict(zip(keys, row))

def extract_ticket_number(text: str) -> Optional[str]:
    m = TICKET_REGEX.search(text)
    return m.group(1) if m else None

# ---------- Agents ----------
@dataclass
class AgentResult:
    response: str
    agent: str
    classification: Dict[str, Any]
    db_action: str
    ticket: Optional[Dict[str, Any]]
    logs: List[str]

CLASSIFIER_SYSTEM = (
    "You are a banking customer support triage classifier.\n\n"
    "Classify the user's message into exactly ONE category:\n"
    "- positive_feedback\n- negative_feedback\n- query\n\n"
    "Return ONLY valid JSON with keys:\n"
    "{\n  \"category\": \"positive_feedback|negative_feedback|query\",\n"
    "  \"sentiment\": \"positive|negative|neutral\",\n"
    "  \"summary\": \"<short summary, <= 15 words>\",\n"
    "  \"ticket_number\": \"<6-digit string or null>\"\n}\n\n"
    "Rules:\n"
    "- Praise/thanks/compliments => positive_feedback\n"
    "- Complaints/dissatisfaction => negative_feedback\n"
    "- Questions or requests for help/status/how-to => query\n"
    "- If a 6-digit ticket number appears, set ticket_number to it.\n"
)

RESPONSE_SYSTEM = (
    "You are a helpful banking customer support assistant.\n"
    "Rules:\n"
    "- Be concise, friendly, and professional.\n"
    "- Never ask for or reveal sensitive credentials.\n"
    "- For negative experiences: apologize and explain next steps.\n"
    "- For positive feedback: thank the user warmly.\n"
)

class ClassifierAgent:
    name = "ClassifierAgent"
    def run(self, message: str) -> Dict[str, Any]:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role":"system","content":CLASSIFIER_SYSTEM},
                {"role":"user","content":message},
            ],
        )
        content = (resp.choices[0].message.content or "").strip()
        try:
            data = json.loads(content)
        except Exception:
            data = {"category": "query", "sentiment": "neutral", "summary": message[:60], "ticket_number": None}

        data.setdefault("category", "query")
        data.setdefault("sentiment", "neutral")
        data.setdefault("summary", message[:60])
        data.setdefault("ticket_number", None)

        tn = data.get("ticket_number")
        if tn in ("", "null"):
            tn = None
        if tn is None:
            tn = extract_ticket_number(message)
        if tn is not None:
            tn = str(tn).strip()
            if not re.fullmatch(r"\d{6}", tn):
                tn = None
        data["ticket_number"] = tn
        return data

class FeedbackHandlerAgent:
    name = "FeedbackHandlerAgent"
    def run(self, user_id: str, message: str, classification: Dict[str, Any]) -> AgentResult:
        logs: List[str] = []
        category = classification.get("category", "query")
        summary = classification.get("summary", "Customer feedback")

        if category == "positive_feedback":
            logs.append("Positive feedback → no ticket created.")
            prompt = f"User said: {message}\nWrite a short thank-you response."
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.3,
                messages=[{"role":"system","content":RESPONSE_SYSTEM},{"role":"user","content":prompt}],
            )
            return AgentResult((resp.choices[0].message.content or "").strip(), self.name, classification, "none", None, logs)

        logs.append("Negative feedback → create 6-digit ticket and insert unresolved record.")
        ticket_number = create_ticket(user_id=user_id, issue_summary=summary, status="unresolved")
        add_event(ticket_number, "user_message", message)

        prompt = (
            f"User said: {message}\nTicket number: {ticket_number}\n"
            "Write an apology and confirm we created a ticket. Include the ticket number and next steps."
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.3,
            messages=[{"role":"system","content":RESPONSE_SYSTEM},{"role":"user","content":prompt}],
        )
        return AgentResult((resp.choices[0].message.content or "").strip(), self.name, classification, f"created_ticket:{ticket_number}", get_ticket(ticket_number), logs)

class QueryHandlerAgent:
    name = "QueryHandlerAgent"
    def run(self, user_id: str, message: str, classification: Dict[str, Any]) -> AgentResult:
        logs: List[str] = []
        ticket_number = classification.get("ticket_number") or extract_ticket_number(message)

        if not ticket_number:
            logs.append("Query → no ticket number found.")
            return AgentResult(
                "Please share your 6-digit ticket number (e.g., #123456) and I will check the status.",
                self.name, classification, "none", None, logs
            )

        t = get_ticket(ticket_number)
        add_event(ticket_number, "looked_up", f"Lookup by user {user_id}")

        if not t:
            logs.append(f"Ticket {ticket_number} not found.")
            return AgentResult(
                f"I couldn't find ticket #{ticket_number} in our system. Please double-check the number.",
                self.name, classification, "lookup_not_found", None, logs
            )

        logs.append(f"Ticket {ticket_number} found → returning status.")
        response = (
            f"Ticket #{ticket_number} status: {t['status']}\n"
            f"Summary: {t['issue_summary']}\n"
            f"Last updated: {t['updated_at']}"
        )
        return AgentResult(response, self.name, classification, f"lookup_ticket:{ticket_number}", t, logs)

class Orchestrator:
    def __init__(self):
        self.classifier = ClassifierAgent()
        self.feedback = FeedbackHandlerAgent()
        self.query = QueryHandlerAgent()

    def handle(self, user_id: str, message: str) -> AgentResult:
        logs: List[str] = []
        cls = self.classifier.run(message)
        logs.append(f"Classifier output: {cls}")

        category = cls.get("category", "query")
        if category in ("positive_feedback", "negative_feedback"):
            res = self.feedback.run(user_id, message, cls)
        else:
            res = self.query.run(user_id, message, cls)

        res.logs = logs + res.logs
        return res

# ---------- UI ----------
st.set_page_config(page_title="Banking Support Multi-Agent Assistant", layout="wide")
st.title("🏦 Banking Customer Support — Multi‑Agent AI Assistant")
st.caption("Classifies feedback vs queries, responds appropriately, and manages tickets in a SQLite support_tickets DB.")

db_init()
orch = Orchestrator()

with st.sidebar:
    st.header("User")
    user_id = st.text_input("User ID", value="user_001")
    show_debug = st.checkbox("Show agent logs", value=True)
    st.divider()
    st.subheader("Recent tickets")
    with db_connect() as con:
        cur = con.cursor()
        cur.execute("SELECT ticket_number, status, updated_at, issue_summary FROM support_tickets ORDER BY updated_at DESC LIMIT 10")
        rows = cur.fetchall()
    for r in rows:
        st.write(f"#{r[0]} — {r[1]} — {r[2]}")
        st.caption(r[3])

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_debug" not in st.session_state:
    st.session_state.last_debug = None

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Type your message…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        res = orch.handle(user_id, prompt)
        st.session_state.last_debug = res

        assistant_text = res.response
        if res.ticket:
            assistant_text += f"\n\n**Ticket:** #{res.ticket['ticket_number']} — **{res.ticket['status']}**"
        st.session_state.messages.append({"role": "assistant", "content": assistant_text})
        st.rerun()

with col2:
    st.subheader("Agent Output")
    if st.session_state.last_debug:
        res = st.session_state.last_debug
        st.markdown(f"**Agent chosen:** `{res.agent}`")
        st.markdown(f"**DB action:** `{res.db_action}`")
        st.json(res.classification)
        if res.ticket:
            st.markdown("**Ticket record:**")
            st.json(res.ticket)
        if show_debug:
            st.markdown("**Logs:**")
            for line in res.logs:
                st.write(f"- {line}")
    else:
        st.info("Send a message to see classification and DB actions.")