import os
import re
import json
import math
from collections import Counter
import html
import shutil
import logging
import tempfile
from pathlib import Path

import numpy as np
import requests
import uvicorn
from pypdf import PdfReader
from groq import Groq
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

# -----------------------------
# Configuration
# -----------------------------
MODEL = os.getenv("MODEL", "openai/gpt-oss-20b")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
OVERLAP = int(os.getenv("OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "6"))
MAX_HISTORY = 6
MAX_SCORE = 5
MAX_SESSIONS = 200

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("studymate")

UNKNOWN_PHRASES = (
    "i don't know", "i dont know", "don't know", "dont know",
    "no idea", "not sure", "i'm not sure", "im not sure",
    "i cannot answer", "i can't answer", "skip", "skip this",
)

# -----------------------------
# Safe clients
# -----------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
RESEND_API_KEY = os.getenv("RESEND_API_KEY")
REPORT_TO = os.getenv("REPORT_TO") or os.getenv("GMAIL_USER")

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


def configuration_status():
    missing = []
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    return missing


def llm(prompt, temperature=0.3, tokens=1200):
    if client is None:
        raise RuntimeError("StudyMate is not configured: GROQ_API_KEY is missing.")
    kwargs = {
        "model": MODEL,
        "temperature": temperature,
        "max_tokens": tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if "gpt-oss" in MODEL:
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    result = client.chat.completions.create(**kwargs)
    return result.choices[0].message.content or ""


def llm_json(prompt, temperature=0, tokens=1200):
    last = ""
    for attempt in range(2):
        last = llm(prompt, temperature, tokens * (attempt + 1)).strip()
        cleaned = re.sub(
            r"^\s*```(?:json)?\s*|\s*```\s*$", "", last, flags=re.I
        ).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Recover the JSON part if the model wrapped it in prose.
            starts = [x for x in (cleaned.find("{"), cleaned.find("[")) if x >= 0]
            ends = [x for x in (cleaned.rfind("}"), cleaned.rfind("]")) if x >= 0]
            if starts and ends:
                try:
                    return json.loads(cleaned[min(starts):max(ends) + 1])
                except json.JSONDecodeError:
                    pass
    raise ValueError(f"Model returned invalid JSON: {last[:300]}")


# -----------------------------
# Retrieval (keyword search, BM25: tiny memory, no model, no API)
# -----------------------------
def normalize_text(text):
    text = text or ""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]{2,}", text.lower()):
        if len(w) > 4:
            w = re.sub(r"(ing|ed|es|s)$", "", w)  # light stemming
        out.append(w)
    return out


def chunk_page(text, page_number):
    text = normalize_text(text)
    if not text:
        return []

    step = max(1, CHUNK_SIZE - OVERLAP)
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start:start + CHUNK_SIZE].strip()
        if len(chunk) >= 80:
            chunks.append({"text": chunk, "page": page_number})
    return chunks


def build_kb(paths):
    chunks = []

    for path in paths:
        try:
            reader = PdfReader(path)
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                chunks.extend(chunk_page(text, page_number))
        except Exception as exc:
            log.exception("PDF processing failed for %s", path)
            raise RuntimeError(f"Could not read '{Path(path).name}': {exc}") from exc

    if not chunks:
        return None

    df = Counter()
    for chunk in chunks:
        chunk["tf"] = Counter(tokens(chunk["text"]))
        chunk["len"] = sum(chunk["tf"].values()) or 1
        df.update(chunk["tf"].keys())

    return {
        "chunks": chunks,
        "df": df,
        "avgdl": sum(c["len"] for c in chunks) / len(chunks),
        "files": [Path(p).name for p in paths],
    }


def retrieve(kb, query, top_k=TOP_K):
    chunks, df, n = kb["chunks"], kb["df"], len(kb["chunks"])
    q_terms = set(tokens(query))
    k1, b = 1.5, 0.75

    score = np.zeros(n, dtype=np.float32)
    for term in q_terms:
        if term not in df:
            continue
        idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for i, c in enumerate(chunks):
            f = c["tf"].get(term, 0)
            if f:
                score[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * c["len"] / kb["avgdl"]))

    if score.max() <= 0:  # nothing matched: spread across the document
        ranked = np.linspace(0, n - 1, min(top_k, n), dtype=int)
    else:
        ranked = np.argsort(score)[::-1]

    # Diverse page-aware selection.
    chosen, pages_seen = [], set()
    for idx in ranked:
        idx = int(idx)
        page = chunks[idx]["page"]
        if page not in pages_seen or len(chosen) < max(2, top_k // 2):
            chosen.append({
                "text": chunks[idx]["text"],
                "page": page,
                "score": float(score[idx]),
                "chunk_index": idx,
            })
            pages_seen.add(page)
        if len(chosen) >= top_k:
            break

    return chosen


# -----------------------------
# Session + memory
# -----------------------------
def new_session():
    return {
        "kb": None,
        "quiz": [],
        "index": 0,
        "results": [],
        "history": [],
        "memory": "",
        "email": "",
        "report": None,
        "phase": "upload",
        "stats": {"questions": 0, "score": 0},
    }


def convo_context(s):
    return (
        f"Conversation memory:\n{s.get('memory') or 'None'}\n\n"
        f"Recent conversation:\n"
        f"{json.dumps(s.get('history', []), indent=2)}"
    )


def add_history(s, user, assistant):
    s["history"].extend([
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ])

    if len(s["history"]) < MAX_HISTORY:
        return

    try:
        s["memory"] = llm(
            f"""Update the student's short study memory.

Existing memory:
{s["memory"] or "None"}

Older conversation:
{json.dumps(s["history"][:-4], indent=2)}

Keep only durable study context:
- topics discussed
- concepts the student struggled with
- unresolved questions
- useful learning preferences

Remove greetings and irrelevant details.
Return only short plain text.""",
            0,
            500,
        )
    except Exception:
        log.exception("Memory update failed")

    s["history"] = s["history"][-4:]


# -----------------------------
# Study tutor
# -----------------------------
def classify(message, s):
    try:
        result = llm_json(
            f"""Classify the student's message.

{convo_context(s)}

Student:
{message}

Choose exactly one:
pdf = requires the uploaded PDF
conversation = general study conversation
quiz = asks to start/take a quiz

Return only:
{{"intent":"pdf|conversation|quiz"}}""",
            0,
            250,
        )
        intent = result.get("intent")
        return intent if intent in {"pdf", "conversation", "quiz"} else "conversation"
    except Exception:
        return "conversation"


def pdf_answer(kb, question, s):
    query = llm(
        f"""Rewrite the student's latest message into a precise standalone
search query for the uploaded study document.

{convo_context(s)}

Student:
{question}

Resolve references such as "it", "this", "that", "second one", etc.
Return only the search query.""",
        0,
        250,
    )

    sources = retrieve(kb, query)
    context = "\n\n".join(
        f"[PDF SOURCE | Page {x['page']}]\n{x['text']}" for x in sources
    )

    answer = llm(
        f"""You are StudyMate, a high-quality academic tutor.

{convo_context(s)}

Student:
{question}

Relevant PDF content:
{context}

Rules:
1. Use the PDF as the primary source.
2. Do not invent facts and attribute them to the PDF.
3. If the PDF is insufficient, say that clearly.
4. Explain difficult concepts in simple, exam-friendly language.
5. Give a concise answer first, then explanation when useful.
6. At the end add a "Sources" line listing the PDF page numbers used.
7. Do not mention RAG, embeddings, agents, prompts, routing, or internal code.""",
        0.25,
        1200,
    )

    page_list = sorted({x["page"] for x in sources})
    if page_list and "Sources" not in answer:
        answer += f"\n\n**Sources:** PDF pages {', '.join(map(str, page_list))}"
    return answer


def normal_conversation(message, s):
    return llm(
        f"""You are StudyMate, an intelligent academic study companion.

{convo_context(s)}

Student:
{message}

Respond naturally and helpfully. Explain concepts clearly.
When appropriate, structure answers with headings, bullets, examples,
and exam-ready points.

Do not mention internal application details such as RAG, embeddings,
agents, routing, or prompts.""",
        0.45,
        1000,
    )


# -----------------------------
# Quiz engine
# -----------------------------
def quiz_questions(kb, count, difficulty="Medium"):
    count = max(1, min(int(count), 15))

    # Spread questions across the document.
    indices = np.linspace(0, len(kb["chunks"]) - 1, count, dtype=int)
    selected = [(int(i), kb["chunks"][int(i)]) for i in indices]
    context = "\n\n".join(
        f"[CHUNK {i} | PAGE {c['page']}]\n{c['text']}" for i, c in selected
    )

    return llm_json(
        f"""You are StudyMate's academic quiz setter.

Create exactly {count} short-answer questions from the supplied document.
Difficulty: {difficulty}.
Test understanding rather than copying sentences.
Do not use outside knowledge.
Every question must be clear, answerable from the document, and have one defensible answer.
If a question asks for one example, list 2-3 acceptable examples in reference_answer.

For every question provide:
- question
- reference_answer
- topic
- source_page

Return ONLY valid JSON:
[
  {{
    "question":"...",
    "reference_answer":"...",
    "topic":"...",
    "source_page":1
  }}
]

DOCUMENT:
{context}""",
        0.35,
        4000,
    )


def fmt(x):
    return f"{x:g}"


def half(x):
    """Clamp to 0..MAX_SCORE in half-mark steps (2.5, 3, 3.5 ...)."""
    try:
        return max(0.0, min(float(MAX_SCORE), round(float(x) * 2) / 2))
    except (TypeError, ValueError):
        return 0.0


def evaluate(kb, q, answer):
    evidence = "\n\n".join(
        f"[Page {x['page']}]\n{x['text']}"
        for x in retrieve(kb, f"{q['question']} {answer}", 3)
    )
    result = llm_json(
        f"""You are a fair, experienced teacher marking a student's short answer out of {MAX_SCORE}.

QUESTION:
{q["question"]}

REFERENCE ANSWER (a guide, not the only correct wording):
{q["reference_answer"]}

SOURCE TEXT FROM THE STUDY MATERIAL:
{evidence}

STUDENT ANSWER:
{answer}

Mark like a teacher:
- Judge meaning, not wording. Paraphrases, synonyms, typos and spelling slips are fine.
  Example: "N operator" where the student clearly means IN, and explains IN correctly, is correct.
- If the question asks for one example ("name one", "give an example"), any correct example
  earns full marks, even if it differs from the reference. Check it against the source text
  and your own subject knowledge.
- Do not penalise a correct answer that goes beyond the reference.
- Give partial credit in half-mark steps (0.5).

Marking scale:
5       = fully correct
4 - 4.5 = correct, with a tiny omission or imprecision
3 - 3.5 = mostly correct, one key point missing or vague
2 - 2.5 = partly correct, about half of the idea
0.5 - 1.5 = relevant but mostly wrong, vague, or only a fragment
0       = blank, off-topic, or completely wrong

Return ONLY:
{{"marks": 0, "feedback": "...", "missing_points": ["..."], "ideal_answer": "..."}}

"feedback" is 1-3 friendly sentences to the student: what was right, what was missed.""",
        0,
        1200,
    )

    result["score"] = half(result.get("marks", 0))
    result["topic"] = q.get("topic", "General")
    result.setdefault("feedback", "")
    result.setdefault("missing_points", [])
    return result


def unknown_answer(text):
    return text.lower().strip() in UNKNOWN_PHRASES


def create_report(results):
    report = llm_json(
        f"""Analyze this student's quiz performance.

RESULTS:
{json.dumps(results, indent=2)}

Create a useful study report. Identify:
- overall performance
- strong areas
- weak areas
- repeated mistakes
- improvement advice
- prioritized revision plan

Only identify weaknesses supported by the results.
Stay consistent with the marks: a question scored 4 or more is a strength, scored 2 or less is a weakness.

Return ONLY:
{{
 "summary":"...",
 "strengths":["..."],
 "weaknesses":["..."],
 "mistakes":["..."],
 "improvements":["..."],
 "revision_plan":["..."]
}}""",
        0.2,
        2200,
    )

    report["total"] = sum(r["score"] for r in results)
    report["maximum"] = len(results) * MAX_SCORE
    return report


# -----------------------------
# Email report
# -----------------------------
def send_report(email, report, results):
    if not RESEND_API_KEY:
        return "Report generated. Email is disabled because RESEND_API_KEY is missing."
    if "@" not in email:
        return "Email not sent: invalid email address."

    esc = lambda x: html.escape(str(x))
    items = lambda xs: "".join(f"<li>{esc(x)}</li>" for x in xs)

    per_question = "".join(
        f"""<h3>{esc(r["question"])}</h3>
        <p><b>Score:</b> {fmt(r["score"])}/{MAX_SCORE}
        &nbsp; <b>Topic:</b> {esc(r["topic"])}</p>
        <p>{esc(r["feedback"])}</p>
        <b>Missing points:</b><ul>{items(r.get("missing_points", []))}</ul>
        <hr>"""
        for r in results
    )

    body = f"""<html><body>
    <h1>StudyMate Quiz Report</h1>
    <h2>Final Score: {fmt(report["total"])}/{report["maximum"]}</h2>
    <h2>Overall Performance</h2><p>{esc(report["summary"])}</p>
    <h2>Strong Areas</h2><ul>{items(report["strengths"])}</ul>
    <h2>Needs Improvement</h2><ul>{items(report["weaknesses"])}</ul>
    <h2>Important Mistakes</h2><ul>{items(report["mistakes"])}</ul>
    <h2>How To Improve</h2><ul>{items(report["improvements"])}</ul>
    <h2>Revision Plan</h2><ol>{items(report["revision_plan"])}</ol>
    <h2>Question-by-Question Analysis</h2>{per_question}
    <p>Generated by StudyMate.</p>
    </body></html>"""

    try:
        response = requests.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {RESEND_API_KEY}"},
            json={
                "from": "StudyMate <onboarding@resend.dev>",
                "to": [email],
                "subject": "Your StudyMate Quiz Report",
                "html": body,
            },
            timeout=20,
        )
        if response.status_code >= 300:
            return f"Email failed: {response.text[:300]}"
        return "Your performance report has been emailed."
    except Exception as exc:
        log.exception("Email failed")
        return f"Email failed: {exc}"


# -----------------------------
# Chat / quiz flow
# -----------------------------
def ask(s):
    q = s["quiz"][s["index"]]
    return (
        f"### Question {s['index'] + 1} of {len(s['quiz'])}\n\n"
        f"**{q['question']}**\n\n"
        f"*Topic: {q.get('topic', 'General')}*"
    )


def start_quiz(s, count, difficulty="Medium"):
    s.update(
        quiz=quiz_questions(s["kb"], count, difficulty),
        index=0,
        results=[],
        phase="quiz",
    )
    return ask(s)


def quiz_turn(s, text):
    low = text.lower().strip()

    if low in {"restart", "restart quiz"}:
        s["index"], s["results"] = 0, []
        return ask(s)

    if low in {"repeat", "repeat question"}:
        return ask(s)

    if low in {"stop", "stop quiz", "quit", "end quiz"}:
        s["phase"] = "ready"
        return "Quiz stopped. You can ask another question or start a new quiz."

    q = s["quiz"][s["index"]]

    if unknown_answer(text):
        result = {
            "score": 0,
            "topic": q.get("topic", "Not answered"),
            "feedback": "No answer was provided, so this question receives 0 marks.",
            "missing_points": ["The required answer was not provided."],
            "ideal_answer": q["reference_answer"],
        }
    else:
        result = evaluate(s["kb"], q, text)

    s["results"].append({"question": q["question"], "answer": text, **result})
    s["index"] += 1

    if s["index"] < len(s["quiz"]):
        return (
            f"**Score: {fmt(result['score'])}/{MAX_SCORE}**\n\n"
            f"{result['feedback']}\n\n---\n\n{ask(s)}"
        )

    report = create_report(s["results"])
    s["report"], s["phase"] = report, "ready"

    recipient = s["email"] or REPORT_TO
    email_status = ""
    if recipient:
        email_status = "\n\n" + send_report(recipient, report, s["results"])

    percentage = (
        round(report["total"] / report["maximum"] * 100) if report["maximum"] else 0
    )

    return (
        "## Quiz complete\n\n"
        f"### Score: {fmt(report['total'])}/{report['maximum']} ({percentage}%)\n\n"
        f"**Strong areas:** {', '.join(report['strengths']) or 'None identified'}\n\n"
        f"**Needs improvement:** {', '.join(report['weaknesses']) or 'None identified'}"
        f"{email_status}"
    )


def upload_pdf(paths, s):
    """Index the given PDF paths. Returns (message, session)."""
    if not paths:
        return "Please upload a PDF first.", s

    try:
        kb = build_kb(paths)
        if kb is None:
            return "I couldn't extract readable text from the PDF.", s

        s = new_session()
        s.update(kb=kb, phase="ready")
        return "Ready. Ask a question about your documents, or start a quiz.", s
    except Exception as exc:
        return f"PDF processing failed: {exc}", s


def bot_reply(msg, s):
    s = s or new_session()
    text = (msg.get("text") or "").strip()

    if not text:
        return "Ask me something or add a PDF.", s

    if text.lower().startswith("email:"):
        email = text.split(":", 1)[1].strip()
        if "@" not in email:
            return "Please provide a valid email address.", s
        s["email"] = email
        if s["report"]:
            return send_report(email, s["report"], s["results"]), s
        return f"Got it. I'll send the report to **{email}** when the quiz finishes.", s

    if s["phase"] == "quiz":
        return quiz_turn(s, text), s

    low = text.lower()

    if low.startswith("start quiz") or "start a quiz" in low:
        if not s["kb"]:
            return "Add a PDF first.", s

        match = re.search(r"\d+", text)
        count = max(1, min(int(match.group()) if match else 5, 15))
        difficulty = "Hard" if "hard" in low else ("Easy" if "easy" in low else "Medium")
        return start_quiz(s, count, difficulty), s

    if low in {"help", "menu", "commands"}:
        return (
            "### StudyMate commands\n\n"
            "- **Ask a question** → answers from your PDF\n"
            "- **Start quiz** → creates a quiz\n"
            "- **Start quiz 10 hard** → 10-question hard quiz\n"
            "- **Repeat question** → repeats the current quiz question\n"
            "- **Restart quiz** → restarts the quiz\n"
            "- **Stop quiz** → ends the quiz\n"
            "- **email: you@example.com** → set report recipient\n\n"
            "You can also just talk naturally."
        ), s

    if not s["kb"]:
        reply = normal_conversation(text, s)
    else:
        intent = classify(text, s)
        reply = (
            pdf_answer(s["kb"], text, s)
            if intent == "pdf"
            else normal_conversation(text, s)
        )

    add_history(s, text, reply)
    return reply, s


def health_check():
    missing = configuration_status()
    if missing:
        return f"StudyMate configuration incomplete: missing {', '.join(missing)}"
    return "StudyMate is healthy."


# -----------------------------
# Web server (connects the logic above to index.html)
# -----------------------------
api = FastAPI()
SESSIONS = {}
ROOT = Path(tempfile.gettempdir()) / "studymate"


class Sid(BaseModel):
    sid: str


class Chat(BaseModel):
    sid: str
    text: str


class Quiz(BaseModel):
    sid: str
    count: int = 5
    level: str = "Medium"


class Remove(BaseModel):
    sid: str
    name: str


def sess(sid):
    if sid not in SESSIONS:
        if len(SESSIONS) >= MAX_SESSIONS:  # drop the oldest visitor
            SESSIONS.pop(next(iter(SESSIONS)))
        SESSIONS[sid] = new_session()
    return SESSIONS[sid]


def folder(sid, make=True):
    d = ROOT / re.sub(r"[^\w-]", "", sid)[:40]
    if make:
        d.mkdir(parents=True, exist_ok=True)
    return d


def view(s, reply=""):
    """What the page needs after every action."""
    kb = s["kb"]
    return {
        "reply": reply,
        "files": kb["files"] if kb else [],
        "chunks": len(kb["chunks"]) if kb else 0,
        "phase": s["phase"],
        "index": s["index"],
        "total": len(s["quiz"]),
        "scores": [r["score"] for r in s["results"]],
        "max": MAX_SCORE,
        "missing": configuration_status(),
    }


def run(sid, fn):
    try:
        reply, s = fn(sess(sid))
        SESSIONS[sid] = s
    except Exception as exc:
        log.exception("request failed")
        reply, s = f"Something went wrong: {exc}", sess(sid)
    return view(s, reply)


def restore(sid):
    """If the server forgot a chat but its PDFs are still on disk, index them again."""
    if sid not in SESSIONS and any(folder(sid, False).glob("*.pdf")):
        run(sid, lambda s: rebuild(sid, s))


def rebuild(sid, old, added=()):
    """Re-index every PDF on this visitor's shelf."""
    paths = sorted(str(p) for p in folder(sid).glob("*.pdf"))
    if not paths:
        reply, s = "", new_session()
    else:
        reply, s = upload_pdf(paths, old)
        if s is old:  # failed: drop the new files, keep the old index
            for p in added:
                Path(p).unlink(missing_ok=True)
    s["email"] = old["email"]
    return reply, s


@api.get("/")
def index():
    return FileResponse(Path(__file__).with_name("index.html"))


@api.get("/health")
def health():
    return {"status": health_check()}


@api.get("/api/state")
def state(sid: str):
    restore(sid)
    return view(sess(sid))


@api.post("/api/files")
def add_files(sid: str = Form(...), files: list[UploadFile] = File(...)):
    saved = []
    for f in files:
        name = Path(f.filename or "").name
        if name.lower().endswith(".pdf"):
            path = folder(sid) / name
            with open(path, "wb") as out:
                shutil.copyfileobj(f.file, out)
            saved.append(path)
    return run(sid, lambda s: rebuild(sid, s, saved))


@api.post("/api/remove")
def remove(b: Remove):
    (folder(b.sid) / Path(b.name).name).unlink(missing_ok=True)
    return run(b.sid, lambda s: rebuild(b.sid, s))


@api.post("/api/delete")
def delete(b: Sid):
    SESSIONS.pop(b.sid, None)
    shutil.rmtree(folder(b.sid, False), ignore_errors=True)
    return {"ok": True}


@api.post("/api/chat")
def chat(b: Chat):
    restore(b.sid)
    return run(b.sid, lambda s: bot_reply({"text": b.text}, s))


@api.post("/api/quiz")
def quiz(b: Quiz):
    restore(b.sid)
    level = b.level if b.level in ("Easy", "Medium", "Hard") else "Medium"

    def go(s):
        if not s["kb"]:
            return "Add a PDF first.", s
        return start_quiz(s, b.count, level), s

    return run(b.sid, go)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(api, host="0.0.0.0", port=port)
