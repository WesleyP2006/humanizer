"""Local chat-style web app: paste text, get an AI check, a humanized rewrite, and word swaps tested to lower the score.
Run:  .venv/bin/python app.py   then open http://127.0.0.1:8765
Rewriter: jialinyyzz/humanizer 12B (Apache-2.0) via Ollama raw mode, exact prompt from its prompt_format.json.
Each rewrite is scored by the 3 local detectors; up to TRIES fresh samples until one passes (one at a time,
because the 12B (~14GB) and detectors (~11GB) are swapped in and out of 32GB RAM).
Chats are JSON files in chats/ on this Mac.
"""
import gc, json, re, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import humanize as h
import swaps as sw

ROOT = Path(__file__).parent
CHATS = ROOT / "chats"
CHATS.mkdir(exist_ok=True)
MAX_WORDS = 3000
MODEL = "raw:humanizer"
TRIES = 3
ID = re.compile(r"^[0-9a-f]{32}$")
JOB = threading.Lock()  # one model job at a time; page loads and chat lists stay responsive
NUM = re.compile(r"\d[\d,.]*\d|\d")


def free_detector():
    """The 12B and Fast-DetectGPT don't both fit in 32GB, so drop the detector before rewriting."""
    if h._det is not None:
        import torch
        h._det = None
        gc.collect()
        torch.mps.empty_cache()


def free_qwen():
    h.post("http://localhost:11434/api/generate", {"model": MODEL[4:], "keep_alive": 0})


def check(text):
    free_qwen()
    s = sw.summary(sw.scores([text])[0])
    return {"scores": s["scores"], "thresholds": sw.THR, "human": s["human"], "passes": s["passes"], "ai": s["ai"]}


def numbers(src, out):
    norm = lambda t: {n.replace(",", "").rstrip(".") for n in NUM.findall(t)}
    a, b = norm(src), norm(out)
    return {"total": len(a), "missing": sorted(a - b)}


def humanize(text):
    """Rewrite, score, and resample (up to TRIES) until all 3 detectors pass; else return the closest try."""
    best = None
    for i in range(1, TRIES + 1):
        free_detector()
        new = h.qwen(h.make_prompt(h.RAW_PROMPT, text), 1.0, model=MODEL)
        sc = check(new)
        worst = max((sc["scores"][d] - sw.THR[d]) / sw.SD[d] for d in sw.DETS)  # how far over the strictest cutoff
        if best is None or worst < best[0]:
            best = (worst, {"text": new, "tries": i, **sc})
        if sc["human"]:
            break
    return {**best[1], "ran": i}


# ---------- chats ----------
def load(cid):
    if not isinstance(cid, str) or not ID.match(cid) or not (CHATS / f"{cid}.json").exists():
        raise LookupError("Chat not found.")
    return json.loads((CHATS / f"{cid}.json").read_text())


def save(c):
    c["updated"] = time.time()
    tmp = CHATS / f"{c['id']}.tmp"
    tmp.write_text(json.dumps(c))
    tmp.replace(CHATS / f"{c['id']}.json")  # atomic, so a crash can't leave half a chat
    return c


def tag(c):
    last = next((m for m in reversed(c["messages"]) if m["role"] != "user"), None)
    return None if not last else "HUMAN" if last["human"] else f"AI {last['ai']}%"


def last_user(c):
    return next(m for m in reversed(c["messages"]) if m["role"] == "user")


def result_msg(c, i):
    if not isinstance(i, int) or not 0 <= i < len(c["messages"]) or c["messages"][i]["role"] != "result":
        raise ValueError("Bad message.")
    return c["messages"][i]


def set_score(m, text, cur):
    m.update(text=text, scores=cur["scores"], human=cur["human"], passes=cur["passes"], ai=cur["ai"])


def a_check(b):
    text = valid_text(b.get("text"))
    c = load(b["chat_id"]) if b.get("chat_id") else {"id": uuid.uuid4().hex, "title": " ".join(text.split()[:7]),
                                                        "created": time.time(), "messages": []}
    c["messages"].append({"role": "user", "text": text, "mode": "check" if b.get("mode") == "check" else "humanize"})
    c["messages"].append({"role": "check", **check(text)})
    return save(c)


def a_humanize(b):
    c = load(b.get("chat_id"))
    src = last_user(c)["text"]
    r = humanize(src)
    c["messages"].append({"role": "result", "kind": "humanized", **r, "ai_start": r["ai"], "applied": [],
                          "numbers": numbers(src, r["text"]), "swaps": None})
    return save(c)


def a_edit(b):
    c = load(b.get("chat_id"))
    src = last_user(c)["text"]
    sc = check(src)
    c["messages"].append({"role": "result", "kind": "edited", "text": src, "tries": 0, **sc, "ai_start": sc["ai"],
                          "applied": [], "numbers": numbers(src, src), "swaps": None})
    return save(c)


def a_swaps(b):
    c = load(b.get("chat_id"))
    m = result_msg(c, b.get("msg"))
    cur, items = sw.suggest(m["text"])
    set_score(m, m["text"], cur)
    m["swaps"] = items
    return save(c)


def a_apply(b):
    c = load(b.get("chat_id"))
    m = result_msg(c, b.get("msg"))
    k, ci = b.get("item"), b.get("choice")
    if not isinstance(k, int) or not 0 <= k < len(m["swaps"] or []) or not isinstance(ci, int) \
            or not 0 <= ci < len(m["swaps"][k]["choices"]):
        raise ValueError("Bad swap.")
    it = m["swaps"][k]
    choice = it["choices"][ci]["text"]
    text, cur, items = sw.apply(m["text"], m["swaps"], k, choice)  # re-verifies; raises if it no longer helps
    m["applied"].append({"from": it["orig"], "to": choice})
    set_score(m, text, cur)
    m["swaps"] = items
    m["numbers"] = numbers(last_user(c)["text"], text)
    return save(c)


def a_apply_all(b):
    c = load(b.get("chat_id"))
    m = result_msg(c, b.get("msg"))
    before = m["text"]
    text, cur, items = sw.apply_all(m["text"], m["swaps"] or [])
    n = sum(1 for x in __import__("difflib").SequenceMatcher(None, before.split(), text.split()).get_opcodes() if x[0] != "equal")
    m["applied"] += [{"from": "", "to": ""}] * n
    set_score(m, text, cur)
    m["swaps"] = items
    m["numbers"] = numbers(last_user(c)["text"], text)
    return save(c)


def a_keep(b):
    c = load(b.get("chat_id"))
    m = result_msg(c, b.get("msg"))
    k = b.get("item")
    if not isinstance(k, int) or not 0 <= k < len(m["swaps"] or []):
        raise ValueError("Bad swap.")
    m["swaps"].pop(k)
    return save(c)


def valid_text(t):
    t = (t or "").strip() if isinstance(t, str) else ""
    if not t:
        raise ValueError("Paste some text first.")
    if len(t.split()) > MAX_WORDS:
        raise ValueError(f"Too long. Max {MAX_WORDS} words.")
    return t


ACTIONS = {"/api/check": a_check, "/api/humanize": a_humanize, "/api/edit": a_edit, "/api/swaps": a_swaps,
           "/api/apply": a_apply, "/api/apply_all": a_apply_all, "/api/keep": a_keep}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/chats":
            cs = [json.loads(p.read_text()) for p in CHATS.glob("*.json")]
            return self.reply(200, [{"id": c["id"], "title": c["title"], "updated": c["updated"], "tag": tag(c)}
                                    for c in sorted(cs, key=lambda c: -c["updated"])])
        if u.path == "/api/chat":
            try:
                return self.reply(200, load(parse_qs(u.query).get("id", [""])[0]))
            except LookupError as e:
                return self.reply(404, {"error": str(e)})
        if u.path == "/":
            return self.reply(200, (ROOT / "ui.html").read_bytes(), "text/html; charset=utf-8")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        action = ACTIONS.get(self.path)
        if not action:
            return self.reply(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            assert isinstance(body, dict)
        except (ValueError, AssertionError):
            return self.reply(400, {"error": "bad request"})
        if not JOB.acquire(blocking=False):
            return self.reply(409, {"error": "Still working on the last request. Try again when it finishes."})
        try:
            self.reply(200, action(body))
        except LookupError as e:
            self.reply(404, {"error": str(e)})
        except ValueError as e:  # bad input, or a swap that stopped helping
            self.reply(409 if "swap" in str(e) or "changed" in str(e) else 400, {"error": str(e)})
        except Exception as e:  # show model/Ollama errors in the page instead of a dead request
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            JOB.release()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Humanizer running at http://127.0.0.1:8765  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
