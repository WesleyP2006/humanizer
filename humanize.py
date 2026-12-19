"""Humanizer test harness: rewrite AI texts with Qwen, score everything with free detectors.

Run:  .venv/bin/python humanize.py
  data/ai/*.txt     AI-written texts to humanize
  data/human/*.txt  real human writing (pre-2022, ideally yours) - sets the detector threshold
  prompt.txt        the rewrite prompt ({text} is replaced with the input)
Out:  out/*.txt (rewrites), results.csv, summary printed. Every model/detector call is cached in cache.json.
Env:  QWEN_MODEL, DETECTOR_MODEL, SAPLING_API_KEY (optional, free tier)
"""
import csv, hashlib, json, os, re, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
QWEN = os.environ.get("QWEN_MODEL", "qwen3.6:35b-a3b")
DETECTOR = os.environ.get("DETECTOR_MODEL", "EleutherAI/gpt-neo-2.7B")  # Fast-DetectGPT paper default
SAPLING_KEY = os.environ.get("SAPLING_API_KEY")
REWRITE_TEMP = float(os.environ.get("REWRITE_TEMP", "0.9"))
MIN_P = float(os.environ.get("MIN_P", "0.1"))
STEER = os.environ.get("STEER", "")  # e.g. "fakespot": pick each token by that detector (Adversarial Paraphrasing, Cheng et al. 2025)
STEER_K = int(os.environ.get("STEER_K", "8"))  # candidates per step: top-k, also cut by MIN_P
STEER_EVERY = int(os.environ.get("STEER_EVERY", "1"))
STEER_AT = float(os.environ.get("STEER_AT", "0"))  # only steer while the text so far scores above this (log-odds AI); else model's top token  # tuned model only: drops junk tail words ("shpocalypse") at high temps  # sampling temperature for rewrites
JUDGE1 = os.environ.get("JUDGE1_MODEL", "qwen3.6:35b-a3b")  # fixed, so prompted and tuned runs get the same judge
TUNED_BASE = "mlx-community/Qwen3-8B-4bit"
# The fine-tuned model was trained on exactly this instruction (make_pairs.INSTRUCTION) instead of prompt.txt.
# QWEN_MODEL=raw:humanizer -> jialinyyzz/humanizer 12B (models/humanizer12b), prompt must match byte for byte.
_PF = ROOT / "models/humanizer12b/prompt_format.json"
RAW_PROMPT = (json.loads(_PF.read_text())["instr"] + "\n\n{text}" + json.loads(_PF.read_text())["sep"]) if _PF.exists() else ""
TUNED_INSTRUCTION = "Rewrite this so it reads like a real person wrote it. Keep every point.\n\n{text}"
JUDGE2 = os.environ.get("JUDGE2_MODEL", "gemma3:12b")  # a non-Qwen judge, since Qwen grading itself is biased
CACHE = ROOT / "cache.json"
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

JUDGE = """Compare ORIGINAL and REWRITE. Reply with JSON only:
{"same_meaning": true or false (does REWRITE keep every claim of ORIGINAL and add none?),
 "readability": 1-5 (5 = reads naturally, like a fluent person wrote it; 1 = awkward or broken)}

ORIGINAL:
<<A>>

REWRITE:
<<B>>"""


# Meaning v2 (phase 2). The old yes/no JUDGE rejected 70-90% of *real human* texts as rewrites of their own AI
# versions, so it fails human-sounding output. Instead: list the original's claims, check each one in the rewrite.
CLAIMS = """List the distinct points in TEXT: each claim, argument, reason and example, as short plain sentences.
Use 4 to 12 items; merge minor details into the point they support. Reply with JSON only: {"claims": ["...", "..."]}

TEXT:
<<A>>"""
CHECK = """Below are the points of an ORIGINAL text, and a REWRITE of it.
For each point, is it present in the REWRITE? Count it present if the rewrite states it, paraphrases it, or clearly
implies it, even in casual, shorter or differently ordered wording. Count it missing only if the idea is gone.
Then say whether the REWRITE states anything that contradicts the ORIGINAL.
Reply with JSON only: {"present": [true or false for each point, in order], "contradiction": true or false}

POINTS:
<<P>>

REWRITE:
<<B>>"""
# Readability v2: rated alone (not against the AI original), and compared with real human texts rated the same way.
READ = """Rate this text. Reply with JSON only:
{"readability": 1-5 (5 = clear, fluent writing that is easy to follow; 3 = understandable but clumsy or rambling; 1 = hard to follow or broken)}

TEXT:
<<A>>"""
BROKEN = """Read this text sentence by sentence. Count the sentences that are garbled: they make no sense, contain made-up words or words in another language, or break off mid-thought. Ordinary typos, slang, casual or clumsy grammar do NOT count.
Reply with JSON only: {"garbled": <number>}

TEXT:
<<A>>"""
MEANING_MIN = 0.9  # accepts 95% of known-faithful human/AI pairs, 2% of mismatched texts (checks/meaning_calib.py)


def claims_kept(orig, new, model=None):
    """-> (share of the original's points present in the rewrite, contradiction?)"""
    model = model or JUDGE2
    cl = cached("claims:" + model, orig, lambda t: json.loads(qwen(CLAIMS.replace("<<A>>", t), 0, "json", model)))
    pts = [c for c in cl.get("claims", []) if isinstance(c, str)][:12]
    if not pts:
        return 0.0, True
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(pts, 1))
    j = cached("check:" + model, numbered + "\0" + new, lambda _: json.loads(
        qwen(CHECK.replace("<<P>>", numbered).replace("<<B>>", new), 0, "json", model)))
    pres = [bool(x) for x in j.get("present", [])][:len(pts)]
    return sum(pres) / len(pts), bool(j.get("contradiction"))


def readability(text, model=None):
    model = model or JUDGE2
    return num(cached("read:" + model, text, lambda t: json.loads(qwen(READ.replace("<<A>>", t), 0, "json", model))).get("readability"))


def garbled(text, model=None):
    model = model or JUDGE2
    return num(cached("garbled:" + model, text, lambda t: json.loads(qwen(BROKEN.replace("<<A>>", t), 0, "json", model))).get("garbled"))


def cached(kind, text, fn):
    key = kind + ":" + hashlib.sha256(text.encode()).hexdigest()
    if key not in cache:
        cache[key] = fn(text)
        CACHE.write_text(json.dumps(cache))
    return cache[key]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def make_prompt(template, text):
    n = len(text.split())
    return (template.replace("{words}", str(n)).replace("{lo}", str(round(n * 0.9)))
            .replace("{hi}", str(round(n * 1.1))).replace("{text}", text))


FOREIGN = re.compile(r"[^\x00-\u024f\u2000-\u206f\u20ac\u2122]")  # anything outside Latin + punctuation (e.g. stray Chinese)
GARBLED_MAX = 1  # report only, not a gate: the judge also flags 38% of real human texts (checks/garbled_calib.py)


def rewrite(template, text, tries=3, check=False):
    """Retry when the rewrite is >15% off length, has non-Latin characters, or (check=True) garbled sentences.
    Keeps the best try: clean first, then closest length. check=True needs the judge in RAM too (fine for the 8B tuned model)."""
    n = len(text.split())
    best = None
    for _ in range(tries):
        out = qwen(make_prompt(template, text), REWRITE_TEMP)
        off = abs(len(out.split()) - n) / n
        bad = bool(FOREIGN.search(out)) or (check and garbled(out) > GARBLED_MAX)
        if best is None or (bad, off) < best[0]:
            best = ((bad, off), out)
        if not bad and off <= 0.15:
            break
    return best[1]


def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


_mlx = None
def mlx_gen(prompt, temperature, adapter):
    """Fine-tuned Qwen3-8B + LoRA adapter via mlx-lm, chat template with thinking off (as in training)."""
    global _mlx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    if _mlx is None:
        _mlx = load(TUNED_BASE, adapter_path=str(ROOT / adapter))
    model, tok = _mlx
    p = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                enable_thinking=False, tokenize=False)
    if STEER:
        return steer_gen(model, tok, p, len(prompt.split("\n\n", 1)[-1].split())).strip()
    return generate(model, tok, p, max_tokens=2048, sampler=make_sampler(temp=temperature, top_p=0.95, min_p=MIN_P)).strip()


def steer_gen(model, tok, prompt, target, max_tokens=2048):
    """Detector-guided decoding: among the model's top STEER_K tokens (each >= MIN_P x the top prob, so no junk words),
    take the one whose text-so-far the STEER detector rates least AI-like. Deterministic; temperature unused."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_logits_processors
    rp = make_logits_processors(repetition_penalty=1.15, repetition_context_size=64)[0]  # pure detector steering loops ("More. More.")
    cache = make_prompt_cache(model)
    eos = set(tok.eos_token_ids)
    logits = model(mx.array(tok.encode(prompt, add_special_tokens=False))[None], cache=cache)[:, -1, :]
    out = []
    for _ in range(max_tokens):
        if out:
            logits = rp(mx.array(out), logits)
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)[0]
        top = mx.argsort(-probs)[:STEER_K]
        ids, ps = top.tolist(), probs[top].tolist()
        words = len(tok.decode(out).split()) if out else 0
        ends = tok.decode(out[-2:]).rstrip().endswith((".", "!", "?", '"')) if out else False
        # stop near the original length: EOS once it is a candidate past 90%, any sentence end past 110%, hard cap 130%
        if (ids[0] in eos and words >= 0.85 * target) or words >= 1.3 * target or (ends and words >= 1.1 * target) or (
                words >= 0.9 * target and any(t in eos and q >= MIN_P * ps[0] for t, q in zip(ids, ps))):
            break
        cands = [t for t, q in zip(ids, ps) if q >= MIN_P * ps[0] and t not in eos] or [ids[1]]  # no early stop
        if len(cands) > 1 and len(out) % STEER_EVERY == 0:  # check every Nth token; ~1500 chars = the part being written
            now = clf_logits(STEER, [tok.decode(out)[-1500:] or " "])[0] if out else 99
            if now > STEER_AT:
                scores = clf_logits(STEER, [tok.decode(out + [c])[-1500:] for c in cands])
                cands = [cands[min(range(len(cands)), key=scores.__getitem__)]]
        out.append(cands[0])
        logits = model(mx.array([[cands[0]]]), cache=cache)[:, -1, :]
    return tok.decode(out)


def free_mlx():
    global _mlx
    if _mlx is not None:
        import mlx.core as mx
        _mlx = None
        mx.clear_cache()


def qwen(prompt, temperature, fmt=None, model=None):
    model = model or QWEN
    if model.startswith("mlx:"):  # e.g. QWEN_MODEL=mlx:adapters_best
        return mlx_gen(prompt, temperature, model[4:])
    if model.startswith("raw:"):  # jialinyyzz/humanizer: text completion, exact prompt and sampling from its USAGE.md
        body = {"model": model[4:], "prompt": prompt, "raw": True, "stream": False,
                "options": {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0, "repeat_penalty": 1.0,
                            "num_ctx": 8192, "num_predict": 2048}}
        return post("http://localhost:11434/api/generate", body)["response"].strip()
    body = {"model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192}}
    if model.startswith("qwen"):
        body["think"] = False  # only thinking models accept this flag
    if fmt:
        body["format"] = fmt
    return post("http://localhost:11434/api/generate", body)["response"].strip()


_det = None
def fast_detect(text):
    """Fast-DetectGPT analytical criterion (Bao et al. 2024). ~0 = human-like, higher = more AI-like."""
    global _det
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if _det is None:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _det = (AutoTokenizer.from_pretrained(DETECTOR),
                AutoModelForCausalLM.from_pretrained(DETECTOR, dtype=torch.float32).to(dev).eval(), dev)
    tok, model, dev = _det
    ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(dev)
    with torch.no_grad():
        logits = model(ids).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1)
    p = lp.exp()
    ll = lp.gather(-1, ids[0, 1:, None]).squeeze(-1)
    mean = (p * lp).sum(-1)
    var = (p * lp.square()).sum(-1) - mean.square()
    return ((ll.sum() - mean.sum()) / var.sum().sqrt()).item()


# Trained classifiers, the same kind of detector as ZeroGPT/GPTZero/Pangram.
# Returns log-odds of AI (not P(AI)): vanguard's P(AI) saturates at 1.0000 for both student essays and AI text,
# and its 0.5 cutoff flags every PERSUADE essay, so we calibrate a threshold on human texts like Fast-DetectGPT.
CLASSIFIERS = {"vanguard": "ShantanuT01/vanguard-ai-text-detector",  # ModernBERT-large, PAN 2026 2nd-place system
               "fakespot": "fakespot-ai/roberta-base-ai-text-detection-v1"}
_clf = {}
def clf_logit(name, text):
    return clf_logits(name, [text])[0]


def clf_logits(name, texts):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if name not in _clf:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m = AutoModelForSequenceClassification.from_pretrained(CLASSIFIERS[name]).to(dev).eval()
        _clf[name] = (AutoTokenizer.from_pretrained(CLASSIFIERS[name]), m, dev,
                      min(m.config.max_position_embeddings - 2, 1024))
    tok, model, dev, n = _clf[name]
    enc = tok(texts, return_tensors="pt", truncation=True, max_length=n, padding=True).to(dev)
    with torch.no_grad():
        lg = model(**enc).logits.float()
    # vanguard: one sigmoid logit; fakespot: softmax over [Human, AI]
    return (lg[:, 0] if lg.shape[1] == 1 else lg[:, 1] - lg[:, 0]).tolist()


def sapling(text):
    return post("https://api.sapling.ai/api/v1/aidetect", {"key": SAPLING_KEY, "text": text}, 60)["score"]


def main():
    # --holdout: score the untouched test set (use once, at the end). Default: the tune set.
    # --holdout2: fresh AI essays (step 13); humans reuse data/human_holdout (they only show the false-alarm rate)
    sfx = "_holdout2" if "--holdout2" in sys.argv else "_holdout" if "--holdout" in sys.argv else ""
    tuned = QWEN.startswith("mlx:")
    prompt = TUNED_INSTRUCTION if tuned else RAW_PROMPT if QWEN.startswith("raw:") else (ROOT / "prompt.txt").read_text()
    ai = sorted((ROOT / f"data/ai{sfx}").glob("*.txt"))
    human = sorted((ROOT / f"data/human{sfx.rstrip('2')}").glob("*.txt"))
    if not ai:
        sys.exit(f"Put AI-written texts in data/ai{sfx}/*.txt")
    t_sfx = "" if REWRITE_TEMP == 0.9 else f"t{REWRITE_TEMP}"  # default keeps old cache keys
    tag = hashlib.sha256((QWEN + "retry3" + prompt + t_sfx + (f"clean4minp{MIN_P}" if tuned else "") + (f"steer{STEER}{STEER_K}len85" if STEER else "")).encode()).hexdigest()[:12]  # new prompt or model = fresh rewrites
    # keep prompted results; each tuned model/temperature writes beside them (v1 = results_tuned.csv)
    name = "_" + QWEN[4:] if QWEN.startswith("raw:") else "" if not tuned else "_tuned" if QWEN == "mlx:adapters_best" else "_" + QWEN[4:]
    sfx_out = sfx + name + (("_" + t_sfx) if t_sfx else "") + (f"_steer{STEER}" if STEER else "")
    out = ROOT / f"out{sfx_out}"
    out.mkdir(exist_ok=True)

    # Step 1: everything that needs Qwen, so it can be unloaded before the detector loads (32GB RAM).
    rows = []
    for i, f in enumerate(ai, 1):
        print(f"[{i}/{len(ai)}] rewriting {f.name}", flush=True)
        orig = f.read_text().strip()
        new = cached("rewrite:" + tag, orig, lambda t: rewrite(prompt, t, 1 if STEER else 4 if tuned else 3))
        (out / f.name).write_text(new)
        rows += [{"file": f.name, "kind": "ai", "text": orig},
                 {"file": f.name, "kind": "humanized", "text": new, "orig": orig}]
    rows += [{"file": f.name, "kind": "human", "text": f.read_text().strip()} for f in human]
    free_mlx()
    if QWEN.startswith("raw:"):
        post("http://localhost:11434/api/generate", {"model": QWEN[4:], "keep_alive": 0})
    # All rewrites done before judging, so the rewriter and judge are never in RAM together.
    # Meaning v2 = claim coverage; readability v2 = rated alone and compared with real human texts (phase 2).
    print(f"judging with {JUDGE2}", flush=True)
    for r in rows:
        if r["kind"] == "humanized":
            kept, contra = claims_kept(r["orig"], r["text"])
            r["claims_kept"], r["contradiction"] = round(kept, 2), contra
            r["same_meaning"] = kept >= MEANING_MIN and not contra
            a, b = len(r["orig"].split()), len(r["text"].split())
            r["length_ok"] = abs(b - a) / a <= 0.2
        if r["kind"] in ("humanized", "human"):
            r["readability"] = readability(r["text"])
            r["coherent"] = garbled(r["text"]) <= GARBLED_MAX
    post("http://localhost:11434/api/generate", {"model": JUDGE2, "keep_alive": 0})

    # Step 2: detectors.
    print("scoring with Fast-DetectGPT + " + " + ".join(CLASSIFIERS) + (" + Sapling" if SAPLING_KEY else ""), flush=True)
    for r in rows:
        r["fastdetect"] = round(cached("fd:" + DETECTOR, r["text"], fast_detect), 3)
        for name in CLASSIFIERS:
            r[name] = round(cached("clfz:" + name, r["text"], lambda t: clf_logit(name, t)), 3)
        if SAPLING_KEY:
            r["sapling"] = round(cached("sapling", r["text"], sapling), 3)

    # Threshold per detector = flags 5% of real human texts (standard 5% false-positive rate).
    dets = ["fastdetect"] + [c for c in CLASSIFIERS if c != STEER]  # never grade with the steering detector
    thrs = {}
    for d in dets:
        hs = sorted(r[d] for r in rows if r["kind"] == "human")
        if len(hs) < 5:
            sys.exit(f"Need 5+ human texts in data/human{sfx} to calibrate thresholds")
        thrs[d] = hs[int(0.95 * (len(hs) - 1))]
    note = f"calibrated on {len(hs)} human texts, 5% FPR each"
    for r in rows:
        for d in dets:
            r["pass_" + d] = r[d] <= thrs[d]
        r["passed"] = all(r["pass_" + d] for d in dets)  # must fool every detector
        r["words"] = len(r["text"].split())
        if r["kind"] == "humanized":  # the real target: fools the detector AND keeps meaning AND length
            r["full_pass"] = r["passed"] and r["same_meaning"] and r["length_ok"]

    cols = ["file", "kind", "words", "fastdetect", *CLASSIFIERS, "passed", *("pass_" + d for d in dets), "sapling", "same_meaning", "claims_kept",
            "contradiction", "readability", "coherent", "length_ok", "full_pass"]
    with open(ROOT / f"results{sfx_out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("\nthresholds: " + "  ".join(f"{d} {t:.3f}" for d, t in thrs.items()) + f"  ({note})")
    for kind in ("ai", "humanized", "human"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        line = (f"{kind:10} n={len(rs):3}  pass all {sum(r['passed'] for r in rs) / len(rs):5.0%}  ("
                + "  ".join(f"{d} {sum(r['pass_' + d] for r in rs) / len(rs):.0%}" for d in dets) + ")")
        if SAPLING_KEY:
            line += f"  sapling avg AI-prob {sum(r['sapling'] for r in rs) / len(rs):.2f}"
        if kind == "humanized":
            line += (f"  same meaning {sum(r['same_meaning'] for r in rs) / len(rs):.0%}"
                     f"  readability {sum(r['readability'] for r in rs) / len(rs):.2f}/5"
                     f" (real humans {sum(r['readability'] for r in rows if r['kind'] == 'human') / max(1, sum(r['kind'] == 'human' for r in rows)):.2f}; target: >= humans)"
                     f"  coherent {sum(r['coherent'] for r in rs) / len(rs):.0%} (humans {sum(r['coherent'] for r in rows if r['kind'] == 'human') / max(1, sum(r['kind'] == 'human' for r in rows)):.0%})"
                     f"  length ok {sum(r['length_ok'] for r in rs) / len(rs):.0%}"
                     f"\n{'':10} FULL PASS {sum(r['full_pass'] for r in rs) / len(rs):.0%}"
                     f" ({sum(r['full_pass'] for r in rs)}/{len(rs)})  <- target 90%")
        print(line)
    srcs = {}
    for r in rows:
        if r["kind"] == "human":
            srcs.setdefault(r["file"].split("_")[0], []).append(r["passed"])
    if len(srcs) > 1:
        print("  human by source: " + "  ".join(f"{s} {sum(v) / len(v):.0%} (n={len(v)})" for s, v in sorted(srcs.items())))
    print(f"details: results{sfx_out}.csv   rewrites: out{sfx_out}/")


if __name__ == "__main__":
    main()
