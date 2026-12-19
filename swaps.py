"""Word swaps that are proven to lower the AI score.

Candidates come from a fixed list of words and sentence openers that AI text overuses, each with plain drop-in
replacements. An option is only offered if the whole text, with that one swap applied, scores better on the
3 local detectors (see improves()). After every applied swap the remaining options are re-verified against the
new text, so each accepted swap strictly lowers the score: the user can't go round in circles.
"""
import csv, json, math, re
from pathlib import Path
import humanize as h

ROOT = Path(__file__).parent
DETS = ["fastdetect", "vanguard", "fakespot"]
EPS = 0.05      # min drop in mean z to count as an improvement (skips tiny, pointless "wins")
MAX_ITEMS = 12  # words checked per text: each option costs one full detector pass

# word -> drop-in replacements with the same part of speech and inflection
WORDS = {
    "delve": ["dig", "look"], "delves": ["digs", "looks"], "delving": ["digging", "looking"],
    "foster": ["build", "encourage"], "fosters": ["builds", "encourages"], "fostered": ["led to", "encouraged"],
    "fostering": ["building", "encouraging"], "pivotal": ["key", "big", "major"], "crucial": ["key", "important", "big"],
    "vital": ["key", "important"], "profound": ["deep", "big", "real"], "profoundly": ["deeply", "really"],
    "utilize": ["use"], "utilizes": ["uses"], "utilized": ["used"], "utilizing": ["using"], "leveraging": ["using"],
    "facilitate": ["help", "ease"], "facilitates": ["helps", "eases"], "facilitated": ["helped", "eased"],
    "enhance": ["improve", "boost"], "enhances": ["improves", "boosts"], "enhanced": ["improved", "boosted"],
    "enhancing": ["improving", "boosting"], "showcase": ["show"], "showcases": ["shows"], "showcased": ["showed"],
    "showcasing": ["showing"], "underscore": ["show", "stress"], "underscores": ["shows", "stresses"],
    "underscored": ["showed", "stressed"], "underscoring": ["showing", "stressing"], "realm": ["world", "area"],
    "landscape": ["scene", "world"], "tapestry": ["mix"], "testament": ["proof", "sign"],
    "intricate": ["complex", "detailed"], "nuanced": ["subtle", "careful"], "multifaceted": ["complex"],
    "comprehensive": ["full", "thorough"], "robust": ["strong", "solid"], "seamless": ["smooth"],
    "seamlessly": ["smoothly"], "meticulous": ["careful"], "meticulously": ["carefully"], "paramount": ["key"],
    "commendable": ["good", "admirable"], "noteworthy": ["notable"], "significant": ["big", "real", "major"],
    "significantly": ["greatly", "a lot"], "substantial": ["large", "big", "real"], "substantially": ["greatly"],
    "fundamentally": ["deeply", "completely"], "unprecedented": ["new", "never-before-seen"],
    "transformative": ["huge", "game-changing"], "innovative": ["new", "fresh"], "navigate": ["handle", "get through"],
    "navigating": ["handling", "getting through"], "navigates": ["handles"], "embark": ["start", "set out"],
    "embarked": ["started", "set out"], "embarking": ["starting"], "endeavor": ["effort", "attempt"],
    "endeavors": ["efforts", "attempts"], "plethora": ["lot", "ton"], "vibrant": ["lively", "busy"],
    "bustling": ["busy", "crowded"], "cultivate": ["build", "grow"], "cultivating": ["building", "growing"],
    "bolster": ["boost", "back up"], "bolsters": ["boosts"], "bolstered": ["boosted"], "harness": ["use"],
    "harnessing": ["using"], "elevate": ["raise", "lift"], "elevates": ["raises", "lifts"],
    "streamline": ["simplify"], "streamlined": ["simpler", "simplified"], "resonate": ["connect", "land"],
    "resonates": ["connects", "lands"], "pertinent": ["relevant"], "imperative": ["essential", "urgent"],
    "newfound": ["new"], "ever-evolving": ["changing"], "ever-changing": ["changing", "shifting"],
    "arguably": ["maybe", "probably"], "inherently": ["naturally", "by nature"], "integral": ["key", "central"],
    "invaluable": ["very useful", "priceless"], "encompass": ["cover", "include"], "encompasses": ["covers", "includes"],
    "garner": ["get", "win"], "garnered": ["got", "won"], "commence": ["start", "begin"],
    "commenced": ["started", "began"], "pinnacle": ["peak", "top"], "cornerstone": ["base", "core"],
    "accelerating": ["speeding up"], "accessible": ["affordable", "easy to get"], "myriad": ["many"],
    "ensuring": ["making sure"], "ensure": ["make sure"], "ensures": ["makes sure"],
}
# sentence openers ("Moreover, ...") -> replacements; "" drops the opener
OPENERS = {
    "moreover": ["Also,", "Plus,", ""], "furthermore": ["Also,", "Plus,", ""], "additionally": ["Also,", "Plus,", ""],
    "in addition": ["Also,", "Plus,", ""], "consequently": ["So", "As a result,"], "thus": ["So"], "hence": ["So"],
    "nevertheless": ["Still,", "Even so,"], "nonetheless": ["Still,", "Even so,"], "however": ["But", "Still,"],
    "notably": [""], "importantly": [""], "ultimately": ["In the end,", ""], "overall": ["All in all,", ""],
    "indeed": ["In fact,", ""], "in conclusion": ["So", "All in all,", "In the end,"],
    "in essence": ["Basically,", ""], "essentially": ["Basically,", ""],
}
_WORD_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, WORDS), key=len, reverse=True)) + r")\b", re.I)
_OPEN_RE = re.compile(r"(?:^|(?<=[.!?]\s)|(?<=\n))(" + "|".join(sorted(map(re.escape, OPENERS), key=len, reverse=True))
                      + r"),\s+", re.I | re.M)


def _calib():
    if not (ROOT / "results.csv").exists():  # public copy: cutoffs shipped in calib.json
        c = json.loads((ROOT / "calib.json").read_text())
        return c["thresholds"], c["sd"]
    rows = [r for r in csv.DictReader(open(ROOT / "results.csv")) if r["kind"] == "human"]
    thr, sd = {}, {}
    for d in DETS:
        v = sorted(float(r[d]) for r in rows)
        thr[d] = v[int(0.95 * (len(v) - 1))]
        m = sum(v) / len(v)
        sd[d] = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5
    return thr, sd
THR, SD = _calib()


def fd_batch(texts, bs=4):
    """Fast-DetectGPT for several texts at once; same math as h.fast_detect, padded positions masked out."""
    import torch
    if h._det is None:
        h.fast_detect("warm up.")
    tok, model, dev = h._det
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", truncation=True, max_length=1024, padding=True).to(dev)
        with torch.no_grad():
            lp = torch.log_softmax(model(**enc).logits[:, :-1].float(), -1)
        p, tgt, m = lp.exp(), enc.input_ids[:, 1:], enc.attention_mask[:, 1:].float()
        ll = lp.gather(-1, tgt[..., None]).squeeze(-1)
        mean = (p * lp).sum(-1)
        var = (p * lp.square()).sum(-1) - mean.square()
        out += (((ll - mean) * m).sum(1) / (var * m).sum(1).sqrt()).tolist()
        del lp, p
    return out


def scores(texts):
    """Raw detector scores for each text: [{fastdetect, vanguard, fakespot}]."""
    fd = fd_batch(texts)
    cl = {n: [x for i in range(0, len(texts), 8) for x in h.clf_logits(n, texts[i:i + 8])] for n in h.CLASSIFIERS}
    return [{"fastdetect": fd[i], **{n: cl[n][i] for n in cl}} for i in range(len(texts))]


def summary(s):
    """z = how far over each cutoff, in human-text standard deviations; ai = a 0-100 meter from the mean z."""
    z = {d: (s[d] - THR[d]) / SD[d] for d in DETS}
    mz = sum(z.values()) / len(z)
    return {"scores": s, "z": z, "mean_z": mz, "passes": sum(s[d] <= THR[d] for d in DETS),
            "human": all(s[d] <= THR[d] for d in DETS), "ai": round(100 / (1 + math.exp(-2 * mz)))}


def improves(new, cur):
    """A swap counts only if: overall AI score drops, the worst detector doesn't get worse, no pass turns into a fail."""
    return (new["mean_z"] < cur["mean_z"] - EPS and max(new["z"].values()) <= max(cur["z"].values()) + 1e-6
            and all(new["scores"][d] <= THR[d] for d in DETS if cur["scores"][d] <= THR[d]))


def _match_case(orig, rep):
    return rep[:1].upper() + rep[1:] if rep and orig[:1].isupper() else rep


STOP = set("""about above after again against along also although always among another around because been before
being below between both could does doing down during each either else even ever every from further have having here
into itself just less made make many might more most much must never only other over same should since some still such
than that their them then there these they thing things this those though through under until upon very what when where
whether which while whom whose will with within without would your yours""".split())
_mlm = None


def _nltk():
    """Fetch the small nltk data files on first use (WordNet, POS tagger, tokenizer)."""
    import nltk
    for path, name in [("corpora/wordnet", "wordnet"), ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
                       ("tokenizers/punkt_tab", "punkt_tab")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def predictable_words(text, n):
    """Words Fast-DetectGPT finds most 'too predictable' (biggest share of its AI score): [(start, end, word)]."""
    import torch
    if h._det is None:
        h.fast_detect("warm up.")
    tok, model, dev = h._det
    enc = tok(text, return_tensors="pt", truncation=True, max_length=1024, return_offsets_mapping=True)
    ids, offs = enc.input_ids.to(dev), enc.offset_mapping[0].tolist()
    with torch.no_grad():
        lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
    p = lp.exp()
    ll = lp.gather(-1, ids[0, 1:, None]).squeeze(-1)
    mean = (p * lp).sum(-1)
    var = (p * lp.square()).sum(-1) - mean.square()
    contrib = ((ll - mean) / var.sqrt()).tolist()  # per token; their sum drives the FD score
    words = {}
    for m in re.finditer(r"[A-Za-z][a-z]+(?:-[a-z]+)*", text):
        words[(m.start(), m.end())] = 0.0
    for k, (a, b) in enumerate(offs[1:]):
        for (s, e) in words:
            if s <= a < e:
                words[(s, e)] += contrib[k]
                break
    out = []
    for (s, e), c in sorted(words.items(), key=lambda kv: -kv[1]):
        w = text[s:e]
        mid_sentence = s > 0 and not re.search(r"[.!?\n]\s*$", text[:s])
        if len(w) < 4 or w.lower() in STOP or (w[0].isupper() and mid_sentence):  # skip short words and names
            continue
        out.append((s, e, w))
        if len(out) >= n:
            break
    return out


def synonyms(text, start, end, k=3):
    """In-context synonyms for text[start:end]: roberta sees the sentence twice, once with the word masked
    (lexical substitution, Qiang et al. 2020), filtered by WordNet so meaning and word form stay the same."""
    global _mlm
    _nltk()
    from nltk.corpus import wordnet as wn
    if _mlm is None:
        from transformers import pipeline
        _mlm = pipeline("fill-mask", model="roberta-base", top_k=8)  # top 8 only: lower ranks drift off-sense ("faster" -> "hotter")
    word = text[start:end]
    w = word.lower()
    if not any(wn.synsets(w, p) for p in (wn.VERB, wn.NOUN, wn.ADJ, wn.ADV)) or (wn.synsets(w, wn.NOUN) and
            all(s.instance_hypernyms() for s in wn.synsets(w, wn.NOUN))):  # unknown words and names (austin, fintech)
        return []
    ps = [wn.VERB, wn.NOUN, wn.ADJ, wn.ADV]
    lem = lambda x: {wn.morphy(x, p) or x for p in ps} | {x}
    near, ant = set(), set()
    for p in ps:
        for s in wn.synsets(wn.morphy(w, p) or w, p):
            for g in [s] + (s.similar_tos() if p == wn.ADJ else []):  # true synonyms only: broader words lose meaning
                near |= {l.name().lower() for l in g.lemmas()}
            for g in [s] + s.similar_tos():
                ant |= {a.name().lower() for l in g.lemmas() for a in l.antonyms()}
    suf = lambda x: next((s for s in ("ing", "ed", "est", "er", "ly", "s") if x.endswith(s) and len(x) > len(s) + 1), "")
    a = max(text.rfind(c, 0, start) for c in ".!?\n") + 1  # the sentence around the word
    b = min([i for i in (text.find(c, end) for c in ".!?\n") if i != -1] + [len(text)]) + 1
    sent = text[a:b].strip()
    masked = (text[a:start] + "<mask>" + text[end:b]).strip()
    out = []
    for r in _mlm(sent + "</s></s>" + masked):
        c = r["token_str"].strip()
        if not r["token_str"].startswith(" ") or not c.isalpha():  # whole words only, not word pieces like "aust"
            continue
        inflected = lambda x: any((wn.morphy(x, p) or x) != x for p in ps)
        if c.lower() in lem(w) or lem(c.lower()) & ant or suf(c.lower()) != suf(w) or inflected(c.lower()) != inflected(w):
            continue
        if lem(c.lower()) & near and _same_pos(text, start, end, c):  # close meaning, same grammar (went/got, not gone)
            out.append(_match_case(word, c))
        if len(out) >= k:
            break
    return out


def _same_pos(text, start, end, rep):
    """Penn tag of the word must stay the same when swapped in (keeps tense, number, comparative...)."""
    import nltk
    a = max(text.rfind(c, 0, start) for c in ".!?\n") + 1
    before = nltk.word_tokenize(text[a:start])
    tag = lambda w: nltk.pos_tag(before + [w] + nltk.word_tokenize(text[end:end + 60])[:6])[len(before)][1]
    return tag(text[start:end]) == tag(rep)


def candidates(text):
    """Non-overlapping spans to try: [{start, end, orig, options}] (opener spans include the comma and space).
    First the known AI words and openers, then the words the detector finds most predictable."""
    out = []
    for m in _OPEN_RE.finditer(text):
        opts = [o + " " if o else "" for o in OPENERS[m.group(1).lower()]]
        out.append({"start": m.start(1), "end": m.end(), "orig": text[m.start(1):m.end()], "options": opts, "opener": True,
                    "source": "list"})
    for m in _WORD_RE.finditer(text):
        out.append({"start": m.start(), "end": m.end(), "orig": m.group(0),
                    "options": [_match_case(m.group(0), o) for o in WORDS[m.group(0).lower()]], "opener": False,
                    "source": "list"})
    for s, e, w in predictable_words(text, MAX_ITEMS * 2):
        if len(out) >= MAX_ITEMS:
            break
        opts = synonyms(text, s, e)
        if opts:
            out.append({"start": s, "end": e, "orig": w, "options": opts, "opener": False, "source": "context"})
    keep = []
    for c in out[:MAX_ITEMS]:
        if not any(k["start"] < c["end"] and c["start"] < k["end"] for k in keep):
            keep.append(c)
    return sorted(keep, key=lambda c: c["start"])


def apply_span(text, start, end, rep, opener=False):
    """Replace text[start:end]; a dropped opener capitalises the next word."""
    rest = text[end:]
    if opener and rep == "" and rest:
        rest = rest[0].upper() + rest[1:]
    return text[:start] + rep + rest


def verify(text, items, cur=None):
    """Score every option of every item against `text`; keep only options that improve, best first."""
    cur = cur or summary(scores([text])[0])
    jobs = [(i, o, apply_span(text, it["start"], it["end"], o, it["opener"])) for i, it in enumerate(items) for o in it["options"]]
    res = [summary(s) for s in scores([t for _, _, t in jobs])] if jobs else []
    keep = {}
    for (i, o, _), r in zip(jobs, res):
        if improves(r, cur):
            keep.setdefault(i, []).append({"text": o, "ai_after": r["ai"], "mean_z": r["mean_z"]})
    # list options are ordered most-natural first, so keep that order; context options go best-score first
    out = [{**{k: v for k, v in items[i].items() if k != "options"},
            "choices": opts if items[i].get("source") == "list" else sorted(opts, key=lambda o: o["mean_z"])}
           for i, opts in keep.items()]
    return cur, sorted(out, key=lambda it: it["start"])


def suggest(text):
    """Current score plus the swaps that are proven to lower it."""
    return verify(text, candidates(text))


def apply(text, items, idx, choice):
    """Apply items[idx] with `choice`, after re-checking that it still helps. Returns (text, cur, items) or raises."""
    it = items[idx]
    if text[it["start"]:it["end"]] != it["orig"]:
        raise ValueError("The text changed; refresh the suggestions.")
    cur = summary(scores([text])[0])
    new_text = apply_span(text, it["start"], it["end"], choice, it["opener"])
    new = summary(scores([new_text])[0])
    if not improves(new, cur):
        raise ValueError("That swap no longer lowers the AI score, so it wasn't applied.")
    shift = len(new_text) - len(text)
    rest = []
    for j, o in enumerate(items):
        if j == idx:
            continue
        o = {**o, "options": [c["text"] for c in o["choices"]]}
        if o["start"] >= it["end"]:
            o["start"] += shift; o["end"] += shift
        rest.append(o)
    cur2, items2 = verify(new_text, rest, new)  # drop the options that stopped helping
    return new_text, cur2, items2


def apply_all(text, items):
    """Greedy over the hand-written list swaps only (context swaps can pick the wrong sense, so they need a person):
    take each item's best choice in turn, keeping it only if it still lowers the score."""
    cur = summary(scores([text])[0])
    pending = [{**o, "options": [c["text"] for c in o["choices"]]} for o in items if o.get("source") == "list"]
    while pending:
        it = pending.pop(0)
        best = None
        for opt in it["options"]:
            t = apply_span(text, it["start"], it["end"], opt, it["opener"])
            s = summary(scores([t])[0])
            if improves(s, cur):  # first option that helps: the lists are ordered most-natural first
                best = (t, s)
                break
        if best:
            shift = len(best[0]) - len(text)
            text, cur = best
            for o in pending:
                if o["start"] >= it["end"]:
                    o["start"] += shift; o["end"] += shift
    return (text,) + suggest(text)


if __name__ == "__main__":  # self-check: batched FD matches the original, swaps only ever lower the score
    import sys
    t = open(ROOT / "data/sonnet_essays/essay_opinion_02_sonnet.txt").read()
    a, b = h.fast_detect(t), fd_batch([t, t[:900], t])
    assert abs(a - b[0]) < 1e-3 and abs(a - b[2]) < 1e-3 and abs(h.fast_detect(t[:900]) - b[1]) < 1e-3, (a, b)
    s = "Moreover, the policy fostered a profound shift. However, it was crucial."
    c = candidates(s)
    got = [x["orig"] for x in c]
    assert [w for w in got if w in ("Moreover, ", "fostered", "profound", "However, ", "crucial")] == \
        ["Moreover, ", "fostered", "profound", "However, ", "crucial"], got
    assert apply_span(s, 0, 10, "", True).startswith("The policy")
    cur, items = suggest(t)
    for it in items:
        for ch in it["choices"]:
            assert ch["mean_z"] < cur["mean_z"] - EPS
    print("self-check ok:", len(candidates(t)), "candidates,", len(items), "verified, AI", cur["ai"])
