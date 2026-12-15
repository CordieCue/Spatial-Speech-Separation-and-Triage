"""v16 datasets (2026-11-07, the user): two models - VERBAL (NORMAL / ABNORMAL) and INJURY (regions + types).
NORMAL side: the hard examples out (filters.why_out: 'X is fine' negations, unknown-type injuries), red-colour and
self-correction examples out, ~3,000 injured examples kept evenly over (region, type), + sound-alike copies
(soundalikes.py; the same label). ABNORMAL: kept as is. Writes data/{verbal,injury}_{train,val}.json + test files."""
import collections, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from filters import why_out
import soundalikes as S

HERE = os.path.dirname(os.path.abspath(__file__))
SPL = os.path.join(HERE, "..", "splits_v2")
OUT = os.path.join(HERE, "data")
TARGET_INJURED, VARIANTS_TRAIN, VARIANTS_VAL = 3000, 600, 60
RED = re.compile(r"\b(red|reddish|redness|reddened)\b", re.I)
CORR = re.compile(r"\b(i mean|i meant|no wait|wait,? no|actually|or rather|correction|scratch that|no no|"
                  r"not my \w+(,| -)? (it'?s |but )?my|turns out|on second thought|wait|i thought\b.*\bbut|"
                  r"my (?!left |right |both )(?P<part>\w+)\b.*\bmy (left|right) (?P=part))\b", re.I)
rng = random.Random(16)


def why(e):
    w = why_out(e)
    if w or e["label"]["verbal_alertness"] != "NORMAL":
        return w
    if RED.search(e["response"]):
        return "red colour (the user)"
    if CORR.search(e["response"]):
        return "self-correction (the user)"
    return None


def kind(e):
    regs = e["label"].get("injury_regions")
    return "none_label" if regs is None else "noinj" if regs == ["No Region"] else "injured"


def pairs(e):
    return list(zip(e["label"]["injury_regions"], e["label"]["injury_types"]))


def balanced(items, target):
    """~target examples, each (region, type) pair as even as possible: a quota per pair, an example is taken
    while any of its pairs is under quota (the smallest quota that reaches the target)."""
    order = items[:]
    rng.shuffle(order)
    def take(q):
        cnt, got = collections.Counter(), []
        for e in order:
            if any(cnt[p] < q for p in pairs(e)):
                got.append(e)
                cnt.update(pairs(e))
        return got
    lo, hi = 1, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(take(mid)) >= target:
            hi = mid
        else:
            lo = mid + 1
    return take(lo)


def word_re(w):
    if w in ("hand", "arm"):                          # only right after my / right / left / both
        return re.compile(rf"(?:(?<=\bmy )|(?<=\bright )|(?<=\bleft )|(?<=\bboth ))({w})\b", re.I)
    return re.compile(rf"\b({re.escape(w)})\b", re.I)


ALL = {**S.INJURY, **S.BODY}
RES = {w: word_re(w) for w in ALL}


def variants(base, n):
    """n sound-alike copies, spread evenly over the words (then their spellings): one word swapped per copy."""
    by = {w: [e for e in base if RES[w].search(e["response"])] for w in ALL}
    by = {w: v for w, v in by.items() if v}
    for v in by.values():
        rng.shuffle(v)
    out, seen, k = [], set(), 0
    while len(out) < n and k < 50:
        for w, exs in by.items():
            if len(out) >= n:
                break
            if k >= len(exs):
                continue
            e = exs[k]
            alt = ALL[w][k % len(ALL[w])]
            def sub(m):
                s = m.group(1)
                return alt.capitalize() if s[:1].isupper() else alt
            r = RES[w].sub(sub, e["response"], count=1)
            if r != e["response"] and r not in seen:
                seen.add(r)
                out.append(dict(response=r, label=e["label"], variant_of=e["response"], swapped=f"{w} -> {alt}"))
        k += 1
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    sp = {s: json.load(open(os.path.join(SPL, f"{s}.json"))) for s in ("train", "val", "test")}
    report = {}
    keep = {}
    for s, items in sp.items():
        c = collections.Counter(why(e) or "kept" for e in items)
        report[s] = dict(c)
        keep[s] = [e for e in items if not why(e)]
    tr_norm = [e for e in keep["train"] if e["label"]["verbal_alertness"] == "NORMAL"]
    injured = balanced([e for e in tr_norm if kind(e) == "injured"], TARGET_INJURED)
    noinj = [e for e in tr_norm if kind(e) == "noinj"]
    nolab = [e for e in tr_norm if kind(e) == "none_label"]
    var_tr = variants(injured, VARIANTS_TRAIN)
    abn_tr = [e for e in sp["train"] if e["label"]["verbal_alertness"] != "NORMAL"]

    va_norm = [e for e in keep["val"] if e["label"]["verbal_alertness"] == "NORMAL"]
    va_inj = [e for e in va_norm if kind(e) != "none_label"]
    var_va = variants([e for e in va_inj if kind(e) == "injured"], VARIANTS_VAL)
    abn_va = [e for e in sp["val"] if e["label"]["verbal_alertness"] != "NORMAL"]

    data = {
        "injury_train": injured + noinj + var_tr,
        "injury_val": va_inj + var_va,
        "verbal_train": injured + noinj + nolab + var_tr + abn_tr,
        "verbal_val": va_norm + var_va + abn_va,
        "test_old_filtered": keep["test"],
    }
    # the 72 real rover takes: minus the Whisper loops (not decided), the red-colour ones and the self-correction
    real = json.load(open(os.path.join(HERE, "real_test_72.json")))
    real_out = [e for e in real if e["note"].startswith("? Whisper") or "Whisper loop" in e["note"]
                or e["response"] in ("and the injury is broken.", "My right")
                or RED.search(e["response"]) or e["response"].startswith("I have a burn on my leg I have a burn on my left")]
    data["test_real"] = [e for e in real if e not in real_out]
    for k, v in data.items():
        rng.shuffle(v)
        json.dump(v, open(os.path.join(OUT, f"{k}.json"), "w"), indent=1, ensure_ascii=False)
    # no sentence in two sets
    tr = {e["response"] for k in ("injury_train", "verbal_train") for e in data[k]}
    for k in ("injury_val", "verbal_val", "test_old_filtered", "test_real"):
        both = tr & {e["response"] for e in data[k]}
        assert not both, (k, list(both)[:3])
    pc = collections.Counter(p for e in injured for p in pairs(e))
    summary = dict(filter_counts=report, injured=len(injured), noinj=len(noinj), no_injury_labels=len(nolab),
                   variants_train=len(var_tr), variants_val=len(var_va), abnormal_train=len(abn_tr),
                   sizes={k: len(v) for k, v in data.items()}, real_left_out=[e["response"] for e in real_out],
                   pair_min=min(pc.values()), pair_max=max(pc.values()), pairs=len(pc),
                   variant_words=dict(collections.Counter(v["swapped"].split(" -> ")[0] for v in var_tr)))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in summary if k not in ("filter_counts", "real_left_out", "variant_words")}))
    print("real left out:", len(real_out)); print("variant words:", summary["variant_words"])


if __name__ == "__main__":
    main()
