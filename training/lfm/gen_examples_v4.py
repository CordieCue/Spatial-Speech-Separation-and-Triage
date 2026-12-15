#!/usr/bin/env python3
"""Generate training examples for the two rules added on 2026-10-25, in the examples_v2.txt format.

  - repeated speech: an injury the casualty says again and again is listed once, at its first
    mention (whole response repeated, one sentence repeated, sentences cycled, body-part chants,
    restating with other words, very long repetition, repetition then a new injury)
  - an arm or leg part named without a side is the right one; plural or "both" is both sides;
    "one arm ... the other one" is right then left; named without a side and then with one
    ("my leg, my left leg is gone") is that side

Everything else follows gen_examples_v3.py (v2 rules: only Amputation/Open/Closed/Burn, unknown-type
regions left out, a region listed once, nothing left -> No Region / No Injury), and its body parts,
phrasing and speech noise are reused. Repeated speech with no usable content stays ABNORMAL.
Responses too close to the hand-written stress sets are dropped.

  python gen_examples_v4.py --out examples_v4_generated.txt
"""
import argparse
import difflib
import json
import random
import re

import gen_examples_v3 as G
from gen_examples_v3 import (AB, ABS, A, B, C, N, O, H, TF, TB, AR, AL, LR, LL, PARTS, PLURAL_LIMB, PRED,
                             Mention, SIDE_REGION)

RIGHT, LEFT = {"arm": AR, "leg": LR}, {"arm": AL, "leg": LL}
BOTH = {"arm": {AR, AL}, "leg": {LR, LL}}
SINGLE_LIMB = [p for p in PARTS if p[1] in ("arm", "leg") and not p[2]]   # arm, hand, knee, ... (not fingers)


def unsided(rng, group=None, det="my", plural_ok=False):
    """A limb part with no side: the right one, or both sides when plural."""
    name, g, _, _ = rng.choice([p for p in SINGLE_LIMB if group in (None, p[1])])
    if plural_ok and name in PLURAL_LIMB and rng.random() < 0.5:
        text = rng.choice([f"{det} {PLURAL_LIMB[name]}", f"both {PLURAL_LIMB[name]}", f"both {det} {PLURAL_LIMB[name]}"])
        return Mention(text, [RIGHT[g], LEFT[g]], True, name)
    return Mention(f"{det} {name}", [RIGHT[g]], False, name)


def group_of(m):
    return next(p[1] for p in PARTS if p[0] == m.part)


def clause_for(rng, m):
    k = G.kind_for(rng, m)
    return G.injury_clause(rng, m, k), m.regions, k


def own(rng, n, used, p_noside=0.3):
    """n labelled clauses on distinct regions, some of them on a limb named without a side."""
    out = []
    for _ in range(n):
        free = [g for g in ("arm", "leg") if not BOTH[g] & used]
        if free and rng.random() < p_noside:
            m = unsided(rng, rng.choice(free), plural_ok=rng.random() < 0.3)
            used |= BOTH[group_of(m)]
            out.append(clause_for(rng, m))
        else:
            out += G.own_injuries(rng, 1, used)
    return out


def labels(clauses):
    """Regions in order of first mention; a region said again adds nothing."""
    regions, types = [], []
    for _, r, k in clauses:
        for x in r or []:
            if x not in regions:
                regions.append(x)
                types.append(k)
    return (regions, types) if regions else (["No Region"], ["No Injury"])


def cap(s):
    return s[0].upper() + s[1:] if s else s


def sentences(rng, texts):
    return G.join(rng, texts) if rng.random() < 0.7 else " ".join(t + rng.choice([".", "!", "...", ","]) for t in texts)


def maybe_story(rng, text, p=0.2):
    return (rng.choice(G.STORY) + " " + text) if rng.random() < p else text


def extras(rng, used, kinds=("fine", "unknown", "negated"), n=None):
    out = []
    for kind in rng.sample(list(kinds), n if n is not None else rng.choice([0, 0, 0, 1])):
        t, r = G.nonlabel_clause(rng, used, kind)
        if t:
            out.append((t, None, None))
            used |= r
    return out


# ---------------------------------------------------------------- no side given
def noside_single(rng):
    used = set()
    m = unsided(rng, det="the" if rng.random() < 0.06 else "my")
    used |= BOTH[group_of(m)]
    cl = [clause_for(rng, m)] + extras(rng, used, ("fine", "unknown"))
    rng.shuffle(cl)
    return maybe_story(rng, G.join(rng, [t for t, _, _ in cl])), cl


def noside_mixed(rng):
    used = set()
    cl = own(rng, 1, used, p_noside=1.0) + own(rng, rng.choice([1, 1, 2, 3]), used, p_noside=0.35)
    cl += extras(rng, used)
    rng.shuffle(cl)
    return maybe_story(rng, G.join(rng, [t for t, _, _ in cl])), cl


def pair_clause(rng, used):
    """'my arm and my leg are broken': two mentions sharing one injury."""
    picks = []
    for _ in range(2):
        free = [g for g in ("arm", "leg") if not BOTH[g] & used]
        if free and rng.random() < 0.75:
            m = unsided(rng, rng.choice(free), plural_ok=rng.random() < 0.35)
            used |= BOTH[group_of(m)]
        else:
            for _ in range(30):
                m = G.mention(rng, group=rng.choice(["head", "tf", "tb", "torso"]))
                if not set(m.regions) & used:
                    break
            else:
                return None
            used |= set(m.regions)
        picks.append(m)
    k = rng.choice([O, C, B])
    pred = rng.choice(PRED[k])
    both = rng.choice(["", "", "both "])
    text = rng.choice([f"{picks[0].text} and {picks[1].text} are {both}{pred}",
                       f"{picks[0].text} and {picks[1].text} got {pred}" if k == B else
                       f"{picks[0].text} and {picks[1].text} are {pred}"])
    return text, picks[0].regions + picks[1].regions, k


def noside_contrast(rng):
    """Plural and 'both' limbs next to limbs named without a side."""
    used = set()
    if rng.random() < 0.5:
        p = pair_clause(rng, used)
        cl = [p] if p else []
    else:
        g = rng.choice(["arm", "leg"])
        name = rng.choice([p[0] for p in SINGLE_LIMB if p[1] == g and p[0] in PLURAL_LIMB])
        text = rng.choice([f"my {PLURAL_LIMB[name]}", f"both {PLURAL_LIMB[name]}", f"both my {PLURAL_LIMB[name]}",
                           f"my {PLURAL_LIMB[name]}, both of them"])
        m = Mention(text, [RIGHT[g], LEFT[g]], True, name)
        used |= BOTH[g]
        cl = [clause_for(rng, m)]
    cl += own(rng, rng.choice([0, 1, 1, 2]), used, p_noside=0.6) + extras(rng, used)
    rng.shuffle(cl)
    return maybe_story(rng, G.join(rng, [t for t, _, _ in cl])), cl


def noside_one_other(rng):
    """'one of my arms', 'one arm ... the other one': the first is the right one, the other the left."""
    g = rng.choice(["arm", "leg"])
    name = rng.choice([n for n in ("arm", "hand", "wrist", "elbow", "shoulder", "leg", "foot", "knee", "ankle")
                       if dict((p[0], p[1]) for p in PARTS)[n] == g])
    k1, k2 = rng.choice([O, C, B]), rng.choice([O, C, B])
    p1, p2 = rng.choice(PRED[k1]), rng.choice(PRED[k2])
    fine = rng.choice(["fine", "okay", "not hurt", "all right", "untouched"])
    form = rng.random()
    if form < 0.3:
        cl = [(f"one of my {PLURAL_LIMB[name]} is {p1}", [RIGHT[g]], k1)]
    elif form < 0.65:
        other = rng.choice(["the other one", f"the other {name}", "the other"])
        # one sentence, two labels: the second entry carries no text
        cl = [(f"one {name} is {p1} and {other} is {p2}", [RIGHT[g]], k1), ("", [LEFT[g]], k2)]
    else:
        other = rng.choice(["the other one", f"the other {name}"])
        cl = [(f"my {name} is {p1}, {other} is {fine}", [RIGHT[g]], k1)]
    more = own(rng, rng.choice([0, 0, 1, 2]), set(BOTH[g]), p_noside=0.5)
    order = cl + more if rng.random() < 0.6 else more + cl
    return maybe_story(rng, G.join(rng, [t for t, _, _ in order if t])), order


def noside_then_side(rng):
    """Named without a side, then with one: the stated side."""
    name, g, _, feat = rng.choice(SINGLE_LIMB)
    side = rng.choice(["left", "left", "right"])
    m = Mention(f"my {side} {name}", [SIDE_REGION[(g, side)]], False, name)
    k = G.kind_for(rng, m)
    pred = rng.choice(PRED[k])
    text = rng.choice([f"my {name}, my {name}, my {side} {name} is {pred}",
                       f"my {name}! my {side} {name}! it's {pred}",
                       f"my {name} is {pred}, the {side} one",
                       f"it's my {name}, the {side} one, it's {pred}",
                       f"oh god my {name}, my {side} {name} is {pred}"])
    used = set(BOTH[g])
    cl = [(text, m.regions, k)] + own(rng, rng.choice([0, 0, 1]), used, p_noside=0.5)
    return G.join(rng, [t for t, _, _ in cl]), cl


def noside_nolabel(rng):
    """No side and no known type (pain, numb, fine, negated): nothing is listed for that limb."""
    used = set()
    m = unsided(rng, plural_ok=rng.random() < 0.2)
    used |= BOTH[group_of(m)]
    fmt = dict(p=m.text, be=m.be, s="" if m.plural else "s", d=rng.choice(G.DEBRIS), it_o="them" if m.plural else "it")
    form = rng.random()
    if form < 0.5:
        t = rng.choice(G.UNKNOWN).format(**fmt)
    elif form < 0.75:
        t = rng.choice(G.FINE).format(**fmt)
    else:
        k = G.kind_for(rng, m)
        t = f"{m.text} {'aren' if m.plural else 'isn'}'t {rng.choice(PRED[k])}"
    cl = [(t, None, None)] + own(rng, rng.choice([0, 1, 1, 2]), used, p_noside=0.4)
    rng.shuffle(cl)
    return G.join(rng, [x for x, _, _ in cl]), cl


# ---------------------------------------------------------------- repeated speech
SEP = [" ", ". ", ", ", "... ", "! ", " and ", ", and "]
MARK = ["I said ", "again, ", "like I said, ", "I already told you, ", "listen, ", "did you hear me? ",
        "I'm telling you, ", "please, ", "", "", "", ""]
INTER = ["oh god", "please", "help me", "aaah", "ow", "hurry", "somebody", "oh no", "please help", "ahh"]


def repeat_whole(rng):
    used = set()
    cl = own(rng, rng.choice([1, 1, 2, 2, 3]), used) + extras(rng, used)
    rng.shuffle(cl)
    base = G.join(rng, [t for t, _, _ in cl]).rstrip(".")
    k = rng.choice([2, 2, 3, 3, 4, 5, 6])
    sep = rng.choice([". ", ". ", " ", "... ", "! ", ", "])
    return sep.join([base] * k) + rng.choice([".", "!", ""]), cl


def repeat_clause(rng):
    used = set()
    cl = own(rng, rng.choice([1, 1, 2, 3]), used) + extras(rng, used)
    rng.shuffle(cl)
    i = rng.choice([j for j, c in enumerate(cl) if c[1]] or [0])
    k = rng.choice([2, 2, 3, 3, 4, 5, 6])
    t = cl[i][0]
    reps = [t] + [rng.choice(MARK) + t for _ in range(k - 1)]
    if rng.random() < 0.3:
        reps.insert(rng.randrange(1, len(reps) + 1), rng.choice(INTER))
    texts = [c[0] for c in cl[:i]] + reps + [c[0] for c in cl[i + 1:]]
    return sentences(rng, texts), cl


def repeat_cycle(rng):
    used = set()
    cl = own(rng, rng.choice([2, 2, 3]), used)
    rng.shuffle(cl)
    k = rng.choice([2, 2, 3])
    texts = [t for _ in range(k) for t, _, _ in cl]
    if rng.random() < 0.4:   # the last round stops early
        texts = texts[:-rng.randrange(1, len(cl))]
    return sentences(rng, texts), cl


def chant(rng):
    """'my left leg, my left leg, my left leg': a part chanted, maybe ending with what is wrong."""
    r = rng.random()
    if r < 0.4:
        m = unsided(rng, plural_ok=rng.random() < 0.2)
    elif r < 0.85:
        m = G.mention(rng, group=rng.choice(["arm", "leg"]))
    else:
        m = G.mention(rng)
    k = rng.choice([3, 3, 4, 5, 6, 8, 10, 14, 20])
    bits = []
    for _ in range(k):
        bits.append(m.text if rng.random() < 0.8 else m.text.split(" ", 1)[1] if " " in m.text else m.text)
        if rng.random() < 0.15:
            bits.append(rng.choice(INTER))
    sep = rng.choice([", ", " ", "... ", "! "])
    text = sep.join(bits)
    end = rng.random()
    if end < 0.45:                       # nothing about what is wrong: no known type
        cl = [(text, None, None)]
        if rng.random() < 0.4:
            text += sep + rng.choice(["it hurts", "it hurts so much", "help", "please", "oh god"])
    else:
        kind = G.kind_for(rng, m)
        pred = rng.choice(PRED[kind])
        if end < 0.8:
            text += rng.choice([", ", " ", "! "]) + f"{m.it} {pred}" + rng.choice(["", f", {m.it} {pred}", f" {m.it} {pred}"])
        else:                            # the injury word chanted first
            text = f"{pred}, {pred}, {m.text} {m.be} {pred}, {m.text}" + (", " + m.text if rng.random() < 0.5 else "")
        cl = [(text, m.regions, kind)]
    if rng.random() < 0.15:
        used = set(m.regions) | (BOTH[group_of(m)] if m.part in [p[0] for p in SINGLE_LIMB] else set())
        more = own(rng, 1, used)
        text += ". " + cap(more[0][0]) if more else ""
        cl += more
    if rng.random() < 0.25:
        text = text.upper()
    elif rng.random() < 0.5:
        text = cap(text)
    return text + rng.choice(["", "!", "...", "."]), cl


def restate(rng):
    """The same injury said again in other words: one entry."""
    used = set()
    first = own(rng, 1, used)
    if not first:
        return None
    t0, regs, k = first[0]
    m_text = re.sub(r"^(?:i think |i'm pretty sure |maybe |it feels like |probably |i guess |looks like )", "", t0.lower())
    it = "they're" if regs in ([AR, AL], [LR, LL]) else "it's"
    reps = [t0]
    for _ in range(rng.choice([1, 2, 2, 3])):
        reps.append(rng.choice([f"{it} {rng.choice(PRED[k])}", f"{it} really {rng.choice(PRED[k])}",
                                f"yeah, {it} {rng.choice(PRED[k])}", rng.choice(MARK) + m_text]))
    more = own(rng, rng.choice([0, 0, 1, 2]), used)
    if rng.random() < 0.6:
        return sentences(rng, reps + [t for t, _, _ in more]), [(None, regs, k)] + more
    return sentences(rng, [t for t, _, _ in more] + reps), more + [(None, regs, k)]


def repeat_long(rng):
    used = set()
    cl = own(rng, rng.choice([1, 1, 1, 2]), used)
    if not cl:
        return None
    base = " and ".join(t for t, _, _ in cl)
    k = rng.choice([8, 10, 12, 15, 18, 22])
    if len(base.split()) * k > 130:
        k = max(6, 130 // len(base.split()))
    if rng.random() < 0.6:
        text = " ".join([re.sub(r"[.,!?;]", "", base.lower())] * k)
    else:
        text = ". ".join([cap(base)] * k) + "."
    return text, cl


def repeat_then_new(rng):
    used = set()
    a = own(rng, 1, used)
    b = own(rng, rng.choice([1, 1, 2]), used)
    if not a or not b:
        return None
    k = rng.choice([2, 3, 3, 4, 5])
    texts = [a[0][0]] * k + [rng.choice(["and ", "also ", "oh and ", ""]) + t for t, _, _ in b]
    if rng.random() < 0.3:
        texts += [b[-1][0]]
    return sentences(rng, texts), a + b


def repeat_nothing(rng):
    """Repeated, but nothing of a known type: 'I'm fine' again and again, or pain only."""
    if rng.random() < 0.5:
        t = rng.choice(G.SELF_FINE + ["I'm not hurt", "nothing's wrong with me", "I'm okay, I'm okay"])
    else:
        m = unsided(rng) if rng.random() < 0.4 else G.mention(rng)
        fmt = dict(p=m.text, be=m.be, s="" if m.plural else "s", d=rng.choice(G.DEBRIS), it_o="them" if m.plural else "it")
        t = rng.choice(["{p} hurts", "{p} really hurts", "{p} is killing me", "I can't feel {p}",
                        "{p} {be} numb", "{p} {be} throbbing"]).format(**fmt)
    k = rng.choice([2, 3, 3, 4, 6])
    return rng.choice(SEP[:5]).join([t] * k) + rng.choice([".", "!", ""]), [(t, None, None)]


ABN_REPEAT = ["help", "help me", "somebody help", "please", "please help", "where am I", "what happened",
              "it hurts", "it hurts so much", "make it stop", "oh god", "no", "no no", "mum", "mama", "water",
              "I can't", "I can't breathe", "get me out", "why", "who are you", "stop", "what's happening",
              "I don't know", "is anyone there", "it burns", "I'm scared", "don't leave me"]
SOUNDS = ["aaah", "ow", "ohhh", "nnngh", "ughh", "mmm", "ahh", "argh", "owww"]


def repeat_abnormal(rng):
    """Repeated speech that says nothing about an injury: ABNORMAL, as in the dataset."""
    if rng.random() < 0.25:
        phrase = rng.choice(SOUNDS)
    else:
        phrase = rng.choice(ABN_REPEAT)
    k = rng.choice([3, 3, 4, 5, 6, 8, 12])
    text = rng.choice([", ", " ", "! ", "... "]).join([phrase] * k)
    if rng.random() < 0.3:
        text = text.upper()
    elif rng.random() < 0.5:
        text = cap(text)
    return text + rng.choice(["", "!", "...", "."])


CATEGORIES = {  # category: (number of examples, builder)
    "noside-single": (180, noside_single), "noside-mixed": (200, noside_mixed),
    "noside-contrast": (140, noside_contrast), "noside-one-other": (60, noside_one_other),
    "noside-then-side": (50, noside_then_side), "noside-nolabel": (60, noside_nolabel),
    "repeat-whole": (140, repeat_whole), "repeat-clause": (120, repeat_clause), "repeat-cycle": (80, repeat_cycle),
    "repeat-chant": (130, chant), "repeat-restate": (80, restate), "repeat-long": (60, repeat_long),
    "repeat-then-new": (60, repeat_then_new), "repeat-nothing": (30, repeat_nothing),
    "repeat-abnormal": (60, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples_v4_generated.txt")
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    existing = {json.loads(x)["response"] for x in re.split(r"\n\s*\n", open("examples_v2.txt").read().strip())}
    for s in ("train", "val", "test"):
        existing |= {e["response"] for e in json.load(open(f"splits/{s}.json"))}
    import stress_examples, stress_v2_examples, stress_v4_examples
    stress = [e[2].lower() for e in stress_examples.EXAMPLES + stress_v2_examples.EXAMPLES + stress_v4_examples.EXAMPLES
              if len(e[2]) > 3]

    seen, out, dropped = set(), [], 0
    for cat, (n, build) in CATEGORIES.items():
        made = 0
        while made < n:
            if build is None:
                text, verbal, regions, types = repeat_abnormal(rng), AB, "N/A", "N/A"
            else:
                got = build(rng)
                if got is None:
                    continue
                text, cl = got
                if not cat.startswith("repeat-chant") and rng.random() < 0.45:
                    text = G.noisy(rng, text)
                regions, types = labels(cl)
                verbal = N
            text = re.sub(r"\s+", " ", text).strip()
            if text in existing or text in seen:
                continue
            low = text.lower()
            if any(difflib.SequenceMatcher(None, low, s).ratio() > 0.8 for s in stress
                   if abs(len(s) - len(low)) < 0.3 * len(s)):
                dropped += 1
                continue
            seen.add(text)
            e = {"response": text, "verbal_alertness": verbal, "injury_regions": regions,
                 "injury_types": types, "source": f"generated-v4:{cat}"}
            assert verbal != N or (len(regions) == len(types) and len(set(regions)) == len(regions)), e
            out.append(e)
            made += 1
    with open(args.out, "w") as f:
        for e in out:
            # same layout as examples_v2.txt: one key per line, blank line between examples
            f.write("{" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}"
                                     for k, v in e.items()) + "}\n\n")
    print(f"wrote {len(out)} examples to {args.out}  (dropped {dropped} too close to the stress sets)")


if __name__ == "__main__":
    main()
