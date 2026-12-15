#!/usr/bin/env python3
"""Generate examples for the failure patterns found on the mass casualty test set (2026-10-25).

  - side-later: a limb named without a side, then with one ("a nail in my foot ... my left foot",
    "just my ankle ... the left one"): the stated side, not the right-side default
  - lists: several regions sharing one type ("shrapnel in both legs and in my right arm",
    "my chest, my back, my arms, my legs", "frag wounds to the left thigh and left forearm"):
    every region is listed
  - pinned: "the beam is on my chest, I'm pinned": no known type, nothing listed for it
  - aid: first-aid details ("I've put my belt on it") add no region
  - trapped-other: "my leg is trapped but my other leg is bleeding": only the other (left) one
  - story: long narratives whose injuries are on hands and feet at the end
  - unhurt-others: "I'm fine, please go help the woman by the pillar": NORMAL, no injury
  - comfort: "hold my hand, don't go", "shh, it's okay", "so cold... mum": ABNORMAL
  - blank: whitespace or lone punctuation: ABSENT/NOT TESTABLE
Labels follow the same rules as gen_examples_v3/v4. A share of each category is marked
"split": "val" and goes to the validation set (train.py make_v2_splits). Responses too close to
the stress sets or the mass casualty test set are dropped.

  python gen_examples_v5.py --out examples_v5_generated.txt
"""
import argparse
import difflib
import json
import random
import re

import gen_examples_v3 as G
from gen_examples_v3 import AB, ABS, A, B, C, N, O, H, TF, TB, AR, AL, LR, LL, PARTS, PLURAL_LIMB, PRED, VERB, \
    Mention, SIDE_REGION
from gen_examples_v4 import BOTH, LEFT, RIGHT, SINGLE_LIMB, cap, group_of, labels, own, unsided

FEAT = {p[0]: p[3].split() for p in PARTS}


# ---------------------------------------------------------------- side given after the part
FILLER = ["", "", "Right here,", "Here,", "Look,", "This one,", "It's", "Yeah,", "Right there,", "Sorry,"]
SHOE = ["foot", "big toe", "heel", "ankle"]


def side_later(rng):
    name, g, _, _ = rng.choice(SINGLE_LIMB)
    side = "left" if rng.random() < 0.7 else "right"
    region = SIDE_REGION[(g, side)]
    m = Mention(f"my {name}", [region], False, name)
    k = G.kind_for(rng, m)
    pred = rng.choice(PRED[k])
    verb = rng.choice(VERB[k])
    it = rng.choice([f"it's {pred}", f"I {verb} it", f"it's {pred}, I think", f"it's really {pred}"])
    form = rng.random()
    if form < 0.3:
        fill = rng.choice(FILLER + (["Right through my shoe,"] * 3 if name in SHOE else []))
        text = f"{cap(G.injury_clause(rng, m, k))}. {fill} my {side} {name}."
    elif form < 0.5:
        text = f"Just my {name}. {cap(it)}. The {side} one."
    elif form < 0.62:
        text = f"My {name}, the {side} one, is {pred}."
    elif form < 0.74:
        text = f"My {name} is {pred}. My {side} {name}."
    elif form < 0.86:
        text = f"{cap(G.injury_clause(rng, m, k))}, on the {side} side."
    else:
        text = f"It's my {name}, my {side} {name}, {it}."
    text = re.sub(r"\s+", " ", text).replace(" ,", ",")
    cl = [(text, [region], k)]
    used = set(BOTH[g])
    more = own(rng, rng.choice([0, 0, 1, 2]), used, p_noside=0.3)
    order = cl + more if rng.random() < 0.6 else more + cl
    return " ".join(cap(t) + ("" if t.endswith(".") else ".") for t, _, _ in order), order


# ---------------------------------------------------------------- lists sharing one type
LIST_PRED = {
    O: ["cut", "cut up", "all cut up", "covered in cuts", "bleeding", "full of glass", "sliced up"],
    B: ["burned", "burnt", "badly burned", "scorched", "blistered", "covered in burns"],
    C: ["bruised", "badly bruised", "black and blue", "bruised and swollen"],
}
LIST_NOUN = {  # (noun, preposition)
    O: [("shrapnel", "in"), ("glass", "in"), ("bits of glass", "in"), ("metal fragments", "in"),
        ("cuts", "on"), ("deep cuts", "on"), ("lacerations", "on"), ("splinters of glass", "in")],
    B: [("burns", "on"), ("bad burns", "on"), ("blisters", "on")],
    C: [("bruises", "on"), ("fractures", "in")],
}
JARGON = {
    O: ["Lacerations", "Frag wounds", "Fragment wounds", "Shrapnel wounds", "Penetrating wounds", "Abrasions"],
    B: ["Partial-thickness burns", "Full-thickness burns", "Burns", "Second-degree burns"],
    C: ["Contusions", "Closed fractures", "Fractures", "Bruising"],
}
ROLE = ["I'm a nurse.", "I'm a paramedic, off duty.", "I'm a soldier, I've been in this before.", "I'm a doctor.",
        "Self-assessment:", "Army medic here.", "I'm a first aider.", "", "", ""]
SIGNOFF = ["I'm good otherwise.", "No other injuries.", "I'm alert, I'm okay.", "Conscious, oriented.",
           "That's all.", "", ""]


def list_item(rng, used, owner="my", unsided_ok=True):
    """One body part for a list, on regions not used yet."""
    for _ in range(40):
        r = rng.random()
        if r < 0.3:
            g = rng.choice(["arm", "leg"])
            m = G.mention(rng, group=g, side=rng.choice(["right", "left"]), owner=owner, allow_both=False)
            block = set(m.regions)
        elif r < 0.5:
            g = rng.choice(["arm", "leg"])
            name = rng.choice([p[0] for p in SINGLE_LIMB if p[1] == g and p[0] in PLURAL_LIMB])
            text = rng.choice([f"both {PLURAL_LIMB[name]}", f"{owner} {PLURAL_LIMB[name]}",
                               f"both {owner} {PLURAL_LIMB[name]}" if owner == "my" else f"both {PLURAL_LIMB[name]}"])
            m, block = Mention(text, [RIGHT[g], LEFT[g]], True, name), set(BOTH[g])
        elif r < 0.6 and unsided_ok:
            g = rng.choice(["arm", "leg"])
            m = unsided(rng, g, det=owner)
            block = set(BOTH[g])
        else:
            m = G.mention(rng, group=rng.choice(["head", "tf", "tb", "torso", "tf", "tb"]), owner=owner)
            block = set(m.regions)
        if not (block | set(m.regions)) & used:
            used |= block | set(m.regions)
            return m
    return None


def join_items(rng, texts, prep=""):
    if prep and rng.random() < 0.5:
        texts = [texts[0]] + [f"{prep} {t}" for t in texts[1:]]
    if len(texts) == 1:
        return texts[0]
    sep = ", " if rng.random() < 0.7 else " and "
    return sep.join(texts[:-1]) + rng.choice([" and ", ", and ", ", "]) + texts[-1]


def strip_the(rng, texts):
    """'the left thigh and left forearm': later items sometimes drop the article."""
    return [texts[0]] + [t[4:] if t.startswith("the ") and rng.random() < 0.6 else t for t in texts[1:]]


def lists(rng):
    used = set()
    k = rng.choice([O, O, B, B, C])
    form = rng.random()
    if form < 0.28:      # jargon: "Frag wounds to the left thigh and left forearm"
        items = [m for m in (list_item(rng, used, owner="the", unsided_ok=False)
                             for _ in range(rng.choice([2, 2, 3]))) if m]
        text = f"{rng.choice(JARGON[k])} to {join_items(rng, strip_the(rng, [m.text for m in items]))}"
        cl = [(None, m.regions, k) for m in items]
        if rng.random() < 0.5:
            k2 = rng.choice([x for x in (O, C, B) if x != k])
            m2 = list_item(rng, used, owner="the", unsided_ok=False)
            if m2:
                bare = m2.text[4:] if m2.text.startswith("the ") else m2.text
                soft = "soft" in FEAT[m2.part] or m2.plural
                extra = {O: f"a laceration to {m2.text}", B: f"a burn on {m2.text}",
                         C: f"bruising to {m2.text}" if soft else f"possible fractured {bare}"}[k2]
                text += rng.choice([", ", ". ", ", and "]) + extra
                cl.append((None, m2.regions, k2))
        text = " ".join(x for x in [rng.choice(ROLE), cap(text) + ".", rng.choice(SIGNOFF)] if x)
        return text, cl
    items = [m for m in (list_item(rng, used) for _ in range(rng.choice([2, 3, 3, 4, 4, 5, 6]))) if m]
    cl = [(None, m.regions, k) for m in items]
    texts = [m.text for m in items]
    if form < 0.55:      # "I've got shrapnel in both legs and in my right arm"
        noun, prep = rng.choice(LIST_NOUN[k])
        text = f"{rng.choice(['I have', 'I have', 'I got', 'There is', 'There are'])} {noun} {prep} " \
               f"{join_items(rng, texts, prep)}"
        text = text.replace("I have", rng.choice(["I have", "I've got"]))
        if text.startswith("There is") and noun.endswith("s") and noun not in ("glass",):
            text = text.replace("There is", "There are", 1)
        elif text.startswith("There are") and not noun.endswith("s"):
            text = text.replace("There are", "There's", 1)
    elif form < 0.8:     # "My chest, my back, my arms, my legs, all burned"
        pred = rng.choice(LIST_PRED[k])
        text = rng.choice([f"{join_items(rng, texts)} are all {pred}", f"{join_items(rng, texts)}, all {pred}",
                           f"{join_items(rng, texts)} are {pred}", f"{join_items(rng, texts)}, they're all {pred}"])
    else:                # "My whole body is burned. My chest, my back, my arms, my legs. Everything."
        pred = rng.choice(LIST_PRED[k])
        text = (f"{rng.choice(['My whole body is', 'I am', 'I am', 'Everything is'])} {pred}. "
                f"{cap(join_items(rng, texts))}{rng.choice(['. Everything', '. All of it', '', ', the lot'])}")
    text = cap(text) + "."
    more = own(rng, rng.choice([0, 0, 0, 1]), used)
    if more:
        text += " " + cap(more[0][0]) + "."
        cl += more
    return text, cl


# ---------------------------------------------------------------- pinned, aid, trapped + other
OBJ = ["the beam", "a slab", "the walkway", "a girder", "the barrier", "a vending machine", "the bench",
       "a lump of concrete", "the train door", "part of the roof", "a steel frame", "the kiosk counter"]
CANT = ["I can't breathe properly", "I can't move", "I can't get out", "I can't feel it", "it's so heavy",
        "I can't push it off", "I can hardly breathe"]


def pinned(rng):
    used = set()
    r = rng.random()
    if r < 0.5:
        m = G.mention(rng, group=rng.choice(["tf", "tb", "torso", "tf"]))
        used |= set(m.regions)
    elif r < 0.75:
        m = G.mention(rng, group=rng.choice(["arm", "leg"]))
        used |= set(m.regions)
    else:
        m = unsided(rng, plural_ok=True)
        used |= BOTH[group_of(m)]
    obj = rng.choice(OBJ)
    text = rng.choice([
        f"{obj} is on {m.text}, I'm pinned, {rng.choice(CANT)}, please get it off",
        f"{obj} is lying across {m.text}. {rng.choice(CANT)}. Get it off me",
        f"I'm stuck, {obj} is pressing on {m.text}, {rng.choice(CANT)}",
        f"I'm pinned, {obj} came down on {m.text} and it's still on {'them' if m.plural else 'it'}",
        f"{obj} is on top of {m.text}, I'm stuck, I can't tell how bad it is",
        f"there's {obj} on {m.text}, I'm trapped, {rng.choice(CANT)}"])
    cl = [(text, None, None)] + own(rng, rng.choice([0, 0, 1, 1, 2]), used)
    if rng.random() < 0.4:
        cl = cl[1:] + cl[:1]
    return " ".join(cap(t) + "." for t, _, _ in cl), cl


AID_ANY = ["I'm keeping pressure on it", "I've got a cloth on it", "I put my sleeve over it",
           "I haven't touched it", "someone's looking after it"]
AID_BLEED = ["I tied my scarf around it", "I'm pressing my jacket on it", "I wrapped my shirt round it",
             "I used my tie as a bandage", "a woman put her coat on it", "I stuffed my hat in it to stop the blood",
             "the guard wrapped it in a towel"]
AID_LIMB_BLEED = ["I've put my belt on it", "someone put a tourniquet on it", "a man gave me his belt for it",
                  "my belt's tied tight above it"]
AID_BURN = ["I poured my water on it", "I've been keeping it cool with water", "someone poured water over it"]
AID_CLOSED = ["I've been holding it still", "I've been holding it up", "I put my jacket under it"]


def aid_for(rng, regions, k):
    pool = list(AID_ANY)
    if k in (O, A):
        pool += AID_BLEED * 2 + (AID_LIMB_BLEED * 3 if set(regions) <= {AR, AL, LR, LL} else [])
    elif k == B:
        pool += AID_BURN * 2
    else:
        pool += AID_CLOSED * 2 + (["I made a sling from my scarf"] if set(regions) <= {AR, AL} else [])
    return rng.choice(pool)


def aid(rng):
    used = set()
    cl = own(rng, rng.choice([1, 1, 2]), used, p_noside=0.35)
    if not cl:
        return None
    texts = []
    for i, (t, regs, k) in enumerate(cl):
        texts.append(cap(t) + ".")
        if i == 0 or rng.random() < 0.3:
            a = aid_for(rng, regs, k)
            if not (used & (BOTH["arm"])) and rng.random() < 0.2:
                a = rng.choice(["I'm pressing on it with my hand", "I'm holding it with my hands"])
            texts.append(cap(a) + ".")
    more = own(rng, rng.choice([0, 0, 1]), used)
    texts += [cap(t) + "." for t, _, _ in more]
    return " ".join(texts), cl + more


UNKNOWN_LIMB = ["is trapped under {o}", "is pinned under {o}", "is stuck", "is numb", "hurts", "is under {o}",
                "is stuck under {o}, I can't see it", "is caught under {o}"]


def trapped_other(rng):
    g = rng.choice(["arm", "leg", "leg"])
    k = rng.choice([O, O, C, B])
    pred = rng.choice(PRED[k])
    unk = rng.choice(UNKNOWN_LIMB).format(o=rng.choice(OBJ))
    form = rng.random()
    if form < 0.4:
        text, region = f"my {g} {unk} but my other {g} is {pred}", LEFT[g]
    elif form < 0.6:
        text, region = f"one {g} {unk}, the other one is {pred}", LEFT[g]
    elif form < 0.75:
        text, region = f"my {g} {unk}, and the other {g} is {pred}", LEFT[g]
    else:   # sided both times
        s1 = rng.choice(["right", "left"])
        s2 = "left" if s1 == "right" else "right"
        text, region = f"my {s1} {g} {unk} but my {s2} {g} is {pred}", SIDE_REGION[(g, s2)]
    used = set(BOTH[g])
    cl = [(text, [region], k)] + own(rng, rng.choice([0, 0, 1]), used)
    tail = rng.choice(["", " Please.", " Please hurry.", ""])
    return " ".join(cap(t) + "." for t, _, _ in cl) + tail, cl


# ---------------------------------------------------------------- long stories, hands and feet at the end
DOING = ["waiting for my train", "buying a ticket from the machine", "standing under the departure board",
         "sitting on a bench by the platform", "queuing at the barriers", "walking to platform two",
         "getting a sandwich", "looking for my platform", "on the phone to my sister", "helping an old man with his bag"]
EVENT = ["there was a huge bang", "something exploded behind me", "the roof came down", "the walkway collapsed",
         "the whole place shook", "there was a flash and then this bang", "a fireball came across the hall"]
AFTER = ["and I got thrown onto the floor", "and I got thrown backwards over the barrier",
         "and the glass came down like rain", "and everything went black for a bit",
         "and there was smoke everywhere", "and people started screaming and running",
         "and I ended up under a table", "and I think I hit my head on the floor"]
WHEN = ["when I came to", "when I got up", "when I looked down", "after a while", "then I noticed",
        "when the smoke cleared"]


def story(rng):
    used = set()
    end = []
    for _ in range(rng.choice([1, 2, 2, 3])):
        if rng.random() < 0.6:
            g = rng.choice(["arm", "leg"])
            name = rng.choice({"arm": ["hand", "hand", "wrist", "forearm", "fingers"],
                               "leg": ["foot", "foot", "ankle", "shin", "toes"]}[g])
            if BOTH[g] & used:
                continue
            side = rng.choice(["right", "left", None])
            m = (Mention(f"my {side} {name}", [SIDE_REGION[(g, side)]], name in ("fingers", "toes"), name)
                 if side else Mention(f"my {name}", [RIGHT[g]], name in ("fingers", "toes"), name))
            used |= BOTH[g]
            k = G.kind_for(rng, m) if name not in ("fingers", "toes") else rng.choice([O, B, C])
            end.append((f"{m.text} {m.was} {rng.choice(PRED[k])}", m.regions, k))
        else:
            end += G.own_injuries(rng, 1, used)
    if not end:
        return None
    lead = f"I was {rng.choice(DOING)} when {rng.choice(EVENT)}, " + ", ".join(rng.sample(AFTER, rng.choice([1, 1, 2])))
    tail = ", and ".join(t for t, _, _ in end)
    text = cap(f"{lead}, and {rng.choice(WHEN)} {tail}.")
    return text, [(None, None, None)] + end


# ---------------------------------------------------------------- verbal alertness cases
STATE = ["{s} not moving", "{s} bleeding badly", "{s} trapped", "{s} not breathing properly",
         "{s} unconscious", "{s} screaming", "{s} badly burned", "{s} got glass in {p} face"]
HELP = ["please go help", "go and help", "check on", "please help", "help", "see to"]
WHERE = ["by the pillar", "by the stairs", "near the ticket machines", "over there", "under the bench",
         "next to me", "by the kiosk", "on the platform"]


def unhurt_others(rng):
    who, pron = rng.choice(G.OTHERS)
    subj = {"his": "he's", "her": "she's", "their": "they're"}[pron]
    who = rng.choice([who, f"the {rng.choice(['woman', 'man', 'kid', 'boy', 'girl', 'lady'])} {rng.choice(WHERE)}"])
    if who.startswith("the ") and any(w in who for w in ("woman", "lady", "girl")):
        subj, pron = "she's", "her"
    elif who.startswith("the ") and any(w in who for w in ("man", "boy", "kid")):
        subj, pron = "he's", "his"
    me = rng.choice(G.SELF_FINE + ["I'm fine, I'm not hurt", "I'm okay, I'm okay", "I'm not injured",
                                   "don't worry about me, I'm fine"])
    ask = f"{rng.choice(HELP)} {who}, {rng.choice(STATE).format(s=subj, p=pron)}"
    text = f"{cap(me)}, {ask}." if rng.random() < 0.6 else f"{cap(ask)}. {cap(me)}."
    return text, [(text, None, None)]


COMFORT = {
    "attach": ["hold my hand", "please just hold my hand", "don't go", "don't leave me", "stay with me",
               "talk to me", "promise you'll stay", "don't let go", "please don't go", "stay here"],
    "soothe": ["shh", "shhh", "it's okay", "it's okay, it's okay", "breathe, just breathe", "you're okay",
               "calm down, calm down", "it's fine, it's fine", "nearly there"],
    "cold": ["I'm cold", "so cold", "I'm so tired", "mum", "mama", "mummy", "dad", "I want to sleep",
             "so tired", "I'm freezing"],
    "sense": ["stop shouting", "too loud", "it's too loud", "make them stop", "everyone stop",
              "the noise", "turn it off", "stop it", "why is it so loud"],
}


def comfort(rng):
    pool = COMFORT[rng.choice(list(COMFORT))]
    bits = [rng.choice(pool) for _ in range(rng.choice([2, 3, 3, 4]))]
    if rng.random() < 0.3:
        bits.insert(rng.randrange(len(bits) + 1), rng.choice(COMFORT[rng.choice(list(COMFORT))]))
    sep = rng.choice(["... ", ". ", ", ", "... "])
    text = sep.join(bits) + rng.choice(["...", ".", "", "!"])
    return cap(text) if rng.random() < 0.6 else text


BLANK = [" ", "   ", "    ", "\n", " \n", "\t", " \t ", ".", " .", ". ", "..", " ... ", "-", " - "]

CATEGORIES = {  # category: (train, val, builder)
    "side-later": (150, 20, side_later), "lists": (170, 22, lists), "pinned": (60, 10, pinned),
    "aid": (60, 10, aid), "trapped-other": (50, 10, trapped_other), "story": (42, 8, story),
    "unhurt-others": (42, 8, unhurt_others), "comfort": (60, 10, None), "blank": (12, 2, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples_v5_generated.txt")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    existing = {json.loads(x)["response"] for x in re.split(r"\n\s*\n", open("examples_v2.txt").read().strip())}
    for s in ("train", "val", "test"):
        existing |= {e["response"] for e in json.load(open(f"splits/{s}.json"))}
    import mci_test_examples, stress_examples, stress_v2_examples, stress_v4_examples
    stress = [e[2].lower() for e in stress_examples.EXAMPLES + stress_v2_examples.EXAMPLES
              + stress_v4_examples.EXAMPLES + mci_test_examples.EXAMPLES if len(e[2].strip()) > 3]

    seen, out, dropped = set(), [], 0
    for cat, (n_train, n_val, build) in CATEGORIES.items():
        made, blanks = [], list(BLANK)
        rng.shuffle(blanks)
        while len(made) < n_train + n_val:
            if cat == "blank":
                text, verbal, regions, types = blanks.pop(), ABS, "N/A", "N/A"
            elif cat == "comfort":
                text, verbal, regions, types = comfort(rng), AB, "N/A", "N/A"
            else:
                got = build(rng)
                if got is None:
                    continue
                text, cl = got
                if cat not in ("lists", "story") and rng.random() < 0.35:
                    text = G.noisy(rng, text)
                regions, types = labels(cl)
                verbal = N
            if cat != "blank":
                text = re.sub(r"\s+", " ", text).strip()
            if text in existing or text in seen:
                continue
            low = text.lower()
            if len(low.strip()) > 3 and any(difflib.SequenceMatcher(None, low, s).ratio() > 0.8 for s in stress
                                            if abs(len(s) - len(low)) < 0.3 * len(s)):
                dropped += 1
                continue
            seen.add(text)
            e = {"response": text, "verbal_alertness": verbal, "injury_regions": regions,
                 "injury_types": types, "source": f"generated-v5:{cat}"}
            assert verbal != N or (len(regions) == len(types) and len(set(regions)) == len(regions)), e
            made.append(e)
        for i in rng.sample(range(len(made)), n_val):
            made[i]["split"] = "val"
        out += made
    with open(args.out, "w") as f:
        for e in out:
            f.write("{" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}"
                                     for k, v in e.items()) + "}\n\n")
    n_val = sum(e.get("split") == "val" for e in out)
    print(f"wrote {len(out)} examples ({len(out) - n_val} train, {n_val} val) to {args.out}  "
          f"(dropped {dropped} too close to the stress and mass casualty sets)")


if __name__ == "__main__":
    main()
