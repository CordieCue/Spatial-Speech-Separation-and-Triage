#!/usr/bin/env python3
"""Generate extra training examples in the examples_v2.txt format (labels follow its rules).

Covers: no response, abnormal speech, several regions with different types, many ways of
describing each injury type, other people's injuries, self-corrections, negation, old or
hypothetical injuries, figurative speech, questions/hedges, regions whose type is unknown,
clinical shorthand, long stories and messy speech (fillers, stutter, typos, no punctuation).

Labels are computed from the same pieces that build the sentence:
  - only the speaker's own, current injuries of a known type are listed, in order of mention
  - "both X"/plural limbs -> Right then Left, torso -> TorsoFront then TorsoBack
  - a region is listed once, and never gets two types (no convention for that in the data)
  - nothing left -> ["No Region"] / ["No Injury"]
Responses that are too close to the hand-written stress sets are dropped.

  python gen_examples_v3.py --out examples_v3_generated.txt
"""
import argparse
import difflib
import json
import random
import re

H, TF, TB, AR, AL, LR, LL = "Head", "TorsoFront", "TorsoBack", "ArmRight", "ArmLeft", "LegRight", "LegLeft"
O, C, B, A = "Open", "Closed", "Burn", "Amputation"
ABS, AB, N = "ABSENT/NOT TESTABLE", "ABNORMAL", "NORMAL"
SIDE_REGION = {("arm", "right"): AR, ("arm", "left"): AL, ("leg", "right"): LR, ("leg", "left"): LL}


# ---------------------------------------------------------------- body parts
# (name, group, plural, features)  group: head / tf / tb / torso / arm / leg
# features: s = takes an optional side although not a limb, soft = not a bone, joint, amp = can be amputated
PARTS = [
    ("head", "head", 0, ""), ("forehead", "head", 0, "soft"), ("scalp", "head", 0, "soft"),
    ("face", "head", 0, "soft"), ("cheek", "head", 0, "s soft"), ("jaw", "head", 0, "joint"),
    ("chin", "head", 0, ""), ("nose", "head", 0, ""), ("eye", "head", 0, "s soft"),
    ("ear", "head", 0, "s soft"), ("temple", "head", 0, "s soft"), ("skull", "head", 0, ""),
    ("neck", "head", 0, "soft"), ("throat", "head", 0, "soft"), ("lip", "head", 0, "soft"),
    ("eyebrow", "head", 0, "s soft"), ("back of my head", "head", 0, "fixed"),
    ("side of my head", "head", 0, "fixed s"),
    ("chest", "tf", 0, "s"), ("stomach", "tf", 0, "soft"), ("belly", "tf", 0, "soft"),
    ("abdomen", "tf", 0, "soft"), ("ribs", "tf", 1, "s"), ("collarbone", "tf", 0, ""),
    ("sternum", "tf", 0, ""), ("breastbone", "tf", 0, ""), ("gut", "tf", 0, "soft"),
    ("front of my torso", "tf", 0, "fixed soft"),
    ("back", "tb", 0, "s"), ("upper back", "tb", 0, ""), ("lower back", "tb", 0, ""),
    ("spine", "tb", 0, ""), ("tailbone", "tb", 0, ""), ("kidneys", "tb", 1, "soft"),
    ("back of my torso", "tb", 0, "fixed soft"),
    ("torso", "torso", 0, "soft"), ("whole torso", "torso", 0, "soft"), ("trunk", "torso", 0, "soft"),
    ("arm", "arm", 0, "amp"), ("shoulder", "arm", 0, "joint"), ("upper arm", "arm", 0, "amp"),
    ("elbow", "arm", 0, "joint"), ("forearm", "arm", 0, "amp"), ("wrist", "arm", 0, "joint"),
    ("hand", "arm", 0, "amp"), ("palm", "arm", 0, "soft"), ("thumb", "arm", 0, "amp joint"),
    ("fingers", "arm", 1, "amp joint"), ("knuckles", "arm", 1, ""), ("index finger", "arm", 0, "amp"),
    ("pinky", "arm", 0, "amp"), ("bicep", "arm", 0, "soft"),
    ("leg", "leg", 0, "amp"), ("hip", "leg", 0, "joint"), ("thigh", "leg", 0, ""),
    ("knee", "leg", 0, "joint"), ("kneecap", "leg", 0, "joint"), ("shin", "leg", 0, ""),
    ("calf", "leg", 0, "soft"), ("ankle", "leg", 0, "joint"), ("foot", "leg", 0, "amp"),
    ("heel", "leg", 0, ""), ("toes", "leg", 1, "amp"), ("big toe", "leg", 0, "amp"),
]
PLURAL_LIMB = {"arm": "arms", "hand": "hands", "forearm": "forearms", "wrist": "wrists",
               "shoulder": "shoulders", "elbow": "elbows", "leg": "legs", "foot": "feet",
               "knee": "knees", "ankle": "ankles", "thigh": "thighs", "shin": "shins",
               "calf": "calves", "hip": "hips", "palm": "palms"}


class Mention:
    """A body part as it appears in the text, and the regions it stands for (in label order)."""

    def __init__(self, text, regions, plural, part):
        self.text, self.regions, self.plural, self.part = text, regions, plural, part

    @property
    def be(self):
        return "are" if self.plural else "is"

    @property
    def was(self):
        return "were" if self.plural else "was"

    @property
    def it(self):
        return "they're" if self.plural else "it's"


def region_of(group, side):
    if group in ("arm", "leg"):
        return [SIDE_REGION[(group, side)]]
    return {"head": [H], "tf": [TF], "tb": [TB], "torso": [TF, TB]}[group]


def mention(rng, group=None, side=None, want=None, owner="my", allow_both=True):
    """A random body part mention; group/side force where it is, want = feature required."""
    pool = [p for p in PARTS if (group is None or p[1] == group) and (want is None or want in p[3].split())]
    name, g, plural, feat = rng.choice(pool)
    feat = feat.split()
    if g in ("arm", "leg"):
        if allow_both and side is None and name in PLURAL_LIMB and rng.random() < 0.18:
            text = rng.choice([f"both {PLURAL_LIMB[name]}", f"{owner} {PLURAL_LIMB[name]}",
                               f"both {owner} {PLURAL_LIMB[name]}", f"{owner} {PLURAL_LIMB[name]}, both of them"])
            return Mention(text, region_of(g, "right") + region_of(g, "left"), True, name)
        side = side or rng.choice(["right", "left"])
        return Mention(f"{owner} {side} {name}", region_of(g, side), plural, name)
    if "fixed" in feat:
        return Mention(f"the {name}".replace(" my ", f" {owner} "), region_of(g, None), plural, name)
    if "s" in feat and rng.random() < 0.3:
        s = rng.choice(["right", "left"])
        text = f"the {s} side of {owner} {name}" if name in ("chest", "back", "ribs") else f"{owner} {s} {name}"
        return Mention(text, region_of(g, None), plural, name)
    return Mention(f"{owner} {name}", region_of(g, None), plural, name)


# ---------------------------------------------------------------- injury descriptions
PRED = {  # "<part> is ___"
    O: ["cut", "cut open", "bleeding", "bleeding badly", "gashed open", "sliced open", "torn open",
        "split open", "scraped raw", "ripped open", "lacerated", "punctured", "pouring blood",
        "all cut up", "bleeding through my clothes", "covered in cuts", "slashed", "oozing blood",
        "torn up and bleeding", "skinned raw", "gouged", "bleeding everywhere", "pierced"],
    C: ["broken", "fractured", "cracked", "snapped", "shattered", "bruised", "badly bruised", "swollen",
        "swollen and purple", "black and blue", "bruised and swollen", "crushed but not bleeding",
        "bent the wrong way", "swollen up like a balloon", "deformed", "busted but the skin isn't broken",
        "all purple", "puffed up and tender to touch"],
    B: ["burned", "burnt", "scalded", "scorched", "blistered", "charred", "badly burned", "covered in blisters",
        "seared", "raw and blistered from the fire", "burned from the explosion", "melted from the heat",
        "red and blistering", "burned black", "peeling from the burn", "singed and blistered"],
    A: ["gone", "missing", "blown off", "severed", "cut off", "torn off", "amputated", "not there anymore",
        "ripped off", "completely gone", "sheared off", "taken off by the blast"],
}
SOFT_CLOSED = ["bruised", "badly bruised", "swollen", "black and blue", "bruised and swollen", "all purple",
               "swollen and purple", "puffed up and tender to touch"]
JOINT_CLOSED = ["sprained", "dislocated", "twisted and swollen", "popped out of place", "out of its socket"]
NOUN = {  # "I have a ___ on my <part>"
    O: ["cut", "deep cut", "gash", "laceration", "puncture wound", "stab wound", "gunshot wound",
        "bullet wound", "open wound", "bite wound", "shrapnel wound", "nasty scrape", "ragged tear",
        "slice", "big open gash", "hole", "wound that won't stop bleeding"],
    C: ["bruise", "huge bruise", "fracture", "break", "lump", "bump", "contusion", "hematoma", "goose egg",
        "closed fracture", "swollen lump", "hairline fracture"],
    B: ["burn", "chemical burn", "electrical burn", "bad burn", "acid burn", "steam burn", "scald",
        "second-degree burn", "third-degree burn", "flash burn", "blistering burn"],
}
VERB = {  # "I ___ my <part>"
    O: ["cut", "sliced", "gashed", "tore open", "split open", "slashed", "punctured"],
    C: ["broke", "fractured", "bruised", "cracked", "snapped", "smashed"],
    B: ["burned", "scalded", "scorched", "singed"],
    A: ["lost"],
}
CAUSE = {  # sentence with {p} = part mention, {be}
    O: ["there's glass sticking out of {p}", "a nail went through {p}", "I got shot in {p}",
        "I got stabbed in {p}", "a dog bit {p} and it's bleeding", "shrapnel tore into {p}",
        "a piece of metal is stuck in {p}", "something sharp ripped {p} open", "a branch impaled {p}",
        "a bullet went through {p}", "there's a shard of wood stuck in {p}", "blood is gushing from {p}",
        "the knife went into {p}"],
    C: ["the bone in {p} snapped", "a beam fell on {p} and it's swollen but not cut",
        "{p} got slammed in the door and {be} all bruised", "I landed on {p} and broke it",
        "I heard a crack in {p}", "a rock hit {p} and left a big lump", "{p} took a hit and {be} swollen up",
        "the car door crushed {p}, no blood but {it} swollen"],
    B: ["boiling water spilled on {p}", "acid splashed on {p}", "the fire got {p}",
        "a live wire burned {p}", "hot oil splashed all over {p}", "steam scalded {p}",
        "chemicals ate into the skin on {p}", "the flames caught {p}", "molten metal dripped on {p}",
        "the engine exhaust burned {p}", "the flare went off against {p}"],
    A: ["the blast took {p} clean off", "{p} got caught in the machine and {be} gone",
        "I lost {p} in the explosion", "the blade took off {p}", "the mine blew off {p}"],
}
HEDGE = ["I think", "I'm pretty sure", "maybe", "it feels like", "probably", "I guess", "looks like"]


def injury_clause(rng, m, kind, owner_pronoun="my"):
    """One sentence saying that mention m has an injury of type kind."""
    feat = next(p[3] for p in PARTS if p[0] == m.part).split()
    style = rng.random()
    if kind == C and m.part in [p[0] for p in PARTS if "joint" in p[3]] and rng.random() < 0.35:
        return f"{m.text} {m.be} {rng.choice(JOINT_CLOSED)}"
    if kind == C and ("soft" in feat or m.part in ("head", "eye")):
        return f"{m.text} {m.be} {rng.choice(SOFT_CLOSED)}"
    if style < 0.5 or (kind == A and style < 0.7):
        pred = rng.choice(PRED[kind])
        if rng.random() < 0.12:
            return f"{rng.choice(HEDGE)} {m.text} {m.be} {pred}"
        return f"{m.text} {m.be} {pred}"
    if style < 0.68 and kind in NOUN and not m.plural:
        n = rng.choice(NOUN[kind])
        art = "an" if n[0] in "aeiou" else "a"
        prep = "in" if any(w in n for w in ("puncture", "stab", "gunshot", "bullet", "hole", "shrapnel")) else "on"
        return rng.choice([f"I have {art} {n} {prep} {m.text}", f"there's {art} {n} {prep} {m.text}",
                           f"I've got {art} {n} {prep} {m.text}", f"I got {art} {n} {prep} {m.text}"])
    if style < 0.82:
        return f"I {rng.choice(VERB[kind])} {m.text}"
    return rng.choice(CAUSE[kind]).format(p=m.text, be=m.be, it=m.it)


def kind_for(rng, m):
    kinds = [O, C, B] + ([A] if any(m.part == p[0] and "amp" in p[3] for p in PARTS) else [])
    return rng.choice(kinds) if A not in kinds or rng.random() > 0.25 else A


# ---------------------------------------------------------------- distractor clauses (no label)
DEBRIS = ["the rubble", "a beam", "the car", "debris", "the wall", "a slab", "the seat", "the truck",
          "a fallen door", "the dashboard", "the desk", "a pile of bricks"]
UNKNOWN = ["{p} hurts", "{p} really hurts", "{p} aches", "{p} is killing me", "I can't feel {p}",
           "{p} {be} numb", "{p} {be} pinned under {d}", "{p} {be} trapped under {d}, I can't check {it_o}",
           "{p} {be} stuck and I can't see {it_o}", "something's wrong with {p} but I don't know what",
           "I can't move {p}", "{p} feel{s} weird", "{p} {be} throbbing", "{p} {be} under {d}, I can't tell how bad",
           "I can't tell what's wrong with {p}", "{p} {be} tingling", "{p} {be} sore",
           "I can't see {p} to check", "{p} {be} wedged under {d}", "there's pressure on {p}",
           "{p} {be} crushed under {d}, I can't feel anything", "{p} might be hurt, I can't tell"]
FINE = ["{p} {be} fine", "{p} {be} okay", "nothing wrong with {p}", "{p} {be} not hurt", "{p} seem{s} fine",
        "no injuries to {p}", "{p} {be} unhurt", "{p} {be} untouched", "{p} {be} all right",
        "{p} {be} perfectly fine", "{p} {be} good", "{p} {be} normal"]
OTHERS = [("my buddy", "his"), ("my friend", "her"), ("the guy next to me", "his"), ("the woman beside me", "her"),
          ("my son", "his"), ("my daughter", "her"), ("my wife", "her"), ("my husband", "his"),
          ("the driver", "his"), ("my partner", "their"), ("the kid", "his"), ("another soldier", "his"),
          ("the man over there", "his"), ("my brother", "his"), ("my sister", "her"), ("the old lady", "her"),
          ("my coworker", "her"), ("the medic", "his"), ("the passenger", "their"), ("my dad", "his"),
          ("my mom", "her"), ("the pilot", "his"), ("my squad leader", "his")]
SELF_FINE = ["I'm fine", "I'm okay", "I'm not hurt", "not a scratch on me", "I'm alright", "I'm unhurt",
             "nothing happened to me", "I'm fine myself", "me, I'm okay", "I didn't get hurt"]
NONE_ALL = ["I'm fine, nothing hurts", "no injuries, just shaken up", "I'm not hurt at all", "I'm okay, just scared",
            "not a scratch on me", "I'm fine, just cold", "nothing's wrong with me", "I don't think I'm injured",
            "I'm okay, really", "no injuries that I can see", "I'm fine, just a little dizzy",
            "everything seems fine", "I'm just shaken up, I'm not hurt", "I checked myself, I'm fine",
            "I'm good, help the others", "nothing's broken, nothing's bleeding, I'm alright",
            "I'm not injured, just exhausted", "I feel okay, just really thirsty"]
FIGURATIVE = ["my heart is broken", "I'm broken inside", "I'm dying here", "my nerves are shot", "I'm falling apart",
              "this is killing me", "I'm losing my mind", "my pride is hurt", "I'm a wreck",
              "my spirit is crushed", "my head is spinning"]
STORY = ["A wall fell on me.", "The roof came down.", "We hit a mine.", "The car rolled over.",
         "I fell off the scaffolding.", "There was an explosion in the kitchen.", "The bus crashed into a truck.",
         "I got caught in the fire.", "The building shook and everything collapsed.", "We were ambushed.",
         "I slipped on the stairs.", "The tank exploded next to us.", "A tree came down on the tent.",
         "I was thrown from the motorbike.", "The ceiling collapsed during the quake.",
         "We were driving when a truck hit us from the side.", "A grenade went off near me.",
         "I was hit by a car while crossing.", "The boiler blew up.", "The crowd pushed me down."]
PLEA = ["please help", "hurry", "please hurry", "help me", "oh god", "it hurts so much", "I'm scared",
        "please", "get me out of here", "I need a medic", "somebody help"]


def other_clause(rng):
    who, pron = rng.choice(OTHERS)
    m = mention(rng, owner=pron, allow_both=False)
    k = kind_for(rng, m)
    pred = rng.choice(PRED[k])
    form = rng.random()
    if form < 0.5:
        return f"{who}'s {m.text.split(' ', 1)[1]} {m.be} {pred}"
    if form < 0.75 and k != A and not m.plural:
        n = rng.choice(NOUN[k]); art = "an" if n[0] in "aeiou" else "a"
        return f"{who} has {art} {n} on {m.text}"
    if form < 0.9:
        return f"{who} {rng.choice(VERB[k])} {m.text}"
    return f"check on {who}, {m.text} {m.be} {pred}"


def nonlabel_clause(rng, used, kind):
    """A clause that mentions a body part but adds no label; avoids regions in used."""
    for _ in range(30):
        m = mention(rng, allow_both=False)
        if not set(m.regions) & used:
            break
    else:
        return None, set()
    fmt = dict(p=m.text, be=m.be, s="" if m.plural else "s", d=rng.choice(DEBRIS), it_o="them" if m.plural else "it")
    if kind == "unknown":
        return rng.choice(UNKNOWN).format(**fmt), set(m.regions)
    if kind == "fine":
        return rng.choice(FINE).format(**fmt), set(m.regions)
    k = kind_for(rng, m)
    if kind == "negated":
        pred = rng.choice(PRED[k] if k != A else ["gone", "missing"])
        return rng.choice([f"{m.text} {'aren' if m.plural else 'isn'}'t {pred}", f"{m.text} {m.be} not {pred}",
                           f"{m.text} {'aren' if m.plural else 'isn'}'t {pred} at all"]), set(m.regions)
    if kind == "old":
        verb = rng.choice(VERB[k]) if k != A else "hurt"
        return rng.choice([f"I {verb} {m.text} {rng.choice(['last year', 'years ago', 'as a kid', 'two summers ago'])}, "
                           f"it healed fine",
                           f"the scar on {m.text} is old", f"I had surgery on {m.text} last year, that's old",
                           f"if {m.text} {m.was} {rng.choice(PRED[k])} I'd know, and {m.it} not",
                           f"I'm worried {m.text} might get infected later",
                           f"the cast on {m.text} is from an old break"]), set(m.regions)
    if kind == "question":
        return rng.choice([f"is {m.text} bleeding? I can't look", f"can someone check {m.text}? I can't see it",
                           f"is something wrong with {m.text}?", f"does {m.text} look bad? I can't tell"]), set(m.regions)
    raise ValueError(kind)


# ---------------------------------------------------------------- labelled own injuries
def own_injuries(rng, n, used):
    """n clauses with labelled injuries on distinct regions. Returns [(text, regions, kind)]."""
    out = []
    for _ in range(n):
        for _ in range(40):
            m = mention(rng)
            if not set(m.regions) & used:
                break
        else:
            break
        k = kind_for(rng, m)
        if k == A and m.part not in [p[0] for p in PARTS if "amp" in p[3]]:
            k = O
        used |= set(m.regions)
        out.append((injury_clause(rng, m, k), m.regions, k))
    return out


def correction_clause(rng, used):
    """A self-correction; the label is the corrected version."""
    form = rng.random()
    for _ in range(40):
        g = rng.choice(["arm", "leg"])
        side = rng.choice(["right", "left"])
        other = "left" if side == "right" else "right"
        name = rng.choice([p[0] for p in PARTS if p[1] == g and not p[2]])
        reg = SIDE_REGION[(g, side)]
        if reg not in used:
            break
    else:
        return None
    m = Mention(f"my {side} {name}", [reg], False, name)
    k = kind_for(rng, m)
    pred = rng.choice(PRED[k])
    if form < 0.3:      # side flip
        text = rng.choice([f"my {other}... no, my {side} {name} is {pred}",
                           f"my {other} {name}, no wait, my {side} {name} is {pred}",
                           f"it's not my {other} {name}, it's my {side} {name} that's {pred}",
                           f"my {other} {name} is {pred}, sorry, I mean my {side} {name}",
                           f"no, not my {other} {name}, my {side} {name} is the one that's {pred}"])
        used.add(reg)
        return text, [reg], k
    if form < 0.55:     # region switch to another group
        for _ in range(40):
            m2 = mention(rng, allow_both=False)
            if not set(m2.regions) & (used | {reg}):
                break
        else:
            return None
        k2 = kind_for(rng, m2)
        p2 = rng.choice(PRED[k2])
        text = rng.choice([f"{m.text} is {p2}, wait, no, it's {m2.text}",
                           f"{m.text} is {p2}... sorry, I mean {m2.text}",
                           f"{m.text}... no, {m2.text} {m2.be} {p2}"])
        used |= set(m2.regions)
        return text, m2.regions, k2
    # type change on the same part
    k2 = rng.choice([x for x in (O, C, B) if x != k])
    p1 = rng.choice(PRED[k] if k != A else PRED[C])
    p2 = rng.choice(PRED[k2])
    text = rng.choice([f"I thought {m.text} was {p1} but it's actually {p2}",
                       f"{m.text} is {p1}, no wait, it's {p2}",
                       f"{m.text} isn't {p1}, it's {p2}",
                       f"{m.text} is not {p1}, just {p2}",
                       f"at first I thought {m.text} was {p1}, but no, it's {p2}"])
    used.add(reg)
    return text, [reg], k2


# ---------------------------------------------------------------- assembling a response
FILLERS = ["uh", "um", "uhh", "like", "ah", "erm"]


def noisy(rng, text):
    style = rng.random()
    if style < 0.35:    # spoken: lowercase, no punctuation, fillers, stutter
        words = re.sub(r"[.,!?;]", "", text.lower()).split()
        out = []
        for w in words:
            if rng.random() < 0.07:
                out.append(rng.choice(FILLERS))
            out.append(w)
            if rng.random() < 0.04:
                out.append(w)
        return " ".join(out)
    if style < 0.6:     # typos
        def typo(w):
            if len(w) < 5 or rng.random() > 0.12:
                return w
            i = rng.randrange(1, len(w) - 1)
            return rng.choice([w[:i] + w[i + 1:], w[:i] + w[i + 1] + w[i] + w[i + 2:], w[:i] + w[i] + w[i:]])
        return " ".join(typo(w) for w in text.split())
    if style < 0.7:
        return text.upper()
    if style < 0.85:    # pleas mixed in
        parts = text.split(". ")
        parts.insert(rng.randrange(len(parts)), rng.choice(PLEA).capitalize())
        return ". ".join(parts)
    return text


def join(rng, clauses):
    clauses = [c[0].upper() + c[1:] for c in clauses]
    if len(clauses) > 1 and rng.random() < 0.3:
        return ", and ".join([clauses[0]] + [c[0].lower() + c[1:] for c in clauses[1:]]) + "."
    return ". ".join(clauses) + "."


def normal_example(rng, cat):
    used = set()
    labelled, extra = [], []     # labelled: (text, regions, kind)
    if cat == "multi":
        labelled = own_injuries(rng, rng.choice([1, 2, 2, 3, 3, 4, 5]), used)
        for kind in rng.sample(["unknown", "fine", "fine", "negated"], rng.choice([0, 0, 1, 1, 2])):
            t, r = nonlabel_clause(rng, used, kind)
            if t:
                extra.append(t); used |= r
    elif cat == "many":
        labelled = own_injuries(rng, rng.choice([5, 6, 7, 7]), used)
        for _ in range(rng.choice([0, 1])):
            t, r = nonlabel_clause(rng, used, "fine")
            if t:
                extra.append(t); used |= r
    elif cat == "unknown":
        labelled = own_injuries(rng, rng.choice([0, 1, 1, 2, 3]), used)
        for _ in range(rng.choice([1, 1, 2, 3])):
            t, r = nonlabel_clause(rng, used, "unknown")
            if t:
                extra.append(t); used |= r
    elif cat == "others":
        labelled = own_injuries(rng, rng.choice([0, 0, 1, 1, 2]), used)
        extra = [other_clause(rng) for _ in range(rng.choice([1, 1, 2]))]
        if not labelled:
            extra.append(rng.choice(SELF_FINE))
        if rng.random() < 0.15 and not labelled:  # someone else reports on the speaker
            m = mention(rng, allow_both=False)
            k = kind_for(rng, m)
            who = rng.choice(["my friend says", "the medic said", "my buddy told me", "they told me"])
            labelled = [(f"{who} {m.text} {m.be} {rng.choice(PRED[k])}", m.regions, k)]
            extra = [other_clause(rng)] if rng.random() < 0.5 else []
    elif cat == "correction":
        c = correction_clause(rng, used)
        labelled = ([c] if c else []) + own_injuries(rng, rng.choice([0, 0, 1, 2]), used)
    elif cat == "negation":
        labelled = own_injuries(rng, rng.choice([0, 1, 1, 2]), used)
        for _ in range(rng.choice([1, 1, 2])):
            t, r = nonlabel_clause(rng, used, "negated")
            if t:
                extra.append(t); used |= r
    elif cat == "time":
        labelled = own_injuries(rng, rng.choice([0, 1, 1, 2]), used)
        t, r = nonlabel_clause(rng, used, rng.choice(["old", "old", "question"]))
        if t:
            extra.append(t); used |= r
        if rng.random() < 0.4:
            extra.append(rng.choice(FIGURATIVE))
    elif cat == "none":
        extra = [rng.choice(NONE_ALL)]
        if rng.random() < 0.4:
            extra.append(rng.choice(FIGURATIVE))
        if rng.random() < 0.3:
            t, r = nonlabel_clause(rng, used, rng.choice(["fine", "unknown"]))
            if t:
                extra.append(t)
    elif cat == "hedge-question":
        m = mention(rng, allow_both=False)
        k = kind_for(rng, m)
        pred = rng.choice(PRED[k])
        q = rng.choice([f"can you check {m.text}? I think {m.it} {pred}", f"is that blood? yeah, {m.text} {m.be} {pred}",
                        f"I'm pretty sure {m.text} {m.be} {pred}", f"look at {m.text}, I think {m.it} {pred}",
                        f"what's that on {m.text}? oh, {m.it} {pred}"])
        used |= set(m.regions)
        labelled = [(q, m.regions, k)] + own_injuries(rng, rng.choice([0, 1]), used)
    clauses = [(t, r, k) for t, r, k in labelled] + [(t, None, None) for t in extra]
    rng.shuffle(clauses)
    # a labelled clause repeated later does not add a label
    if labelled and rng.random() < 0.08:
        t = rng.choice(labelled)[0]
        clauses.append((rng.choice(["did I say ", "again, ", "I said "]) + t, None, None))
    regions, types = [], []
    for t, r, k in clauses:
        if r:
            for x in r:
                regions.append(x); types.append(k)
    text = join(rng, [t for t, _, _ in clauses])
    if cat == "many" or rng.random() < 0.25:
        text = " ".join(rng.sample(STORY, rng.choice([1, 1, 2]))) + " " + text
    text = noisy(rng, text)
    if not regions:
        regions, types = ["No Region"], ["No Injury"]
    return text, regions, types


def shorthand_example(rng):
    parts = {
        "arm": ["humerus", "forearm", "radius", "ulna", "wrist", "hand", "shoulder", "elbow", "upper extremity", "thumb"],
        "leg": ["femur", "tibia", "fibula", "knee", "ankle", "foot", "thigh", "shin", "lower extremity", "hip"],
        "head": ["scalp", "forehead", "face", "skull", "occipital region", "jaw", "nose", "neck", "orbit"],
        "tf": ["chest wall", "anterior chest", "abdomen", "ribs", "sternum", "clavicle"],
        "tb": ["lumbar spine", "thoracic spine", "lower back", "upper back", "flank, posterior"],
    }
    words = {O: ["lac", "laceration to", "GSW to", "puncture wound,", "abrasions to", "stab wound to", "open wound,"],
             C: ["fx", "Fx", "suspected fracture of", "contusion to", "closed fx", "swelling and deformity,", "dislocated"],
             B: ["burns to", "partial-thickness burn,", "full-thickness burn,", "2nd degree burn to", "chemical burn to"],
             A: ["traumatic amputation of", "amputation,", "amp"]}
    used, items, regions, types = set(), [], [], []
    for _ in range(rng.choice([1, 2, 2, 3, 3, 4])):
        g = rng.choice(list(parts))
        side = rng.choice(["R", "L", "right", "left", "rt", "lt"])
        sname = "right" if side.lower().startswith("r") else "left"
        if g in ("arm", "leg"):
            reg = [SIDE_REGION[(g, sname)]]
            if rng.random() < 0.12:
                reg, side = region_of(g, "right") + region_of(g, "left"), "bilateral"
        else:
            reg = region_of(g, None)
        if set(reg) & used:
            continue
        k = rng.choice([O, C, B] + ([A] if g in ("arm", "leg") and side != "bilateral" else []))
        p = rng.choice({"arm": ["hand", "thumb", "forearm", "fingers"],
                        "leg": ["foot", "leg below the knee", "toes", "big toe"]}[g] if k == A else parts[g])
        sp = f"{side} {p}" if g in ("arm", "leg") else p
        if side == "bilateral" and g in ("arm", "leg"):
            sp = f"bilateral {'lower' if g == 'leg' else 'upper'} extremities"
        items.append(f"{rng.choice(words[k])} {sp}")
        used |= set(reg)
        regions += reg; types += [k] * len(reg)
    lead = rng.choice(["", "", "Pt reports ", "Patient states ", "Self-report: ", "Medic here, my own injuries: "])
    sep = rng.choice([", ", "; ", ". "])
    text = lead + sep.join(items) + "."
    return text, regions or ["No Region"], types or ["No Injury"]


def absent_example(rng):
    act = ["blinks", "stares", "groans", "coughs", "breathes heavily", "looks around", "turns away", "shivers",
           "moans", "sighs", "closes eyes", "opens mouth", "gasps", "trembles", "nods", "shakes head",
           "tries to speak", "lies still", "winces", "squeezes eyes shut", "points at chest", "gurgles"]
    tail = ["no words", "says nothing", "no answer", "no response", "no verbal response", "silent",
            "doesn't answer", "no reply", "nothing audible"]
    plain = ["[no response]", "[silence]", "[nothing]", "[unresponsive]", "[no answer]", "...", "", "(silence)",
             "(no response)", "[no audible response]", "[long silence]", "[does not answer]",
             "[no speech detected]", "[silent]", "[unconscious]", "[no words]", "…", "[pause]",
             "[no reply after asking twice]", "[patient does not respond]", "[nothing heard]", "*silence*"]
    if rng.random() < 0.45:
        return rng.choice(plain)
    a = rng.choice(act)
    if rng.random() < 0.3:
        a += " and " + rng.choice(act)
    return f"[{a}, {rng.choice(tail)}]"


def abnormal_example(rng):
    """Speech with no usable content, following the dataset's ABNORMAL definition."""
    sounds = ["aaah", "ohhh", "nnngh", "ughh", "mmm", "hhh", "ow", "ahhh", "ngh", "uhhh", "ooh", "mmph", "argh"]
    irrelevant = ["The bus is late again.", "Did anyone feed the cat?", "I need to finish the report by Monday.",
                  "Where did I park the car?", "Is it raining outside?", "My mom makes the best soup.",
                  "The game starts at seven.", "Why is the sky so orange?", "Can I go home now? I have class.",
                  "Who moved my keys?", "I was going to buy milk.", "Tell my boss I'll be late.",
                  "The lights are singing.", "Is it Tuesday or Thursday?", "We have to get the kids from school."]
    confused = ["Where am I?", "What happened?", "Who are you people?", "Why is everyone shouting?",
                "I don't know what's going on.", "What day is it?", "Is this a dream?", "Where's my mom?"]
    pleas = ["Help!", "Please, please!", "Somebody help!", "Help me, please!", "Oh god, oh god!", "No, no, no!"]
    r = rng.random()
    if r < 0.25:
        return ", ".join(rng.choice(sounds) for _ in range(rng.randint(2, 5))) + rng.choice([".", "!", "...", ""])
    if r < 0.45:
        return " ".join(rng.sample(irrelevant, rng.choice([1, 2])))
    if r < 0.6:
        return " ".join(rng.sample(confused, rng.choice([1, 2, 3])))
    if r < 0.72:
        return " ".join(rng.sample(pleas, rng.choice([1, 2, 3])))
    if r < 0.84:
        words = ["banana", "telephone", "purple", "window", "seven", "river", "the car", "blue", "candle",
                 "Tuesday", "the dog", "spoon", "mountain", "clock", "orange"]
        return "... ".join(rng.sample(words, rng.randint(2, 4))) + "..."
    # confused speech that also mentions an injury (labelled ABNORMAL in the existing data)
    m = mention(rng, allow_both=False)
    return f"{rng.choice(confused)} {rng.choice(['Why is', 'Is', 'Since when is'])} {m.text} {rng.choice(['hurt', 'bleeding', 'like that'])}? {rng.choice(confused)}"


CATEGORIES = {  # category: number of examples
    "multi": 700, "many": 220, "unknown": 300, "others": 330, "correction": 260, "negation": 200,
    "time": 170, "none": 160, "hedge-question": 120, "shorthand": 140, "absent": 260, "abnormal": 180,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples_v3_generated.txt")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    existing = set()
    for line in open("examples_v2.txt").read().split("\n\n"):
        if line.strip():
            existing.add(json.loads(line)["response"])
    for s in ("train", "val", "test"):
        existing |= {e["response"] for e in json.load(open(f"splits/{s}.json"))}
    import stress_examples, stress_v2_examples
    stress = [e[2].lower() for e in stress_examples.EXAMPLES + stress_v2_examples.EXAMPLES if len(e[2]) > 3]

    seen, out, dropped = set(), [], 0
    for cat, n in CATEGORIES.items():
        made = 0
        while made < n:
            if cat == "absent":
                text, verbal, regions, types = absent_example(rng), ABS, "N/A", "N/A"
            elif cat == "abnormal":
                text, verbal, regions, types = abnormal_example(rng), AB, "N/A", "N/A"
            else:
                text, regions, types = shorthand_example(rng) if cat == "shorthand" else normal_example(rng, cat)
                verbal = N
            if text in existing or (text in seen and cat != "absent"):
                continue
            low = text.lower()
            if len(low) > 3 and any(difflib.SequenceMatcher(None, low, s).ratio() > 0.8 for s in stress
                                    if abs(len(s) - len(low)) < 0.3 * len(s)):
                dropped += 1
                continue
            seen.add(text)
            e = {"response": text, "verbal_alertness": verbal, "injury_regions": regions,
                 "injury_types": types, "source": f"generated-v3:{cat}"}
            assert verbal != N or (len(regions) == len(types) and len(set(regions)) == len(regions)), e
            out.append(e)
            made += 1
    with open(args.out, "w") as f:
        for e in out:
            # same layout as examples.txt: one key per line, blank line between examples
            f.write("{" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}"
                                     for k, v in e.items()) + "}\n\n")
    print(f"wrote {len(out)} examples to {args.out}  (dropped {dropped} too close to the stress sets)")


if __name__ == "__main__":
    main()
