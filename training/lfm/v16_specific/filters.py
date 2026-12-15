"""v16 (2026-11-07, the user): the hard NORMAL examples out - 'X is fine' negations and unknown-type injuries
(trapped / pinned / stuck / numb / only hurting). A no-injury NORMAL stays only when it names no body part."""
import re
NEG = re.compile(r"\b(fine|okay|ok|untouched|uninjured|unhurt|unharmed|normal|all right|alright|intact|unscathed|"
                 r"undamaged|spared|unaffected|not hurt|not injured|no injur\w*|nothing wrong|no problem|good)\b", re.I)
UNK = re.compile(r"\b(trapped|pinned|stuck|numb|can'?t feel|cannot feel|can'?t move|cannot move|tingl\w*|"
                 r"crushed under|under (the )?(rubble|debris)|wedged|caught)\b", re.I)
GROUP = {  # body-part words -> the coarse region group of the labels
    "head": r"head|forehead|face|scalp|skull|neck|eyes?|ears?|nose|jaw|cheeks?|chin|mouth|lips?|temple|throat",
    "torso": r"chest|stomach|belly|abdomen|tummy|spine|ribs?|torso|buttocks?|butt|pelvis|waist|back",
    "arm": r"arms?|hands?|wrists?|elbows?|fingers?|forearms?|shoulders?|palms?|thumbs?|biceps?",
    "leg": r"legs?|knees?|foot|feet|ankles?|thighs?|calf|calves|shins?|toes?|heels?|hips?",
}
GROUP_RE = {g: re.compile(rf"\b({w})\b", re.I) for g, w in GROUP.items()}
OF_REGION = {"Head": "head", "TorsoFront": "torso", "TorsoBack": "torso", "ArmRight": "arm", "ArmLeft": "arm",
             "LegRight": "leg", "LegLeft": "leg"}


def mentioned(text):
    t = re.sub(r"\b(come|go|get|got|went|fell|lying|lie|laid|on|my) back\b(?! (is|has|hurts|of))", " ", text, flags=re.I)
    return {g for g, r in GROUP_RE.items() if r.search(t)}


def why_out(e):
    """None = keep; else the reason the example goes."""
    L = e["label"]
    if L["verbal_alertness"] != "NORMAL":
        return None                                   # ABNORMAL / ABSENT: kept as they are (the user)
    r, regs = e["response"], L.get("injury_regions")
    if UNK.search(r):
        return "unknown type (trapped / numb / stuck)"
    labelled = {OF_REGION[x] for x in regs or [] if x in OF_REGION}
    named = mentioned(r)
    if regs is None:                                  # no injury labels (trains the verbal step only)
        return "negation ('X is fine')" if NEG.search(r) and named else None
    if regs == ["No Region"]:
        if named:
            return "no injury but a body part named (negation / pain only)"
        return None
    if NEG.search(r):
        return "negation ('X is fine')"
    if named - labelled:
        return "a body part named without a known injury (pain only / negation)"
    return None
