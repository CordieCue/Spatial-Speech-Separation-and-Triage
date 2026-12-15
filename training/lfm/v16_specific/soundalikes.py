"""v16: words Whisper may mishear -> what it may write instead (same label). SEEN = in the real rover transcripts."""
INJURY = {
    "shrapnel":    ["shraffel", "straffle", "shrapple", "scrapnel", "shrapnal", "shramble"],   # SEEN: straffle
    "amputated":   ["amputed", "amputate", "ampitated", "imputated"],
    "laceration":  ["lasceration", "lass ration", "laseration"],
    "fractured":   ["fractioned", "fraction", "fracted"],
    "fracture":    ["fraction", "fractor"],
    "bruised":     ["brewsed", "brewed", "bruce"],
    "bruise":      ["brews", "bruce", "brew"],
    "blistered":   ["blustered", "glistered"],
    "bleeding":    ["breeding", "pleading", "bleating"],
    "gash":        ["gas", "gosh", "cash"],
    "swollen":     ["stolen", "swallen", "swole in"],
    "scalded":     ["scolded", "scaled"],
    "scraped":     ["scrapped", "scrape"],
    "sprained":    ["strained", "sprayed"],
    "punctured":   ["punctuated", "punchered"],
    "severed":     ["several", "savored"],
    "charred":     ["chard", "charged"],
    "burnt":       ["brunt", "burned"],
    "wound":       ["wand", "womb"],
    "broken":      ["broke in", "brogan", "brokin"],
    "dislocated":  ["dis located", "dislocate"],
    "stabbed":     ["stab", "stabs"],
}
BODY = {
    "calf":     ["cough", "cuff", "calve"],
    "thigh":    ["tie", "thy"],
    "ankle":    ["uncle", "angle"],          # "my left uncle is swollen"
    "wrist":    ["risk", "wrists"],
    "chest":    ["chess"],
    "skull":    ["school", "scull"],
    "shoulder": ["solder", "soldier"],
    "forearm":  ["four arm", "for arm"],
    "buttocks": ["but ox", "buttock"],
    "neck":     ["nick"],
    "knee":     ["need", "nee"],
    "hand":     ["and"],                     # "my right and is cut" (only after my/right/left)
    "arm":      ["harm"],                    # "my left harm is burnt" (only after my/right/left)
    "leg":      ["lag"],
    "stomach":  ["stomack", "stomachs"],
}
# not used (too risky: the wrong word is another real body part / feeling): shin -> chin, seared -> scared,
# head -> had, cut -> gut
