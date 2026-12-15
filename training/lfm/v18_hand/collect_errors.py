"""2026-11-09: every mistake of v13 / v17 / v19 on all tests, MINUS gold ABSENT (mic array's job) and MINUS the
deleted kinds (build_v16.why != None: unknown type, part without injury, no injury + part, 'X is fine', self-correction,
red). -> errors_to_learn.txt (one block per sentence: which models miss it, gold, each prediction)."""
import json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__)); U = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(U, "v16_specific"))
from build_v16 import why
import suite_diff as S
ABS = "ABSENT/NOT TESTABLE"
def lab(g):
    if len(g) == 2:                                   # stress: (verbal, pairs)
        v, pairs = g; pairs = pairs or []
        return {"verbal_alertness": v, "injury_regions": [p[0] for p in pairs] or (None if pairs is None else []),
                "injury_types": [p[1] for p in pairs]}
    return {"verbal_alertness": g[0], "injury_regions": g[1] if isinstance(g[1], list) else None,
            "injury_types": g[2] if isinstance(g[2], list) else None}
miss = collections.defaultdict(dict)                  # text -> {model: (set, gold, pred)}
for m, d in [("v13", "eval_suite_v13-step4250"), ("v17", "eval_suite_v17-step1350"), ("v19", "eval_suite_v19-step2500")]:
    for (src, text), (g, p) in S.misses(d).items():
        miss[text][m] = (src, g, p)
P = json.load(open(os.path.join(HERE, "small_sets_preds.json"))); P.update(json.load(open(os.path.join(HERE, "small_sets_preds_v19.json"))))
for full, rows in P.items():
    m = next((k for k in ("v13", "v17", "v19") if f"-{k}-" in full), None)
    if not m: continue
    for s, items in rows.items():
        for r in items:
            if not r["ok"]:
                miss[r["response"]][m] = (s, tuple(r["gold"]), tuple(r["pred"]))
keep, skipped = [], collections.Counter()
for text, d in miss.items():
    g = next(iter(d.values()))[1]
    L = lab(g)
    if L["verbal_alertness"] == ABS: skipped["gold ABSENT (mic array)"] += 1; continue
    w = why({"response": text, "label": L})
    if w: skipped[w] += 1; continue
    keep.append((text, d))
keep.sort(key=lambda x: (-len(x[1]), next(iter(x[1].values()))[0]))
with open(os.path.join(HERE, "errors_to_learn.txt"), "w") as f:
    for text, d in keep:
        g = next(iter(d.values()))[1]
        f.write(f"[{'+'.join(sorted(d))}] ({next(iter(d.values()))[0]}) {text}\n   gold {g}\n")
        for m in sorted(d): f.write(f"   {m:4s} {d[m][2]}\n")
print("mistakes kept to learn from:", len(keep), " by models:", collections.Counter('+'.join(sorted(d)) for _, d in keep))
print("skipped:", dict(skipped))
