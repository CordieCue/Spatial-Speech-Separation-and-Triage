"""Full eval_suite per model, split into: kept kinds (what v20 trains on) / deleted kinds (build_v16.why) / gold ABSENT
(mic array's job). Totals from the suite's own source files; misses from each eval_suite_<model> folder.
Note: infer_*.txt list at most 100 misses per set (--show 100) - fine unless a model misses >100 in one set."""
import json, os, re, sys, collections
U = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(U, "v16_specific"))
from build_v16 import why
ABS = "ABSENT/NOT TESTABLE"
INF = {"infer_test": "splits_v2/test.json", "infer_mci": "mci_test.json", "infer_mci2": "mci2_test.json", "infer_mci_clean": "mci_test_clean.json"}
def cat(text, v, regs, types):
    if v == ABS: return "ABSENT"
    return "deleted" if why({"response": text, "label": {"verbal_alertness": v, "injury_regions": regs, "injury_types": types}}) else "kept"
def items(d):                      # (set, text) -> (category, ok)
    d = os.path.join(U, d); out = {}
    for f, src in INF.items():
        for e in json.load(open(os.path.join(U, src))):
            L = e["label"]; out[(f, e["response"])] = [cat(e["response"], L["verbal_alertness"], L.get("injury_regions"), L.get("injury_types")), True]
        t = open(os.path.join(d, f + ".txt")).read()
        for m in re.finditer(r"response: (.*)\n\s*gold: (.*)\n\s*pred: (.*)", t):
            k = (f, m.group(1).strip("'\""))
            if k in out: out[k][1] = False
            else: print("unmatched", k[1][:60])
    for f in ["stress_examples", "stress_v2_examples", "stress_v4_examples"]:
        for r in json.load(open(os.path.join(d, f + "_results.json"))):
            pairs = r["gold_pairs"] or []
            ok = bool(r["verbal_ok"]) and (r["gold_verbal"] != "NORMAL" or r["injury_exact"] is not False)
            out[(f, r["response"])] = [cat(r["response"], r["gold_verbal"], [p[0] for p in pairs] if r["gold_pairs"] is not None else None, [p[1] for p in pairs]), ok]
    for f in ["results", "results_round2", "results_round3"]:
        for r in json.load(open(os.path.join(d, "held_out", f + ".json"))):
            g = lambda x: x if isinstance(x, list) else None
            out[("held_" + f, r["response"])] = [cat(r["response"], r["gt_verbal"], g(r["gt_regions"]), g(r["gt_types"])), bool(r["all_ok"])]
    return out
for d in sys.argv[1:]:
    X = items(d); c = collections.defaultdict(lambda: [0, 0])
    for (s, _), (k, ok) in X.items(): c[k][0] += ok; c[k][1] += 1; c["all"][0] += ok; c["all"][1] += 1
    print(f"{d:28s} " + "   ".join(f"{k} {c[k][0]}/{c[k][1]} = {100*c[k][0]/c[k][1]:.1f}%" for k in ["kept", "deleted", "ABSENT", "all"]))
