"""Sentence-level misses of each model in its eval_suite folder -> which sentences v18 / v18b lost or gained vs v17."""
import json, os, re, sys
U = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = {"v13": "eval_suite_v13-step4250", "v17": "eval_suite_v17-step1350", "v18": "eval_suite_v18-step1350", "v18b": "eval_suite_v18b-step1200"}

def misses(d):
    d = os.path.join(U, d); out = {}
    for f in ["infer_test", "infer_mci", "infer_mci2", "infer_mci_clean"]:
        t = open(os.path.join(d, f + ".txt")).read()
        for m in re.finditer(r"response: (.*)\n\s*gold: (.*)\n\s*pred: (.*)", t):
            g, p = json.loads(m.group(2)), json.loads(m.group(3))
            out[(f, m.group(1).strip("'\""))] = (g["verbal_alertness"], g["injury_regions"], g["injury_types"]), (p["verbal_alertness"], p["injury_regions"], p["injury_types"])
    for f in ["stress_examples", "stress_v2_examples", "stress_v4_examples"]:
        for r in json.load(open(os.path.join(d, f + "_results.json"))):
            if not (r["verbal_ok"] and (r["gold_verbal"] != "NORMAL" or r["injury_exact"])):
                out[(f, r["response"])] = (r["gold_verbal"], r["gold_pairs"]), (r["verbal"], r["pairs"])
    for f in ["results", "results_round2", "results_round3"]:
        for r in json.load(open(os.path.join(d, "held_out", f + ".json"))):
            if not r["all_ok"]:
                out[("held_" + f, r["response"])] = (r["gt_verbal"], r["gt_regions"], r["gt_types"]), (r["pred_verbal"], r["pred_regions"], r["pred_types"])
    return out

X = {k: misses(v) for k, v in M.items()}
for k, v in X.items(): print(k, "misses", len(v))
for new in ["v18", "v18b"]:
    lost = sorted(set(X[new]) - set(X["v17"])); gained = sorted(set(X["v17"]) - set(X[new]))
    print(f"\n######## {new}: LOST vs v17 = {len(lost)}   GAINED vs v17 = {len(gained)}")
    for tag, keys, src in (("LOST", lost, X[new]), ("GAINED", gained, X["v17"])):
        for k in keys:
            g, p = src[k]
            other = "also lost by v18" if new == "v18b" and k in X["v18"] else ""
            print(f"  {tag} [{k[0]}] {k[1][:170]}  {other}\n       gold {g}\n       {new if tag=='LOST' else 'v17'} {p}")
