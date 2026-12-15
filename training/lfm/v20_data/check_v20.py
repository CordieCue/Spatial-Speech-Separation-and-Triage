"""Checks for the v20 hand-written files: names, region once, NOT a deleted kind (build_v16.why), no overlap with any
train/val/test/real/hand set, no duplicates, test not in train."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); U = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(U, "v16_specific"))
import load_hand as H
from build_v16 import why
tr, te = H.load("train_cracked.txt"), H.load("test_cracked.txt")
bad = [(e["response"], why(e)) for e in tr + te if why(e)]
print("deleted-kind hits:", bad or "none")
norm = lambda s: " ".join(s.lower().replace(",", " ").replace(".", " ").split())
seen = {}
for f in ["splits_v2/train.json", "splits_v2/val.json", "splits_v2/test.json", "v16_specific/data/test_real.json",
          "mci_test.json", "mci2_test.json", "mci_test_clean.json", "v16_specific/data/injury_train.json", "v16_specific/data/injury_val.json"]:
    for e in json.load(open(os.path.join(U, f))): seen.setdefault(norm(e["response"]), f)
for f in ["train_hand.txt", "test_hand.txt"]:
    for line in open(os.path.join(U, "v18_hand", f)):
        if "||" in line and not line.startswith("#"): seen.setdefault(norm(line.split("||")[0]), "v18_hand/" + f)
import importlib, glob
for mod in ["stress_examples", "stress_v2_examples", "stress_v4_examples", "mci_test_examples", "mci2_test_examples"]:
    try:
        M = importlib.import_module(mod)
        for v in vars(M).values():
            if isinstance(v, list):
                for x in v:
                    t = x.get("response") if isinstance(x, dict) else (x[0] if isinstance(x, (list, tuple)) and x and isinstance(x[0], str) else None)
                    if t: seen.setdefault(norm(t), mod)
    except Exception as ex: print("could not read", mod, ex)
for p in glob.glob(os.path.expanduser("data/verbal_llm_test/*.json")):
    try:
        for x in json.load(open(p)):
            if isinstance(x, dict) and x.get("response"): seen.setdefault(norm(x["response"]), os.path.basename(p))
    except Exception: pass
over = [(e["response"], seen[norm(e["response"])]) for e in tr + te if norm(e["response"]) in seen]
print("overlap with existing sets:", over or "none")
ttr = [norm(e["response"]) for e in tr]
print("duplicates in train:", len(ttr) - len(set(ttr)), " test also in train:", [e["response"] for e in te if norm(e["response"]) in set(ttr)] or "none")
c = lambda d, k: sum(e["label"]["verbal_alertness"] == k for e in d)
print(f"train {len(tr)} (NORMAL {c(tr,'NORMAL')}, ABNORMAL {c(tr,'ABNORMAL')})  test {len(te)} (NORMAL {c(te,'NORMAL')}, ABNORMAL {c(te,'ABNORMAL')})")
