"""v20 dataset (2026-11-09): large dataset (splits_v2/train) MINUS the deleted kinds (build_v16.why) + the 600 Whisper
sound-alikes + v18 hand examples (minus deleted kinds) + v20 cracked-English examples (train_cracked.txt).
-> train_v20.json, val_v20.json (= splits_v2 val minus deleted kinds + the 60 sound-alike val), summary_v20.json."""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); U = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(U, "v16_specific"))
from build_v16 import why
import load_hand as H
import importlib.util
spec = importlib.util.spec_from_file_location("h18", os.path.join(U, "v18_hand", "load_hand.py")); h18 = importlib.util.module_from_spec(spec); spec.loader.exec_module(h18)
large = json.load(open(os.path.join(U, "splits_v2", "train.json")))
sound = [e for e in json.load(open(os.path.join(U, "v16_specific", "data", "injury_train.json"))) if "swapped" in e]
hand18 = h18.load("train_hand.txt")
cracked = H.load("train_cracked.txt")
parts = {"large dataset": large, "Whisper sound-alikes": sound, "v18 hand (left/right, burns)": hand18, "v20 cracked English": cracked}
summary, train = {}, []
for name, d in parts.items():
    k = [e for e in d if not why(e)]
    summary[name] = {"before": len(d), "kept": len(k), "removed": dict(collections.Counter(why(e) for e in d if why(e)))}
    train += k
val = [e for e in json.load(open(os.path.join(U, "splits_v2", "val.json"))) if not why(e)]
val += [e for e in json.load(open(os.path.join(U, "v16_specific", "data", "injury_val.json"))) if "swapped" in e and not why(e)]
held = {e["response"] for e in json.load(open(os.path.join(U, "splits_v2", "test.json")))} | {e["response"] for e in val}
held |= {e["response"] for e in json.load(open(os.path.join(U, "v16_specific", "data", "test_real.json")))}
held |= {e["response"] for e in H.load("test_cracked.txt")} | {e["response"] for e in h18.load("test_hand.txt")}
assert not held & {e["response"] for e in train}, "a val/test sentence is in train"
L = lambda d: dict(collections.Counter(e["label"]["verbal_alertness"] for e in d))
types = collections.Counter(t for e in train if e["label"]["verbal_alertness"] == "NORMAL" for t in (e["label"].get("injury_types") or []))
summary.update(train_total=len(train), train_verbal=L(train), val_total=len(val), val_verbal=L(val), train_injury_types=dict(types))
json.dump(train, open(os.path.join(HERE, "train_v20.json"), "w"), indent=1, ensure_ascii=False)
json.dump(val, open(os.path.join(HERE, "val_v20.json"), "w"), indent=1, ensure_ascii=False)
json.dump(summary, open(os.path.join(HERE, "summary_v20.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
