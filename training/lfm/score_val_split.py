"""v19 (2026-11-09): the 490 val sentences split by the v16 removal rules (build_v16.why) -> accuracy on the kinds
v19 was trained on ("kept") vs the kinds removed from its training ("removed: <rule>"), for several model folders.
  python score_val_split.py <model dir> [<model dir> ...]"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "v16_specific"))
import torch; torch.cuda.set_per_process_memory_fraction(0.1)
import common as C, infer
from build_v16 import why
val = json.load(open(os.path.join(HERE, "splits_v2", "val.json")))
for m in sys.argv[1:]:
    t = infer.Triage(m); ok, n = collections.Counter(), collections.Counter()
    for e in val:
        g, p = C.two_step_gold(e["label"]), t.predict(e["response"])
        right = p["verbal_alertness"] == g["verbal_alertness"] if (g["verbal_alertness"] == "NORMAL" and g["injury_regions"] is None) else p == g
        k = why(e) or "kept"
        for key in (k, "ALL"):
            ok[key] += right; n[key] += 1
    print(f"== {os.path.basename(m.rstrip('/'))}")
    for k in ["ALL", "kept"] + sorted(x for x in n if x not in ("ALL", "kept")):
        print(f"   {k:62s} {ok[k]:4d}/{n[k]:<4d}")
    del t; torch.cuda.empty_cache()
