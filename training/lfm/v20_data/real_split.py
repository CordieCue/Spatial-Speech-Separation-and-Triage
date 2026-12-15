"""59 real rover takes: right/wrong per model, split by the deleted kinds (build_v16.why) -> kept vs deleted-kind."""
import json, os, sys
U = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, U); sys.path.insert(0, os.path.join(U, "v16_specific"))
import torch; torch.cuda.set_per_process_memory_fraction(0.1)
import infer
from build_v16 import why
real = json.load(open(os.path.join(U, "v16_specific", "data", "test_real.json")))
rows = {}
for m in sys.argv[1:]:
    t = infer.Triage(os.path.join(U, m)); k = [0, 0]; d = [0, 0]
    for e in real:
        L, p = e["label"], t.predict(e["response"])
        ok = p["verbal_alertness"] == L["verbal_alertness"] and (L["verbal_alertness"] != "NORMAL" or L.get("injury_regions") is None or [p["injury_regions"], p["injury_types"]] == [L["injury_regions"], L["injury_types"]])
        b = d if why(e) else k; b[0] += ok; b[1] += 1
        rows.setdefault(e["response"], {})[m] = (ok, p)
    print(f"{m:40s} kept kinds {k[0]}/{k[1]}   deleted kinds {d[0]}/{d[1]}   all {k[0]+d[0]}/{k[1]+d[1]}", flush=True)
    del t; torch.cuda.empty_cache()
print("\nkept-kind takes where the models differ:")
for e in real:
    if why(e): continue
    r = rows[e["response"]]
    if len({v[0] for v in r.values()}) > 1:
        print(" ", e["response"][:120], "| gold", e["label"]["injury_regions"], e["label"]["injury_types"])
        for m, (ok, p) in r.items(): print("     ", "ok " if ok else "BAD", m.split("triage-")[1], p["injury_regions"], p["injury_types"])
