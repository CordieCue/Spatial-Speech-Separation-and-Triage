"""Per-sentence predictions of several models on val (490), sound-alike val (60), real takes (59), hand test (40)."""
import json, os, sys
U = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, U); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.cuda.set_per_process_memory_fraction(0.1)
import infer, load_hand as H
V16 = os.path.join(U, "v16_specific", "data")
sets = {"val": json.load(open(os.path.join(U, "splits_v2", "val.json"))),
        "sound_val": [e for e in json.load(open(os.path.join(V16, "injury_val.json"))) if "swapped" in e],
        "real": json.load(open(os.path.join(V16, "test_real.json"))),
        "hand_test": H.load("test_hand.txt")}
out = {}
for m in sys.argv[1:]:
    t = infer.Triage(os.path.join(U, m)); out[m] = {}
    for s, items in sets.items():
        out[m][s] = []
        for e in items:
            L, p = e["label"], t.predict(e["response"])
            ok = p["verbal_alertness"] == L["verbal_alertness"] and (L["verbal_alertness"] != "NORMAL" or L.get("injury_regions") is None
                 or [p["injury_regions"], p["injury_types"]] == [L["injury_regions"], L["injury_types"]])
            out[m][s].append({"response": e["response"], "gold": [L["verbal_alertness"], L.get("injury_regions"), L.get("injury_types")],
                              "pred": [p["verbal_alertness"], p["injury_regions"], p["injury_types"]], "ok": ok})
        print(m, s, sum(r["ok"] for r in out[m][s]), "/", len(items), flush=True)
    del t; torch.cuda.empty_cache()
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_sets_preds_v19.json"), "w"), indent=1)
