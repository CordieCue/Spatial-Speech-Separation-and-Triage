"""Score model folders on the held-out hand test (test_cracked.txt), the rover's two-step predict."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch; torch.cuda.set_per_process_memory_fraction(0.08)
import infer, load_hand as H
te = H.load("test_cracked.txt")
for m in sys.argv[1:]:
    t = infer.Triage(m); ok = 0; bad = []
    for e in te:
        L, p = e["label"], t.predict(e["response"])
        r = p["verbal_alertness"] == L["verbal_alertness"] and (L["verbal_alertness"] != "NORMAL" or
            [p["injury_regions"], p["injury_types"]] == [L["injury_regions"], L["injury_types"]])
        ok += r
        if not r: bad.append((e["response"], L, p))
    print(f"== {os.path.basename(m)}: {ok}/{len(te)}")
    for s, L, p in bad:
        print("   x", s); print("      gold", L["verbal_alertness"], L["injury_regions"], L["injury_types"])
        print("      pred", p["verbal_alertness"], p["injury_regions"], p["injury_types"])
    del t; torch.cuda.empty_cache()
