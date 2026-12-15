"""Parse the hand-written v18 examples (train_hand.txt / test_hand.txt) -> dataset items; checks only, no generation."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REG = ["Head", "TorsoFront", "TorsoBack", "ArmRight", "ArmLeft", "LegRight", "LegLeft"]
TYP = ["Amputation", "Open", "Closed", "Burn"]
Q = ("What is your condition, describe any injuries you have on your head, torso, arms, or legs. "
     "Be specific about the location and nature of the injury")


def load(name):
    out = []
    for n, line in enumerate(open(os.path.join(HERE, name)), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        text, lab = [x.strip() for x in line.split("||")]
        if lab == "ABNORMAL":
            L = {"verbal_alertness": "ABNORMAL", "injury_regions": [], "injury_types": []}
        else:
            pairs = [p.strip().split(":") for p in lab.split(",")]
            regs, typs = [r for r, _ in pairs], [t for _, t in pairs]
            assert all(r in REG for r in regs) and all(t in TYP for t in typs), (name, n, line)
            assert len(set(regs)) == len(regs), ("region twice", name, n, line)
            L = {"verbal_alertness": "NORMAL", "injury_regions": regs, "injury_types": typs}
        out.append({"question": Q, "response": text, "label": L, "hand": name})
    return out


if __name__ == "__main__":
    tr, te = load("train_hand.txt"), load("test_hand.txt")
    U = os.path.dirname(HERE)
    norm = lambda s: " ".join(s.lower().replace(",", " ").replace(".", " ").split())
    seen = {}
    for f in ["splits_v2/train.json", "splits_v2/val.json", "splits_v2/test.json", "v16_specific/data/test_real.json",
              "mci_test.json", "mci2_test.json", "mci_test_clean.json"]:
        for e in json.load(open(os.path.join(U, f))):
            seen[norm(e["response"])] = f
    ttr = {norm(e["response"]) for e in tr}
    for e in tr + te:
        assert norm(e["response"]) not in seen, ("already in", seen[norm(e["response"])], e["response"])
    for e in te:
        assert norm(e["response"]) not in ttr, ("test also in train", e["response"])
    assert len(ttr) == len(tr), "duplicate in train_hand"
    c = lambda d, k: sum(e["label"]["verbal_alertness"] == k for e in d)
    print(f"train_hand {len(tr)} (NORMAL {c(tr,'NORMAL')}, ABNORMAL {c(tr,'ABNORMAL')})  "
          f"test_hand {len(te)} (NORMAL {c(te,'NORMAL')}, ABNORMAL {c(te,'ABNORMAL')})  - all checks passed")
    burn = sum("Burn" in e["label"]["injury_types"] for e in tr)
    print("train with a Burn:", burn)
