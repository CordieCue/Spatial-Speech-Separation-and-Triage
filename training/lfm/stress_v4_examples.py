"""Hand-written held-out examples for repeated speech and limbs named without a side.

Same entry format and labels as stress_v2_examples.py: (tier, tag, response, verbal, regions, types),
v2 conventions (only Amputation/Open/Closed/Burn; pain, numb or trapped regions left out; nothing
left -> No Region / No Injury), plus the two rules added on 2026-10-25:
  - an injury the casualty repeats is listed once, at its first mention
  - an arm or leg part named without a side is the right one; plural or "both" means both sides;
    "one arm ... the other arm" is right then left; a limb named without a side and then with one
    ("my leg, my left leg is gone") is that side
Written before gen_examples_v4.py, which drops generated responses too close to these.
"""
N, AB, ABS = "NORMAL", "ABNORMAL", "ABSENT/NOT TESTABLE"
H, TF, TB, AR, AL, LR, LL = "Head", "TorsoFront", "TorsoBack", "ArmRight", "ArmLeft", "LegRight", "LegLeft"
O, C, B, A = "Open", "Closed", "Burn", "Amputation"
NR, NI = ["No Region"], ["No Injury"]

EXAMPLES = [
    # ---- the same injury said again and again
    ("repeat", "x3", "My head is bleeding. My head is bleeding. My head is bleeding.", N, [H], [O]),
    ("repeat", "x5-asr", "my left leg is broken my left leg is broken my left leg is broken my left leg is broken "
     "my left leg is broken", N, [LL], [C]),
    ("repeat", "pair-x2", "My chest is burned. My right hand is cut. My chest is burned. My right hand is cut.", N,
     [TF, AR], [B, O]),
    ("repeat", "plea", "Please, my back is burned, my back is burned, my back is burned, please!", N, [TB], [B]),
    ("repeat", "gone", "It's gone, my right foot is gone, it's gone, my right foot is gone.", N, [LR], [A]),
    ("repeat", "said", "My left arm is broken. I said my left arm is broken! Are you listening? My left arm is broken.",
     N, [AL], [C]),
    ("repeat", "trailing", "My stomach is cut open... cut open... my stomach is cut open... help... my stomach...", N,
     [TF], [O]),
    ("repeat", "told-you", "i already told you my right knee is swollen my right knee is swollen", N, [LR], [C]),
    ("repeat", "two-x3", "My face is burned and my left hand is burned. My face is burned and my left hand is burned. "
     "My face is burned and my left hand is burned.", N, [H, AL], [B, B]),
    ("repeat", "synonyms", "My right shoulder is dislocated. It's dislocated. It popped out. My right shoulder is "
     "dislocated.", N, [AR], [C]),
    ("repeat", "word-chant", "Bleeding, bleeding, my left thigh is bleeding, it's bleeding so much, my left thigh!", N,
     [LL], [O]),
    ("repeat", "then-new", "My nose is broken. My nose is broken. And my right ankle is burned.", N, [H, LR], [C, B]),
    ("repeat", "both-x3", "Both my legs are broken. Both my legs are broken. Both my legs are broken.", N,
     [LR, LL], [C, C]),
    ("repeat", "torso-x3", "my torso is burned, my torso is burned, my torso is burned", N, [TF], [B]),
    ("repeat", "chant-no-type", "left leg left leg left leg left leg left leg left leg", N, NR, NI),
    ("repeat", "chant-40", "left leg " * 40, N, NR, NI),
    ("repeat", "chant-then-type", "my right arm my right arm my right arm it's broken", N, [AR], [C]),
    ("repeat", "fragments", "My jaw is cut. My jaw is cut. My jaw. It's cut.", N, [H], [O]),
    ("repeat", "x12", " ".join(["my left hand is burned"] * 12), N, [AL], [B]),
    ("repeat", "each-twice", "My back is bruised, my back is bruised. My left foot is cut, my left foot is cut. "
     "My forehead is burned, my forehead is burned.", N, [TB, LL, H], [C, O, B]),
    ("repeat", "panic", "My right leg is gone. My right leg is gone. Oh god. My right leg is gone. Somebody. "
     "My right leg is gone.", N, [LR], [A]),
    ("repeat", "noun", "I've got a cut on my scalp, a cut on my scalp, there's a cut on my scalp", N, [H], [O]),
    ("repeat", "and-and", "my ribs are broken and my ribs are broken and my ribs are broken", N, [TF], [C]),
    ("repeat", "sandwich", "My right forearm is burned. My chest is cut. My right forearm is burned.", N,
     [AR, TF], [B, O]),
    ("repeat", "caps", "MY LEFT KNEE IS BLEEDING MY LEFT KNEE IS BLEEDING", N, [LL], [O]),
    ("repeat", "insist", "my lower back is broken, i think it's broken, it's definitely broken, my lower back", N,
     [TB], [C]),
    ("repeat", "part-chant", "My right hand, my right hand, I cut my right hand", N, [AR], [O]),
    ("repeat", "eye", "My left eye is swollen. My left eye. Swollen shut. My left eye is swollen.", N, [H], [C]),
    ("repeat", "fine-x2", "My head is fine, my head is fine, but my left arm is cut, my left arm is cut.", N,
     [AL], [O]),
    ("repeat", "pain-x3", "My chest hurts, my chest hurts, my chest hurts so much.", N, NR, NI),
    ("repeat", "help-wrapped", "Help me help me my right leg is broken help me help me", N, [LR], [C]),
    ("repeat", "ow", "Owww my left wrist is sprained owww my left wrist is sprained", N, [AL], [C]),
    ("repeat", "pair-tangled", "My neck is burned and my back is burned, and my neck is burned, and my back is "
     "burned, my neck and my back", N, [H, TB], [B, B]),
    ("repeat", "left-right-x2", "My right thigh is cut, my left thigh is cut, my right thigh is cut, my left thigh "
     "is cut.", N, [LR, LL], [O, O]),
    ("repeat", "question", "Did I tell you my stomach is burned? My stomach is burned.", N, [TF], [B]),
    ("repeat", "okay", "Okay, my right elbow is broken. Okay. My right elbow is broken. Okay.", N, [AR], [C]),
    ("repeat", "help-only", "help help help help help help", AB, None, None),
    ("repeat", "where-am-i", "where am I where am I where am I", AB, None, None),
    ("repeat", "it-hurts", "it hurts it hurts it hurts it hurts it hurts", AB, None, None),
    ("repeat", "make-it-stop", "make it stop make it stop make it stop", AB, None, None),
    ("repeat", "no-no", "no no no no no no no", AB, None, None),
    ("repeat", "mum", "Mum, mum, mum, mum!", AB, None, None),

    # ---- an arm or leg with no side: the right one
    ("no-side", "arm", "My arm is broken.", N, [AR], [C]),
    ("no-side", "leg", "My leg is broken.", N, [LR], [C]),
    ("no-side", "hand-verb", "I burned my hand.", N, [AR], [B]),
    ("no-side", "knee", "My knee is swollen.", N, [LR], [C]),
    ("no-side", "foot-amp", "My foot was cut off.", N, [LR], [A]),
    ("no-side", "wrist-noun", "There's a deep cut on my wrist.", N, [AR], [O]),
    ("no-side", "shoulder", "My shoulder is dislocated.", N, [AR], [C]),
    ("no-side", "ankle", "My ankle is sprained.", N, [LR], [C]),
    ("no-side", "thigh", "I've got a burn on my thigh.", N, [LR], [B]),
    ("no-side", "elbow", "My elbow is bleeding.", N, [AR], [O]),
    ("no-side", "shin", "My shin is fractured.", N, [LR], [C]),
    ("no-side", "thumb", "My thumb was blown off.", N, [AR], [A]),
    ("no-side", "calf", "My calf is burned.", N, [LR], [B]),
    ("no-side", "asr", "my hand is bleeding badly", N, [AR], [O]),
    ("no-side", "broke-leg", "I broke my leg.", N, [LR], [C]),
    ("no-side", "arm-gone", "My arm is gone.", N, [AR], [A]),
    ("no-side", "forearm", "My forearm is scalded.", N, [AR], [B]),
    ("no-side", "heel", "My heel is cut open.", N, [LR], [O]),
    ("no-side", "hip", "My hip is bruised.", N, [LR], [C]),
    ("no-side", "upper-arm", "My upper arm is gashed open.", N, [AR], [O]),
    ("no-side", "crushed-hand", "My hand got crushed in the door, it's swollen.", N, [AR], [C]),
    ("no-side", "finger", "I cut my finger on the glass.", N, [AR], [O]),
    ("no-side", "big-toe", "My big toe is broken.", N, [LR], [C]),
    ("no-side", "the-arm-leg", "The arm is broken, the leg is burned.", N, [AR, LR], [C, B]),
    ("no-side", "with-head", "My arm is broken and my head is bleeding.", N, [AR, H], [C, O]),
    ("no-side", "with-chest", "My chest is burned and my leg is broken.", N, [TF, LR], [B, C]),
    ("no-side", "with-left-knee", "My hand is cut and my left knee is swollen.", N, [AR, LL], [O, C]),
    ("no-side", "left-foot-first", "My left foot is burned and my arm is broken.", N, [LL, AR], [B, C]),
    ("no-side", "arm-and-leg", "My arm and my leg are both broken.", N, [AR, LR], [C, C]),
    ("no-side", "three", "My stomach is cut and my hand is burned and my foot is broken.", N, [TF, AR, LR], [O, B, C]),
    ("no-side", "three-b", "My foot is broken, my back is burned, my face is cut.", N, [LR, TB, H], [C, B, O]),
    ("no-side", "list", "My arm, my leg and my chest are all burned.", N, [AR, LR, TF], [B, B, B]),
    ("no-side", "asr-two", "uh my leg is broken and my arm is cut", N, [LR, AR], [C, O]),
    ("no-side", "left-arm-fine", "my left arm is fine and my leg is broken", N, [LR], [C]),
    ("no-side", "arm-fine", "My arm is fine, my left leg is cut.", N, [LL], [O]),
    ("no-side", "distress", "Aaah, my arm! My arm is broken!", N, [AR], [C]),
    ("no-side", "distress-repeat", "Oh god my leg is gone, my leg is gone!", N, [LR], [A]),
    ("no-side", "chant-type", "my arm my arm my arm its broken", N, [AR], [C]),
    ("no-side", "chant-burn", "my hand my hand my hand it's burned it's burned", N, [AR], [B]),
    ("no-side", "repeat-x3", "my arm is broken my arm is broken my arm is broken", N, [AR], [C]),
    ("no-side", "pain-only", "My leg hurts.", N, NR, NI),
    ("no-side", "negated", "My arm isn't broken.", N, NR, NI),
    ("no-side", "numb-and-cut", "My hand is numb but my wrist is bleeding.", N, [AR], [O]),
    ("no-side", "then-side", "My leg, my leg, my left leg is gone!", N, [LL], [A]),
    ("no-side", "one-of", "One of my arms is broken.", N, [AR], [C]),
    ("no-side", "one-other", "One arm is broken and the other one is bleeding.", N, [AR, AL], [C, O]),
    ("no-side", "other-fine", "My leg is broken, the other leg is fine.", N, [LR], [C]),

    # ---- contrast: plural, both, sided, and head parts that need no side
    ("contrast", "arms", "My arms are broken.", N, [AR, AL], [C, C]),
    ("contrast", "legs", "My legs are burned.", N, [LR, LL], [B, B]),
    ("contrast", "both-hands", "Both hands are cut.", N, [AR, AL], [O, O]),
    ("contrast", "hands-and-leg", "My hands are burned and my leg is broken.", N, [AR, AL, LR], [B, B, C]),
    ("contrast", "knees", "My knees are bleeding.", N, [LR, LL], [O, O]),
    ("contrast", "feet", "My feet are swollen.", N, [LR, LL], [C, C]),
    ("contrast", "both-shoulders", "Both my shoulders are dislocated.", N, [AR, AL], [C, C]),
    ("contrast", "right-arm", "My right arm is broken.", N, [AR], [C]),
    ("contrast", "left-arm", "My left arm is broken.", N, [AL], [C]),
    ("contrast", "left-leg", "My left leg is broken.", N, [LL], [C]),
    ("contrast", "left-hand-burn", "I burned my left hand.", N, [AL], [B]),
    ("contrast", "eye", "My eye is swollen.", N, [H], [C]),
    ("contrast", "ear", "My ear was torn off.", N, [H], [A]),
]
