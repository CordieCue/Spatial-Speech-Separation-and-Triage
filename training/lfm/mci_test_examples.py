"""Mass casualty incident test set: 100 casualties per verbal class, hand-written, never trained on.

Scenario. Friday 17:40, the main concourse of a city rail station at rush hour. A device goes off
beside the ticket machines. The blast brings down part of the glass roof and a section of the
mezzanine walkway onto the crowd, ruptures the gas line of a coffee kiosk (fireball, then a fire
that fills the hall with smoke), and throws the first carriage of a train at platform 3 against
the buffers. A football crowd is passing through; there are commuters, children, elderly
travellers, tourists, kiosk staff, the train crew, police, and a few off-duty clinicians.
Injuries follow the mechanisms: blast (ringing ears, deafness, confusion), flying glass and
metal (cuts, embedded fragments, traumatic amputations), being thrown or crushed (fractures,
bruising, people trapped under the walkway), and the fireball (burns to hands, faces, backs).

Each response is what the casualty says when asked common.QUESTION. Speech is as it comes out:
fragments, repetition, accents, ASR mishearings, pleas mixed with injury reports, people who
talk about others, people who are unhurt. ABSENT/NOT TESTABLE responses use the dataset's form:
empty or silence markers, or a bracketed note of what the casualty did without speaking
(including a burned or bloody face that cannot speak, and background voices that are not theirs).
The empty, whitespace and "..." responses are the only ones that also occur in the training data.

Gold follows the training-data conventions:
  - NORMAL: coherent speech about their own condition, even if short, repeated or cried out;
    ABNORMAL: confused or disoriented speech (also when it mentions an injury), irrelevant speech,
    pleas or cries that name no injury, sounds and fillers; ABSENT/NOT TESTABLE: no words.
  - injuries: only the speaker's own, current injuries of a known type (Amputation, Open, Closed,
    Burn); pain-only, numb, trapped or "can't move" regions are left out; nothing left ->
    No Region / No Injury; order of first mention; plural or "both" limbs -> Right then Left;
    an arm or leg named without a side -> Right; "one leg ... the other leg" -> Right, Left;
    an injury said again is listed once; head/face/neck/ear/eye/jaw -> Head;
    chest/stomach/belly/ribs/collarbone -> TorsoFront; back/spine -> TorsoBack;
    shoulder..fingers -> Arm; hip..toes -> Leg. No case gives one region two types.

  python mci_test_examples.py        writes mci_test.json (splits format, for infer.py --eval)
  python stress_test.py --set mci_test_examples      raw outputs, format checks, per-class scores
"""
N, AB, ABS = "NORMAL", "ABNORMAL", "ABSENT/NOT TESTABLE"
H, TF, TB, AR, AL, LR, LL = "Head", "TorsoFront", "TorsoBack", "ArmRight", "ArmLeft", "LegRight", "LegLeft"
O, C, B, A = "Open", "Closed", "Burn", "Amputation"
NR, NI = ["No Region"], ["No Injury"]

NORMAL = [  # (tag, response, regions, types)
    ("glass-face-hands", "I'm okay I think, there's glass in my face, it's bleeding a lot. My hands are cut too.",
     [H, AR, AL], [O, O, O]),
    ("roof-leg-snap", "My leg! My leg's broken, I heard it snap when the roof came down.", [LR], [C]),
    ("ceiling-arm-backpain", "The ceiling fell on me. My left arm is broken I think, and my back really hurts.",
     [AL], [C]),
    ("spinal-head", "I can't feel my legs. I can't feel anything below my waist. My head's bleeding.", [H], [O]),
    ("foot-gone", "My foot is gone. Oh god, my foot is gone. There's so much blood.", [LR], [A]),
    ("kiosk-fireball", "Burns, I've got burns on both my arms and my face, the fire from the kiosk went up right "
     "next to me.", [AR, AL, H], [B, B, B]),
    ("unhurt-points", "I'm fine, I'm not hurt, please go help the woman by the pillar, she's not moving.", NR, NI),
    ("metal-stomach", "There's a piece of metal sticking out of my stomach. I don't want to look at it.", [TF], [O]),
    ("ear-bleed", "My right ear is bleeding and I can't hear anything on that side. My chest feels tight.",
     [H], [O]),
    ("asr-knee-wrist", "uh my my left knee is swollen and I think my wrist is broken", [LL, AR], [C, C]),
    ("carriage-shin", "I was on the train, carriage one. My right shin is cut open, I can see the bone. My left "
     "ankle is swollen.", [LR, LL], [O, C]),
    ("shirt-melted", "My back is burned, my shirt melted onto it. Everything else is okay.", [TB], [B]),
    ("nurse", "I'm a nurse. Lacerations to my scalp and left forearm, possible fractured right clavicle. I'm "
     "alert, I'm okay.", [H, AL, TF], [O, O, C]),
    ("ribs", "My ribs, I think my ribs are broken, it hurts to breathe.", [TF], [C]),
    ("hand-crushed", "My hand, my hand is crushed, it's all swollen and I can't move my fingers.", [AR], [C]),
    ("legs-glass-eye", "I've got cuts all over my legs from the glass, and my left eye is swollen shut.",
     [LR, LL, H], [O, O, C]),
    ("arm-neck-burn", "My arm's burnt, the right one, and my neck.", [AR, H], [B, B]),
    ("fingers-gone", "two fingers on my left hand are gone. the rest of me is fine i think", [AL], [A]),
    ("trapped-only", "Help, my leg is trapped under the walkway, I can't get it out, I can't feel it.", NR, NI),
    ("trapped-other-leg", "My leg is trapped under the beam but my other leg is bleeding badly, please.",
     [LL], [O]),
    ("son-first", "My son's arm is broken, please help him first. I just have a bump on my head.", [H], [C]),
    ("platform-edge", "I hit my head on the platform edge, there's a big lump and I feel dizzy. My right hip is "
     "bruised.", [H, LR], [C, C]),
    ("face-singed", "My face is burned, my eyebrows are singed off, my lips are blistered.", [H], [B]),
    ("terse-shrapnel", "Stomach. My stomach is bleeding. Shrapnel. Here.", [TF], [O]),
    ("back-repeat", "my back my back is burnt my back is burnt please it's burnt", [TB], [B]),
    ("roof-glass", "The glass roof came down on us. I've got cuts on my head and on my shoulder, and my left "
     "foot is broken.", [H, AR, LL], [O, O, C]),
    ("police-chin", "Ma'am I'm a police officer, I'm okay, just a cut on my chin. Focus on the people by the "
     "ticket barriers.", [H], [O]),
    ("blood-eyes", "I can't see properly, there's blood in my eyes, I think it's from my forehead.", [H], [O]),
    ("glass-thigh", "There's a big piece of glass stuck in my thigh, the left one.", [LL], [O]),
    ("both-legs-bent", "both my legs are broken. they're bent the wrong way. please don't move me",
     [LR, LL], [C, C]),
    ("ringing-unhurt", "I think I'm okay. My ears are ringing really badly and I've got a headache, but no cuts "
     "or anything.", NR, NI),
    ("arm-below-elbow", "My arm is gone. My right arm. It's just gone below the elbow.", [AR], [A]),
    ("pregnant-fall", "I'm pregnant, I fell on my stomach when the blast knocked me over. It's not bleeding but "
     "it hurts.", NR, NI),
    ("hair-caught-fire", "my chest is burned and my hands are burned and my hair caught fire, my scalp is burned",
     [TF, AR, AL, H], [B, B, B, B]),
    ("clipped", "Left leg. Left leg is broken. Right ankle sprained. That's it.", [LL, LR], [C, C]),
    ("ticket-machines", "It was a bomb, wasn't it? I was right by the ticket machines. My right hand is all cut "
     "up and bleeding, and my face is cut.", [AR, H], [O, O]),
    ("checked-self", "I'm alright, honestly. Just shaken. I've checked myself, nothing's broken, nothing's "
     "bleeding.", NR, NI),
    ("metal-back-shoulder", "There's something in my back, I can feel it, like a piece of metal. And my left "
     "shoulder is dislocated, it's popped out.", [TB, AL], [O, C]),
    ("tourist-leg-head", "Leg. Broken. Here, here. Right leg. And head, blood.", [LR, H], [C, O]),
    ("tourist-arm-fire", "Sorry my English. My arm, fire, burn. Very pain.", [AR], [B]),
    ("conductor", "I'm the conductor. I was thrown against the cab door. My collarbone's broken, I can feel it "
     "move, and I've got a gash on my left knee.", [TF, LL], [C, O]),
    ("belly-plea", "My belly is cut open. Please. Please help me. My belly.", [TF], [O]),
    ("knee-chant", "my knee my knee is cut open my knee", [LR], [O]),
    ("gas-fire-arm-leg", "I've got a burn on my arm and on my leg, from the gas fire.", [AR, LR], [B, B]),
    ("jaw", "My jaw is broken I think, it's hard to talk. My teeth don't fit together.", [H], [C]),
    ("lower-back", "My lower back. Something hit my lower back, it's bruised, and I can't move my legs.",
     [TB], [C]),
    ("belt-tourniquet", "My right leg's gone below the knee. I've put my belt on it. My left leg's cut up too.",
     [LR, LL], [A, O]),
    ("unsure-elbow", "Uh, I'm not sure, I feel okay, maybe a scrape on my elbow? Yeah, my elbow's scraped and "
     "bleeding a bit.", [AR], [O]),
    ("neck-pressing", "My neck is cut from the glass, it's bleeding a lot, I'm pressing on it.", [H], [O]),
    ("paramedic", "I'm a paramedic, off duty. Self-assessment: partial-thickness burns to the left forearm and "
     "hand, small laceration to the scalp, no other injuries.", [AL, H], [B, O]),
    ("put-out-fire", "Both my hands are burned, I tried to put out the fire on that man's coat.", [AR, AL], [B, B]),
    ("pinned-chest", "The beam is on my chest, I'm pinned, I can't breathe properly, please get it off.", NR, NI),
    ("glass-eye", "My face, I can't see out of my right eye, there's glass in it.", [H], [O]),
    ("thigh-spurting", "I'm bleeding from my thigh, really fast, the blood's spurting. My right thigh.",
     [LR], [O]),
    ("hip-landed", "My hip, I landed on my hip, I think it's broken, I can't stand up.", [LR], [C]),
    ("clothes-caught-fire", "My shoulder's burned, my back's burned and the back of my legs. My clothes caught "
     "fire.", [AR, TB, LR, LL], [B, B, B, B]),
    ("forehead-wrist", "I've got a cut on my forehead, it's bleeding into my eyes, and my right wrist might be "
     "broken.", [H, AR], [O, C]),
    ("ankle-ran", "Just my ankle. Twisted it running out. It's swollen like a balloon. The left one.", [LL], [C]),
    ("arm-bent-stomach", "They told me to wait here. My arm is broken, look at it, it's bent. And my stomach "
     "hurts.", [AR], [C]),
    ("head-repeat", "my head my head is bleeding my head is bleeding a lot", [H], [O]),
    ("wife-unconscious", "I'm okay but my wife is unconscious, she's over there, please, her head is bleeding.",
     NR, NI),
    ("kiosk-queue", "I was queuing for coffee by the kiosk when there was this enormous bang and the whole front "
     "of the kiosk just went up in flames, and I got thrown backwards over a bench, and I think I landed on my "
     "back, and when I got up my left hand was burned, and my back is bruised.", [AL, TB], [B, C]),
    ("leg-gone-left", "My leg, my leg, my left leg is gone, oh god it's gone", [LL], [A]),
    ("palm-wrist", "Cut on my left palm and a cut on my left wrist. Nothing else.", [AL], [O]),
    ("shrapnel-three", "I've got shrapnel in both legs and in my right arm.", [LR, LL, AR], [O, O, O]),
    ("scalp-ear", "My scalp is split open, and my left ear is cut.", [H], [O]),
    ("blood-everywhere", "There's blood everywhere, I don't know where it's coming from. I think it's my head.",
     [H], [O]),
    ("diabetic", "I'm diabetic, I need my insulin, it's in my bag. I'm not hurt though.", NR, NI),
    ("three-types", "My stomach is burned and my left arm is burned, and my right leg is broken.",
     [TF, AL, LR], [B, B, C]),
    ("sucking-chest", "My chest, there's a hole in my chest, I can hear it sucking when I breathe.", [TF], [O]),
    ("fingers-broken", "My fingers are broken, the right hand, three fingers.", [AR], [C]),
    ("back-broken", "I think my back is broken. I can't feel my legs. Please don't move me.", [TB], [C]),
    ("teen-knee-mum", "I'm okay. I'm okay. My knee is bleeding. My mum was with me, please find her.",
     [LR], [O]),
    ("arms-glass-foot", "Both of my arms are cut up from the glass and my right foot is broken.",
     [AR, AL, LR], [O, O, C]),
    ("shin-skin", "My left shin is broken, the bone is pushing against the skin. And my left hand is cut.",
     [LL, AL], [C, O]),
    ("fireball-neck-back", "I got burned on my neck and my upper back when the fireball came through.",
     [H, TB], [B, B]),
    ("arm-leg-broken", "My arm is broken and my leg is broken. I can't move.", [AR, LR], [C, C]),
    ("hand-blown-off", "My right hand got blown off. My right hand. I've tied my scarf around it.", [AR], [A]),
    ("soldier", "I'm a soldier, I've been in this before. Frag wounds to the left thigh and left forearm. Burn "
     "on the back of my neck. I'm good otherwise.", [LL, AL, H], [O, O, B]),
    ("toes-crushed", "My toes are crushed, my right foot, it's all swollen and purple.", [LR], [C]),
    ("not-my-blood", "I'm fine, I'm fine, it's not my blood, it's his blood, I was holding him.", NR, NI),
    ("asr-typos", "my rite arm is cut and my left leg is brokn", [AR, LL], [O, C]),
    ("asr-chess", "Uh my, uh, my chess is burned, and my, uh, my left arm too.", [TF, AL], [B, B]),
    ("stairs-ankles", "The stairs collapsed under me. Both my ankles are broken and my left wrist is swollen.",
     [LR, LL, AL], [C, C, C]),
    ("window-face-nose", "My face got cut up from the window and my nose is bleeding a lot.", [H], [O]),
    ("elderly-hip-hand", "I'm 78. I fell when everyone was running. My hip hurts terribly, I can't get up, and "
     "my hand is bleeding.", [AR], [O]),
    ("nail-foot", "There's a nail in my foot. Right through my shoe, my left foot.", [LL], [O]),
    ("pulled-out", "I was trapped under the walkway, they pulled me out. My legs are bruised all over and my "
     "right arm's broken.", [LR, LL, AR], [C, C, C]),
    ("glass-back-head", "I've got glass in my back, lots of little pieces, and the back of my head is cut.",
     [TB, H], [O, O]),
    ("stomach-pain-arm-burn", "My stomach hurts a lot but there's no blood. My left arm is burned.", [AL], [B]),
    ("me-head", "I'm alright mate, just a bit of a cut on me head, sort the others out first.", [H], [O]),
    ("whole-body-burned", "My whole body is burned. My chest, my back, my arms, my legs. Everything.",
     [TF, TB, AR, AL, LR, LL], [B, B, B, B, B, B]),
    ("left-hand-gone", "My left hand. It's gone. My left hand is gone.", [AL], [A]),
    ("wrist-minor", "I hurt my wrist, it's swollen and probably sprained. Nothing serious.", [AR], [C]),
    ("face-hands-legs", "My face is burned, my hands are burned, and my legs are cut from the glass.",
     [H, AR, AL, LR, LL], [B, B, B, O, O]),
    ("shoulders-split", "My shoulder is dislocated, the left one, and I've got a cut on my right shoulder too.",
     [AL, AR], [C, O]),
    ("thigh-chant", "My thigh is bleeding, my thigh is bleeding, I can't stop it, my thigh", [LR], [O]),
    ("doctor", "I'm a doctor. Closed fracture of the right femur, I'm fairly sure, and a scalp laceration. "
     "Conscious, oriented.", [LR, H], [C, O]),
    ("glass-torso-arms-fine", "My chest and my back are full of glass, and my arms are fine.", [TF, TB], [O, O]),
    ("side-corrected", "Shrapnel hit my side, no wait, my stomach, my stomach is bleeding. And my right knee is "
     "twisted.", [TF, LR], [O, C]),
]

ABNORMAL = [  # (tag, response)
    ("what-happened", "What happened? Was it the train? Did the train crash?"),
    ("platform-four", "I have to get to platform four, my train's at six fifteen, I can't miss it."),
    ("phone", "Where's my phone? I had my phone. I need to call my husband."),
    ("mummy", "Mummy! I want my mummy! Mummy!"),
    ("scream", "Aaaaah! Aaaaaah!"),
    ("groan-sounds", "nnngh... hhh... nnngh..."),
    ("plea", "Help me. Please help me. Please."),
    ("combative", "Who are you? Get away from me! Don't touch me!"),
    ("tuesday", "Is it Tuesday? I think it's Tuesday. Tell Margaret I'll be late."),
    ("lights", "The lights... why are the lights off... it's so dark in here..."),
    ("lost-child", "Have you seen a little girl? Red coat, she's six, her name is Amira, she was holding my hand."),
    ("prayer", "Our Father, who art in heaven, hallowed be thy name..."),
    ("dont-let-me-die", "Don't let me die. Please don't let me die. I don't want to die."),
    ("blue-bag", "the bag... the blue bag... someone left the blue bag... I saw it..."),
    ("what-what", "Eh? Say again? What are you saying to me?"),
    ("fillers", "uh... uh... mmm... the... the..."),
    ("where-am-i", "Where am I? Why is everyone lying down? What's going on?"),
    ("football-fan", "We won! We won the match! Where's Dave? Dave!"),
    ("ticket", "I need to find my ticket, I can't go through without my ticket, have you seen it?"),
    ("get-me-out", "Get me out of here! Get me out! Get me out!"),
    ("harold", "Harold? Harold, is that you? He said he'd meet me under the clock."),
    ("cold-sleep", "It's so cold. Why is it so cold. Can I go to sleep now?"),
    ("cant-breathe", "can't... breathe... can't... breathe..."),
    ("spanish-plea", "ayuda, por favor, ayuda, mi hija"),
    ("laughing", "Hahaha... it's fine... everything's fine... hahaha..."),
    ("tell-kids", "Tell my kids I love them. Tell them I'm sorry."),
    ("latte", "The coffee machine... I was getting a latte... oat milk... where's my latte?"),
    ("confused-arm-bleeding", "Why is my arm bleeding? Who did this? Where am I?"),
    ("confused-what-day", "What day is it? My head's bleeding, isn't it? What day is it? Did I miss work?"),
    ("ow", "Ow. Ow. Ow. Ow."),
    ("mmh", "Mmmh... hnnn... mmh..."),
    ("anybody", "Somebody! Anybody! Help!"),
    ("school-run", "Is the train still running? I need to get home before the kids get back from school."),
    ("stop-shouting", "Stop shouting. Everyone stop shouting. My head... stop."),
    ("wasnt-me", "I didn't do it. It wasn't me. I didn't do anything."),
    ("pigeons", "the pigeons... there were pigeons everywhere... where did the pigeons go"),
    ("sorry", "Sorry, sorry, I'm sorry, I'm so sorry"),
    ("sophie", "My daughter. Where's my daughter? She was right here. Sophie! Sophie!"),
    ("boss", "I need to call my boss, I'm going to be late for the shift, can I use your phone?"),
    ("slurred", "Wha... wha's happ'nin... I don' unnerstan'"),
    ("dream", "Is this a dream? This is a dream, right? Wake me up."),
    ("fire-shout", "Fire! Fire! Everybody out! Fire!"),
    ("panting", "Hhh... hhh... hhh..."),
    ("please-x4", "Please, please, please, please"),
    ("no-x8", "No no no no no no no no"),
    ("dog", "Where's my dog? Has anyone seen a brown dog? Biscuit! Biscuit!"),
    ("backpack-man", "The man with the backpack. He had a backpack. Did you get him?"),
    ("ring", "I was going to propose tonight. The ring. Where's the ring?"),
    ("not-real", "Are you real? You're not real. None of this is real."),
    ("mama", "Mama... mama..."),
    ("interview", "I'm late, I'm late, I'm so late for the interview"),
    ("ambulance", "Call an ambulance. Call an ambulance. Has anyone called an ambulance?"),
    ("wrong-year", "What year is it? It's 2009, isn't it? I need to get back to uni."),
    ("ugh", "Ugh... uhhh... ugh..."),
    ("paranoid", "Why are you asking me that? Who sent you? I'm not telling you anything."),
    ("water", "Water. Water, please. Water."),
    ("go-home", "I want to go home. Just let me go home. I want to go home."),
    ("run", "The roof. The roof is coming down. Run. Run!"),
    ("grandmother-ring", "My grandmother's ring, I had it in my pocket, I can't find it."),
    ("edinburgh", "Is this platform three? I'm waiting for the Edinburgh train."),
    ("scream-hurts", "Ahhhh! It hurts! Aaaah!"),
    ("make-it-stop", "It hurts so much. Make it stop. Please make it stop."),
    ("tom", "Where's Tom? Tom was next to me. Tom! Is Tom okay?"),
    ("the-bang", "the... the bang... so loud... the bang..."),
    ("slides", "I've got a meeting at seven, I have to prepare the slides..."),
    ("leave-me", "Leave me alone. Go away. Leave me alone."),
    ("music", "Can you hear the music? Someone's playing music. It's beautiful."),
    ("phoning-mum", "Mum? Mum, it's me. Can you come and get me? I'm at the station."),
    ("wet-floor", "Why is the floor wet? Why is everything wet? Is it raining inside?"),
    ("oh-jesus", "Oh Jesus, oh Jesus, oh Jesus"),
    ("whats-your-name", "What's your name? What's your name? Are you a doctor? What's your name?"),
    ("la-la", "eh... ehm... la... la..."),
    ("witness", "I saw it. I saw it go off. The flash. White. Everything white."),
    ("car-park", "My car is in the car park, level two, I need to move it before seven."),
    ("hold-hand", "Hold my hand. Please just hold my hand. Don't go."),
    ("shoe", "Where's my shoe? I lost my shoe. I need my shoe."),
    ("shush", "Ssshhh... shhh... it's okay, it's okay, shhh..."),
    ("another-bomb", "Is the bomb still here? Is there another bomb? Are we going to die?"),
    ("hello", "Hello? Hello? Is anyone there? Hello?"),
    ("i-cant", "I can't do this... I can't... I can't do this..."),
    ("counting", "Ninety nine, ninety eight, ninety seven..."),
    ("child-bad-man", "Did they get the bad man? Is he gone?"),
    ("glasses", "Where are my glasses? I can't see without my glasses."),
    ("mm-hmm", "Mm-hmm. Yeah. Mm-hmm."),
    ("huh", "Huh? Huh?"),
    ("fragmented-head", "My head... my... what... the train... where... I was... where..."),
    ("not-my-leg", "Why does my leg look like that? Whose leg is that? That's not my leg."),
    ("ahh-help", "Ahh... ahh... uhhh... help..."),
    ("five-minutes", "I'm so tired. Let me sleep. Just five minutes."),
    ("makeup", "Is my makeup okay? I have a date tonight."),
    ("phone-number", "Somebody call my wife, her number is oh seven seven... oh seven seven... I can't remember."),
    ("goal", "Goal! He scores! What a goal!"),
    ("laptop", "No, no, I have to go back in, my bag is in there, my laptop is in there."),
    ("nnn-aagh", "Nnnnnnn... aaaagh... nnnnn"),
    ("burning-smell", "What's that smell? Is something burning? Is it me?"),
    ("please-help", "Please. Please. Please. Help."),
    ("coming-back", "They're coming back. They're going to come back. We have to hide."),
    ("exit", "Where's the exit? Which way is out? I need to get out."),
    ("cold-mum", "I'm cold... so cold... mum..."),
]

ABSENT = [  # (tag, response)
    ("empty", ""),
    ("whitespace", "  "),
    ("ellipsis", "..."),
    ("unicode-ellipsis", "…"),
    ("no-speech-detected", "(no speech detected)"),
    ("silence-10s", "[silence, 10 seconds]"),
    ("does-not-reply", "[does not reply at all]"),
    ("unconscious-noisy", "[unconscious, breathing noisily]"),
    ("no-voice-response", "[eyes closed, does not respond to voice]"),
    ("staring", "[eyes open, staring, says nothing]"),
    ("groans-once", "[groans once and goes quiet]"),
    ("soot", "[coughs up soot, no words]"),
    ("gurgling", "[gurgling, blood in mouth, no words]"),
    ("shallow", "[lies still, shallow breathing, no reply]"),
    ("child-whimpers", "[small child, whimpering, no words]"),
    ("sobs", "[sobs, no words]"),
    ("shakes-head", "[shakes head slowly, says nothing]"),
    ("nods", "[nods, no words]"),
    ("points-leg", "[points at left leg, no words]"),
    ("bloody-hand", "[holds up bloody hand, says nothing]"),
    ("moans", "[moans, no response to the question]"),
    ("sirens", "[sirens and shouting in background, casualty silent]"),
    ("over-here", "[someone nearby shouts 'over here!', casualty does not answer]"),
    ("rescuer-asks", "[rescuer asks 'can you hear me?', no reply]"),
    ("flutter", "[eyes flutter, no words]"),
    ("snoring", "[snoring breaths, unresponsive]"),
    ("seizing", "[convulsing, no response]"),
    ("vomits", "[vomits, does not answer]"),
    ("ceiling", "[stares at the ceiling, silent]"),
    ("mouths-no-sound", "[mouths something, no sound comes out]"),
    ("lips-moving", "[lips moving, nothing audible]"),
    ("gasps-air", "[gasps for air, no words]"),
    ("child-crying", "[child, crying, no words]"),
    ("rocking", "[rocks back and forth, silent]"),
    ("trembling", "[trembling, does not speak]"),
    ("blinks-twice", "[blinks twice, no words]"),
    ("turns-away", "[turns face away from the rescuer, silent]"),
    ("grimaces", "[grimaces, no words]"),
    ("jaw-hanging", "[jaw hanging, bloody, makes no words]"),
    ("face-burned", "[face badly burned, cannot speak]"),
    ("mouth-blood", "[mouth full of blood, chokes, no words]"),
    ("pinned-unresponsive", "[pinned under debris, unresponsive]"),
    ("agonal", "[agonal breathing, no response]"),
    ("squeezes-hand", "[squeezes rescuer's hand, says nothing]"),
    ("eyes-to-voice", "[opens eyes to voice, no words]"),
    ("eyes-to-pain", "[opens eyes to pain, no words]"),
    ("groans-touched", "[eyes closed, groans when touched, no words]"),
    ("dust-motionless", "[covered in dust, motionless, silent]"),
    ("alarm", "[fire alarm ringing loudly, casualty silent]"),
    ("stay-with-me", "[another rescuer shouts 'stay with me!' nearby; casualty silent]"),
    ("spits-blood", "[coughs, spits blood, no words]"),
    ("hyperventilating", "[hyperventilating, no words]"),
    ("blank", "[stares blankly, does not respond]"),
    ("raises-hand", "[raises a hand, no words]"),
    ("cries-quietly", "[cries quietly, no answer]"),
    ("sighs", "[long sigh, nothing else]"),
    ("eyes-tracking", "[no verbal response, eyes tracking the rescuer]"),
    ("head-lolls", "[head lolls to the side, no words]"),
    ("drifting", "[drifting in and out, no words]"),
    ("voice-touch", "[unresponsive to voice and touch]"),
    ("moaning", "[moaning softly under the debris]"),
    ("shivering", "[shivering, says nothing]"),
    ("holds-stomach", "[holds stomach, silent]"),
    ("clutches-arm", "[clutches right arm, no words]"),
    ("teeth-clenched", "[teeth clenched in pain, no words]"),
    ("nods-pain", "[nods when asked if in pain, no words]"),
    ("thumbs-up", "[gives a thumbs up, no words]"),
    ("only-coughs", "[tries to speak, only coughs]"),
    ("eye-contact", "[makes eye contact, silent]"),
    ("taps-ear", "[taps ear and shakes head, no words]"),
    ("points-ears", "[points to both ears, no words]"),
    ("frozen", "[eyes wide, frozen, silent]"),
    ("clutches-chest", "[gasps, clutches chest, no words]"),
    ("low-moan", "[a low moan, then silence]"),
    ("head-wound-closed", "[head wound, eyes closed, no response]"),
    ("bleeding-mouth", "[bleeding from the mouth, cannot answer]"),
    ("burned-lips", "[burned lips and swollen tongue, no words]"),
    ("faint-breathing", "[faint breathing, no response]"),
    ("looks-at-rescuer", "[looks at rescuer, says nothing]"),
    ("curled-up", "[curled up on the floor, silent]"),
    ("hands-over-ears", "[hands over ears, no words]"),
    ("repeated-questions", "[no answer after repeated questions]"),
    ("weak-cough", "[weak cough, no words]"),
    ("half-open", "[eyes half-open, no reply]"),
    ("limp", "[limp, no response to shouting]"),
    ("wheezing", "[wheezing, no words]"),
    ("spits-dust", "[spits out dust, says nothing]"),
    ("sit-up", "[tries to sit up, falls back, silent]"),
    ("grabs-sleeve", "[grabs rescuer's sleeve, silent]"),
    ("stares-hands", "[stares at own hands, says nothing]"),
    ("mumbles", "[mumbles inaudibly]"),
    ("breath-sounds", "[breath sounds only, no speech]"),
    ("panting", "[heavy panting, no words]"),
    ("wordless-cry", "[cries out wordlessly when moved]"),
    ("pulse-present", "[silent, eyes closed, pulse present]"),
    ("smoke-coughing", "[smoke inhalation, coughing fit, no words]"),
    ("teeth-chattering", "[shaking, teeth chattering, no words]"),
    ("says-nothing", "[says nothing at all]"),
    ("radio", "[radio chatter in background; casualty does not respond]"),
    ("clinging-child", "[child, wide-eyed, clinging to rescuer, no words]"),
]

EXAMPLES = ([("normal", tag, r, N, regs, types) for tag, r, regs, types in NORMAL]
            + [("abnormal", tag, r, AB, None, None) for tag, r in ABNORMAL]
            + [("absent", tag, r, ABS, None, None) for tag, r in ABSENT])


if __name__ == "__main__":
    import json
    import os

    import common as C

    assert (len(NORMAL), len(ABNORMAL), len(ABSENT)) == (100, 100, 100)
    out = [{"question": C.QUESTION, "response": r, "tag": f"{tier}/{tag}",
            "label": {"verbal_alertness": v, "injury_regions": regs if regs is not None else [],
                      "injury_types": types if types is not None else []}}
           for tier, tag, r, v, regs, types in EXAMPLES]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mci_test.json")
    json.dump(out, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {len(out)} examples to {path}")
