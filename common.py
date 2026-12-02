"""Shared pieces: concept matching, kinds, maps, folds.

A CONCEPT is one lower-case English word that is a single Qwen token. Each sense
model contributes a vector for a concept when one or more of its class labels
name it:
  vision (ImageNet ViT, 1000 classes): "tabby, tabby cat" -> cat ; "acoustic guitar" -> guitar
  hearing (AudioSet AST, 527 classes): "Church bell" -> bell ; "Bark" -> bark, and by alias -> dog
The vector is the mean of the matched classes' unit J-lens vectors. Every match
is written to runs/concepts.json so it can be read and corrected by hand.
"""

import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECTOR = os.path.join(HERE, "..", "PlatonicDreamProjector")

# Head-noun matches that would be wrong.
TRAPS = {
    "hot dog", "hotdog", "sea lion", "guinea pig", "sea snake", "sea cucumber", "sea urchin", "sea anemone",
    "prairie chicken", "prairie dog", "water ouzel", "killer whale", "tiger shark", "tiger cat", "tiger beetle",
    "lion fish", "monkey wrench", "hog", "bow tie", "bow", "crane", "drake", "punching bag", "space bar",
    "mouse", "computer mouse", "crash helmet", "car mirror", "car wheel", "horse cart", "horse chestnut",
    "bell pepper", "bell cote", "fire screen", "fireboat", "dog sled", "dogsled", "egyptian cat", "bee eater",
    "ice bear", "bear cub", "frog leg", "ox", "toilet tissue", "toilet seat", "jack-o'-lantern",
    # found after the first real run: a head noun that names something else entirely
    "mud puppy", "river horse", "killer", "sea wolf", "cat bear", "bear cat", "darning needle",
    "devil's darning needle", "mosquito hawk", "snake doctor", "snake feeder", "wood pussy", "man-eater",
    "man eater", "king of beasts", "sweet potato", "squeeze box", "memorial tablet", "pigboat", "drop-off",
    "merry-go-round", "coat-of-mail shell", "bicycle-built-for-two", "red hot", "african grey", "african gray",
    "granny smith", "silky terrier", "boston bull", "rock beauty", "band aid", "sun blocker", "sunblocker",
    "etc.", "large room or hall", "small room", "public space", "urban or manmade", "rural or natural",
    "heart sounds", "music for children", "ding-dong", "wind noise (microphone)", "hi-hat",
    "singing bowl", "busy signal", "effects unit", "drum kit", "carpenter's kit", "tool kit",
    "traffic signal", "speaker unit",
}

# Words dropped from a sense's word list when vectors are loaded (runs/senses.npz made before
# the traps above existed). Each is a homonym across the label lists or a head noun that names
# something else; see README "The geometry found our labelling errors" and the dog -> axolotl
# relay (ImageNet's only "puppy" is "axolotl, mud puppy").
EXCLUDE = {
    "V": {"puppy", "horse", "doctor", "feeder", "hawk", "needle", "pussy", "eater", "leo", "lar", "beasts",
          "potato", "box", "tablet", "boat", "off", "round", "shell", "two", "hot", "gray", "grey", "smith",
          "silky", "bull", "beauty", "aid", "blocker", "kit", "signal", "unit", "tick", "star", "piece", "pie",
          "helper", "rouge", "station", "system", "place", "structure", "track", "dane"},
    "A": {"etc", "hall", "room", "space", "natural", "sounds", "children", "dong", "wow", "microphone", "hat",
          "bowl", "signal", "unit", "kit", "tick", "lion"},
}


def load_senses(path, exclude=True):
    """runs/senses.npz -> {sense: dict(words, V)} (+ 'tok' for L), with EXCLUDE applied."""
    import numpy as np
    d = np.load(path)
    S = {}
    for s in "LVA":
        words = [str(w) for w in d[f"words_{s}"]]
        keep = [i for i, w in enumerate(words) if not (exclude and w in EXCLUDE.get(s, ()))]
        S[s] = dict(words=[words[i] for i in keep], V=d[f"V_{s}"][keep])
        if s == "L":
            S[s]["tok"] = d["tok_L"][keep]
    return S

# Sound labels that name an animal or thing by its sound (AudioSet). Only exact
# label synonyms match, so a wrong guess here simply matches nothing.
SOUND_ALIASES = {
    "dog": ["bark", "yip", "howl", "bow-wow", "growling", "whimper (dog)"],
    "cat": ["meow", "purr", "caterwaul"],
    "cow": ["moo", "cattle", "bovinae"],
    "horse": ["neigh", "whinny", "clip-clop"],
    "pig": ["oink"],
    "sheep": ["bleat"],
    "goat": ["bleat"],
    "duck": ["quack"],
    "owl": ["hoot"],
    "crow": ["caw"],
    "frog": ["croak"],
    "chicken": ["cluck", "chicken", "rooster"],
    "rooster": ["crowing", "cock-a-doodle-doo"],
    "bird": ["bird vocalization", "bird call", "bird song", "chirp", "tweet"],
    "lion": ["roaring cats (lions, tigers)", "roar"],
    "tiger": ["roaring cats (lions, tigers)"],
    "bee": ["bee", "wasp", "insect"],
    "train": ["train horn", "train whistle", "rail transport", "railroad car", "train wagon"],
    "car": ["vehicle horn", "car horn", "honking", "car alarm", "car passing by"],
    "boat": ["boat", "water vehicle", "motorboat", "speedboat"],
    "airplane": ["aircraft", "fixed-wing aircraft", "airplane", "jet engine", "propeller", "airscrew"],
    "bell": ["church bell", "jingle bell", "bicycle bell", "tuning fork", "chime", "change ringing (campanology)"],
    "clock": ["tick-tock", "tick"],
    "phone": ["telephone", "telephone bell ringing", "ringtone"],
    "door": ["door", "doorbell", "knock", "slam", "sliding door"],
    "water": ["water", "stream", "pour", "trickle", "dribble", "drip"],
    "fire": ["fire", "crackle"],
}

# Hand kinds, for the grain test (coarse kind vs fine residue).
KINDS = {
    "animal": "dog cat horse cow pig sheep goat rabbit mouse rat bear wolf fox deer elephant lion tiger zebra "
              "giraffe monkey camel panda whale dolphin shark fish crab lobster turtle frog snake lizard bird eagle "
              "owl parrot penguin duck goose swan chicken rooster crow pigeon flamingo peacock butterfly bee ant "
              "spider beetle snail bat squirrel hedgehog otter seal cricket fly mosquito gorilla koala hamster "
              "chimpanzee baboon leopard jaguar cheetah hyena ostrich hen",
    "instrument": "guitar piano violin cello harp drum trumpet trombone flute saxophone accordion organ banjo "
                  "harmonica bell gong chime cymbal xylophone marimba ukulele mandolin bagpipes clarinet oboe "
                  "tuba sitar zither synthesizer timpani tambourine maraca",
    "vehicle": "car truck bus train tram bicycle motorcycle boat ship submarine yacht canoe airplane helicopter "
               "rocket tractor ambulance locomotive jet aircraft limousine taxi van wagon scooter",
    "nature": "rain thunder wind storm water waterfall ocean sea stream river fire volcano lightning snow ice "
              "wave waves",
    "household": "clock door phone telephone keyboard typewriter microwave toilet sink fridge refrigerator "
                 "kettle blender dishwasher printer camera television radio computer lamp fan vacuum sewing",
    "tool": "chainsaw hammer saw drill axe shovel screwdriver wrench lawnmower mower",
    "human": "laughter applause speech singing crying cough sneeze whistle footsteps snoring clapping baby child "
             "crowd choir",
    "event": "bark meow moo roar howl chirp buzz hiss splash knock crash explosion gunshot bang boom thud slam "
             "tick ring ringing whoosh squeak creak rattle rumble purr bleat quack croak hoot caw growling",
}


def kind_of():
    k = {}
    for name, ws in KINDS.items():
        for w in ws.split():
            k.setdefault(w, name)
    return k


def synonyms(label):
    """'tabby, tabby cat' -> ['tabby', 'tabby cat'] (lower-case)."""
    out = []
    for s in label.split(","):
        s = s.strip().lower()
        if s:
            out.append(s)
    return out


def head_words(label, aliases=None):
    """Words a class label can name: each synonym itself (if one word) and its head noun,
    minus traps; plus alias owners whose alias equals a synonym."""
    names = set()
    for s in synonyms(label):
        if s in TRAPS:
            continue
        toks = re.findall(r"[a-z]+", s)
        if not toks:
            continue
        if len(toks) == 1:
            names.add(toks[0])
        else:
            names.add(toks[-1])
    if aliases:
        syns = set(synonyms(label))
        for owner, al in aliases.items():
            if syns & set(al):
                names.add(owner)
    return names


def match_concepts(id2label, aliases=None):
    """word -> list of class ids naming it."""
    out = {}
    for cid, lab in id2label.items():
        for w in head_words(lab, aliases):
            if w.isalpha() and len(w) >= 3:
                out.setdefault(w, []).append(int(cid))
    return out


def concept_vectors(V_classes, word2ids):
    """Mean of unit class vectors per word. V_classes: [n_classes_kept, d] indexed by
    position in `order`; word2ids maps to the ORIGINAL class ids."""
    out = {}
    for w, ids in word2ids.items():
        rows = [V_classes[i] / (np.linalg.norm(V_classes[i]) + 1e-12) for i in ids if i in V_classes]
        if rows:
            out[w] = np.mean(rows, axis=0)
    return out


# ---------------------------------------------------------------- maps
def procrustes(X, Y):
    """Centred X [F,dA], Y [F,dB] -> R [dB,dA], a partial isometry on the fitted span (rank <= F-1).

    Only singular directions that the data determine are kept. With full_matrices=False the
    other min(dA,dB) - rank pairs have zero singular value and are an arbitrary, platform-
    dependent completion (LAPACK build), which rotated held-out vectors' unfitted parts at
    random; the first real run (2 Dec 2026) used that version."""
    U, s, Vt = np.linalg.svd(Y.T @ X, full_matrices=False)
    r = int((s > s[0] * 1e-8).sum()) if s.size and s[0] > 0 else 0
    return U[:, :r] @ Vt[:r]


def ridge(X, Y, lam0=1.0):
    G = X @ X.T
    lam = lam0 * np.trace(G) / len(X)
    return Y.T @ np.linalg.solve(G + lam * np.eye(len(X)), X)


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def gram_corr(X, Y):
    """Pearson correlation of off-diagonal cosine similarities (paper Fig. S10). Map-free."""
    def k(Z):
        Z = Z - Z.mean(0)
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        return Z @ Z.T
    A, B = k(X), k(Y)
    iu = np.triu_indices(len(X), 1)
    return float(np.corrcoef(A[iu], B[iu])[0, 1])


def folds(n, k, seed=0):
    perm = np.random.default_rng(seed).permutation(n)
    return [perm[i::k] for i in range(k)]


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def add_projector_to_path(projector):
    import sys
    projector = os.path.abspath(projector)
    if not os.path.exists(os.path.join(projector, "jlens.py")):
        raise SystemExit(f"PlatonicDreamProjector not found at {projector}; pass --projector")
    if projector not in sys.path:
        sys.path.insert(0, projector)
    return projector
