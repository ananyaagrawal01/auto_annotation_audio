"""Pronunciations and phonetic distance.

Used for two things: deciding whether a recognised word is "really" a wordpool word
that the recogniser misheard (HORSE heard as "course"), and choosing the right
onset rule from a word's first sound.
"""
from __future__ import annotations

import re
from functools import lru_cache

_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
_STOPS = {"P", "T", "K", "B", "D", "G", "CH", "JH"}
_FRICS = {"F", "V", "S", "Z", "SH", "ZH", "TH", "DH", "HH"}
_NASAL = {"M", "N", "NG"}
_GLIDE = {"L", "R", "W", "Y"}

# cheap substitutions (similar sounds)
_PAIRS = {}
for a, b, c in [
    ("P", "B", .4), ("T", "D", .4), ("K", "G", .4), ("S", "Z", .3), ("F", "V", .4), ("CH", "JH", .4),
    ("SH", "ZH", .4), ("TH", "DH", .3), ("TH", "F", .5), ("TH", "T", .6), ("DH", "D", .6), ("S", "SH", .6),
    ("M", "N", .5), ("N", "NG", .5), ("M", "NG", .7), ("L", "R", .7), ("W", "R", .7), ("W", "L", .8),
    ("CH", "SH", .6), ("CH", "T", .7), ("JH", "D", .7), ("JH", "ZH", .5), ("HH", "F", .8),
    ("N", "D", .7), ("M", "B", .7), ("NG", "G", .7), ("V", "B", .7),
]:
    _PAIRS[(a, b)] = _PAIRS[(b, a)] = c

_cmu = None


def _dict():
    global _cmu
    if _cmu is None:
        try:
            import cmudict
            _cmu = cmudict.dict()
        except Exception:      # dictionary not installed: fall back to spelling rules only
            _cmu = {}
    return _cmu


def is_dictionary_word(word: str) -> bool:
    w = word.lower().strip("'")
    if len(w) <= 3 and not re.search(r"[aeiouy]", w):
        return False            # "st", "mr", "tv": abbreviations and fragments, not spoken words
    d = _dict()
    return w in d or (w.endswith("'s") and w[:-2] in d)


def _strip(phones: list[str]) -> tuple[str, ...]:
    return tuple(re.sub(r"\d", "", p) for p in phones)


# ---- rough letter-to-sound rules for words the dictionary does not have ----
_L2S = [
    ("tion", ["SH", "AH", "N"]), ("sion", ["ZH", "AH", "N"]), ("ough", ["AH", "F"]), ("augh", ["AE", "F"]),
    ("igh", ["AY"]), ("tch", ["CH"]), ("dge", ["JH"]), ("sch", ["S", "K"]), ("qu", ["K", "W"]),
    ("ch", ["CH"]), ("sh", ["SH"]), ("th", ["TH"]), ("ph", ["F"]), ("wh", ["W"]), ("ck", ["K"]),
    ("ng", ["NG"]), ("gh", []), ("kn", ["N"]), ("wr", ["R"]),
    ("ee", ["IY"]), ("ea", ["IY"]), ("oo", ["UW"]), ("ou", ["AW"]), ("ow", ["OW"]), ("oi", ["OY"]),
    ("oy", ["OY"]), ("ai", ["EY"]), ("ay", ["EY"]), ("oa", ["OW"]), ("au", ["AO"]), ("aw", ["AO"]),
    ("ie", ["IY"]), ("ei", ["EY"]), ("ue", ["UW"]), ("ui", ["UW"]), ("er", ["ER"]), ("ir", ["ER"]),
    ("ur", ["ER"]), ("ar", ["AA", "R"]), ("or", ["AO", "R"]),
    ("a", ["AE"]), ("e", ["EH"]), ("i", ["IH"]), ("o", ["AA"]), ("u", ["AH"]), ("y", ["IY"]),
    ("b", ["B"]), ("c", ["K"]), ("d", ["D"]), ("f", ["F"]), ("g", ["G"]), ("h", ["HH"]), ("j", ["JH"]),
    ("k", ["K"]), ("l", ["L"]), ("m", ["M"]), ("n", ["N"]), ("p", ["P"]), ("q", ["K"]), ("r", ["R"]),
    ("s", ["S"]), ("t", ["T"]), ("v", ["V"]), ("w", ["W"]), ("x", ["K", "S"]), ("z", ["Z"]),
]
_LETTER_NAMES = {
    "a": ["EY"], "b": ["B", "IY"], "c": ["S", "IY"], "d": ["D", "IY"], "e": ["IY"], "f": ["EH", "F"],
    "g": ["JH", "IY"], "h": ["EY", "CH"], "i": ["AY"], "j": ["JH", "EY"], "k": ["K", "EY"], "l": ["EH", "L"],
    "m": ["EH", "M"], "n": ["EH", "N"], "o": ["OW"], "p": ["P", "IY"], "q": ["K", "Y", "UW"], "r": ["AA", "R"],
    "s": ["EH", "S"], "t": ["T", "IY"], "u": ["Y", "UW"], "v": ["V", "IY"], "w": ["D", "AH", "B", "AH", "L", "Y", "UW"],
    "x": ["EH", "K", "S"], "y": ["W", "AY"], "z": ["Z", "IY"],
}


_LONG = {"a": ["EY"], "e": ["IY"], "i": ["AY"], "o": ["OW"], "u": ["UW"]}
_FINAL = {"a": ["AH"], "e": ["IY"], "i": ["IY"], "o": ["OW"], "u": ["UW"], "y": ["IY"]}


def _rules(word: str) -> tuple[str, ...]:
    """Rough letter-to-sound rules for words the dictionary does not have (a recogniser's
    misspellings and non-words such as "yodo", "scorses", "valibel")."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ()
    out: list[str] = []
    i = 0
    n = len(w)
    vowels = "aeiou"
    while i < n:
        ch = w[i]
        # y before a vowel is the consonant ("yodo", "yes")
        if ch == "y" and i + 1 < n and w[i + 1] in vowels:
            out.append("Y"); i += 1; continue
        # c before e/i/y is soft; g before e/i sometimes, keep hard
        if ch == "c" and i + 1 < n and w[i + 1] in "eiy":
            out.append("S"); i += 1; continue
        # silent final e
        if ch == "e" and i == n - 1 and n > 2 and out and out[-1] not in _VOWELS:
            i += 1; continue
        # doubled consonant
        if i + 1 < n and ch == w[i + 1] and ch not in vowels:
            i += 1; continue
        if ch in vowels and (i + 1 >= n or (i + 2 < n and w[i + 1] not in vowels + "y" and w[i + 2] in vowels)
                             or (i + 2 == n - 1 and w[i + 1] not in vowels and w[i + 2] == "e")):
            # a single vowel letter that ends the word, or opens a syllable ("yo-do", "so-lo"),
            # or is followed by consonant + silent e ("cape", "rope"): the long vowel
            if i + 1 >= n:
                out.extend(_FINAL[ch])
            else:
                nxt = w[i + 1]
                if not (ch == "o" and nxt in "mn" and i + 2 < n and w[i + 2] not in "e"):   # "comet" keeps the short o
                    out.extend(_LONG[ch]); i += 1; continue
                out.extend(_L2S[[pat for pat, _ in _L2S].index(ch)][1]); i += 1; continue
            i += 1; continue
        for pat, ph in _L2S:
            if w.startswith(pat, i):
                out.extend(ph); i += len(pat); break
        else:
            i += 1
    return tuple(out)


@lru_cache(maxsize=50000)
def pronunciations(word: str) -> tuple[tuple[str, ...], ...]:
    """All known pronunciations of one word (stress removed)."""
    w = word.lower().strip()
    w = w.replace("\u2019", "'")
    d = _dict()
    if len(w) <= 3 and w.isalpha() and not re.search(r"[aeiouy]", w):
        # A vowel-less scrap ("st", "t", "mm", "cd"): either a fragment of speech, read as
        # sounds, or an initialism, read as letter names. Never the dictionary's
        # expansion of an abbreviation ("st" = "street").
        outs = []
        r = _rules(w)
        if r:
            outs.append(r)
        names: list[str] = []
        for ch in w:
            names.extend(_LETTER_NAMES[ch])
        outs.append(tuple(names))
        if w.endswith("s") and len(w) >= 2:
            names = []
            for ch in w[:-1]:
                names.extend(_LETTER_NAMES[ch])
            outs.append(tuple(names) + ("Z",))
        return tuple(dict.fromkeys(outs))
    if w in d:
        return tuple(dict.fromkeys(_strip(p) for p in d[w]))
    if w.endswith("'s") and w[:-2] in d:
        return tuple(dict.fromkeys(_strip(p) + ("Z",) for p in d[w[:-2]]))
    bare = re.sub(r"[^a-z]", "", w)
    if bare in d:
        return tuple(dict.fromkeys(_strip(p) for p in d[bare]))
    # regular plural of a known word
    for suf, ph in (("es", ("IH", "Z")), ("s", ("Z",))):
        if bare.endswith(suf) and bare[: -len(suf)] in d:
            return tuple(dict.fromkeys(_strip(p) + ph for p in d[bare[: -len(suf)]]))
    r = _rules(bare)
    return (r,) if r else ()


def phrase_pronunciations(words: list[str], limit: int = 8) -> list[tuple[str, ...]]:
    """Pronunciations of a multi-word phrase (concatenation, a few variants)."""
    outs: list[tuple[str, ...]] = [()]
    for w in words:
        ps = pronunciations(w) or ((),)
        outs = [o + p for o in outs for p in ps][:limit]
    return [o for o in outs if o]


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    c = _PAIRS.get((a, b))
    if c is not None:
        return c
    if a in _VOWELS and b in _VOWELS:
        return 0.6
    return 1.0


def phone_distance(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """Weighted edit distance between two phone strings (insert/delete = 1)."""
    if not a or not b:
        return float(max(len(a), len(b)))
    prev = [float(j) for j in range(len(b) + 1)]
    for i, pa in enumerate(a, 1):
        cur = [float(i)]
        for j, pb in enumerate(b, 1):
            cur.append(min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + _sub_cost(pa, pb)))
        prev = cur
    return prev[-1]


def similarity(prons_a, prons_b) -> float:
    """1.0 = same sounds, 0.0 = nothing in common (best over pronunciation variants)."""
    best = 0.0
    for a in prons_a:
        for b in prons_b:
            if not a or not b:
                continue
            d = phone_distance(a, b)
            s = 1.0 - d / max(len(a), len(b))
            if s > best:
                best = s
    return best


def first_sound_class(prons) -> str:
    """'stop' (p t k ch), 'vstop' (b d g j), 'fricative', 'nasal', 'glide' or 'vowel'
    (or '' if unknown): decides how the word's onset is located."""
    for p in prons:
        if not p:
            continue
        f = p[0]
        if f in ("P", "T", "K", "CH"):
            return "stop"
        if f in _STOPS:
            return "vstop"
        if f in _FRICS:
            return "fricative"
        if f in _NASAL:
            return "nasal"
        if f in _GLIDE:
            return "glide"
        if f in _VOWELS:
            return "vowel"
    return ""


def starts_with_s_cluster(prons) -> bool:
    """Fricative followed by a stop at the start ("stick", "spoon", "ski"): the hiss
    is separated from the rest of the word by a short silence."""
    for p in prons:
        if len(p) >= 2 and p[0] in _FRICS and p[1] in _STOPS:
            return True
    return False
