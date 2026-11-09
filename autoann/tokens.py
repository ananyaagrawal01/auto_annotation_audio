"""From recognised words to typed tokens (ITEM / NUMBER / FILLER / SPEECH / NOISE / OTHER)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import lexicon as lx
from . import phonetics as ph
from .asr import Word
from .lexicon import ITEM, NUMBER, FILLER, SPEECH, NOISE, OTHER, PoolEntry, Wordpool

AUTO_ACCEPT_SIM = 0.85      # a span this close to a wordpool entry is taken as that entry
HOMOPHONE_SIM = 0.999       # same sounds exactly ("flower" for FLOUR, "brakes" for BREAKS)
MAX_ITEM_PAUSE_MS = 500.0   # pause allowed between the words of one multi-word item


def _spoken_ms(word: str) -> float:
    """Rough time it takes to say a word (the recogniser only reports when words start)."""
    prons = ph.pronunciations(word)
    n = min((len(p) for p in prons), default=max(2, len(word) // 2))
    return 60.0 + 70.0 * n


@dataclass
class Token:
    kind: str
    t_ms: float | None            # recogniser time of the first word (None: unknown)
    text: str                     # what would be written: entry text, digits, or the word in capitals
    words: list[str]              # cleaned source words
    conf: float = 1.0             # 0..1 from the recogniser (1.0 if it gives none)
    entry: PoolEntry | None = None
    value: int | None = None
    exact: bool = True            # ITEM: spelled match (incl. plural) rather than sound-alike
    near: list[tuple[PoolEntry, float]] = field(default_factory=list)   # OTHER: closest wordpool entries
    dict_word: bool = True        # OTHER: is it an English word at all?
    homophone_value: int | None = None   # OTHER/SPEECH word that could be a lone number ("for" = 4)
    stutter: bool = False
    source: str = ""

    @property
    def label(self) -> str:
        """Identity used for voting."""
        if self.kind == ITEM:
            return f"I:{self.entry.key}"
        if self.kind == NUMBER:
            return f"N:{self.value}"
        return f"{self.kind[0]}:{lx.key_of(self.text)}"

    def prons(self):
        if self.kind == ITEM and self.entry is not None:
            return self.entry.prons
        return ph.phrase_pronunciations(self.words)


def _conf(words: list[Word]) -> float:
    lps = [w.logprob for w in words if w.logprob < 0]
    if not lps:
        return 1.0
    return float(math.exp(sum(lps) / len(lps)))


def tokenize(words: list[Word], pool: Wordpool, numbers: bool = False, source: str = "") -> list[Token]:
    # "20-25" or "15,20": two numbers the recogniser wrote as one token
    split: list[Word] = []
    for w in words:
        parts = re.split(r"[-,/]", w.text.strip().strip(".,;:!?")) if numbers else [w.text]
        if len(parts) > 1 and all(re.fullmatch(r"\$?\d{1,3}", p) for p in parts):
            split += [Word(p, w.t_ms, w.logprob, w.end_ms, w.source) for p in parts]
        else:
            split.append(w)
    words = split
    clean = [lx.clean(w.text) for w in words]
    keep = [i for i, c in enumerate(clean) if c]
    words = [words[i] for i in keep]
    clean = [clean[i] for i in keep]
    n = len(words)
    timed = all(w.t_ms is not None for w in words) and len({w.t_ms for w in words}) > 1 if n > 1 else True
    gaps = [(words[i + 1].t_ms - words[i].t_ms) if timed else 0.0 for i in range(n - 1)]
    # pause after each word = start-to-start gap minus the time the word itself takes
    pauses = [(gaps[i] - _spoken_ms(clean[i])) if timed else 0.0 for i in range(n - 1)]
    out: list[Token] = []
    i = 0
    while i < n:
        t = words[i].t_ms if timed or n == 1 else None
        # --- wordpool entry (longest span first) ---
        hit = None
        for L in range(min(pool.max_words + 1, n - i), 0, -1):
            if L > 1 and any(g > MAX_ITEM_PAUSE_MS for g in pauses[i:i + L - 1]):
                continue
            span = clean[i:i + L]
            e = pool.exact(span)
            if e is None and span[-1].endswith("'s"):
                e = pool.exact(span[:-1] + [span[-1][:-2] + "s"])     # "lily's" is how a recogniser spells "lilies"
            if e is None and L == 1:
                e = pool.respelled(span[0])
            if e is not None:
                hit = (e, L, True)
                break
        if hit is None:
            # sound-alikes: several words ("dentist chair"), non-words ("seedies"), and
            # words that sound exactly like a wordpool word ("flower" for FLOUR)
            for L in range(min(pool.max_words + 1, n - i), 0, -1):
                if L > 1 and any(g > MAX_ITEM_PAUSE_MS for g in pauses[i:i + L - 1]):
                    continue
                span = clean[i:i + L]
                if numbers and lx.parse_number(span[:1]) is not None:
                    break
                need = AUTO_ACCEPT_SIM
                if L == 1:
                    if lx.word_class(span[0], numbers) != OTHER:
                        continue      # "not" is never KNOT: sentence words stay sentence words
                    if ph.is_dictionary_word(span[0]):
                        need = HOMOPHONE_SIM      # another real word: only if it sounds identical
                near = pool.nearest(span, 1)
                if near and near[0][1] >= need and max((len(p) for p in near[0][0].prons), default=0) >= (3 if need > 0.99 else 4):
                    # a different spelling of the same sounds ("tyres", "flower" for FLOUR) is as good as exact
                    hit = (near[0][0], L, near[0][1] >= HOMOPHONE_SIM)
                    break
        if hit is not None:
            e, L, exact = hit
            out.append(Token(ITEM, t, e.out, clean[i:i + L], _conf(words[i:i + L]), entry=e, exact=exact, source=source))
            i += L
            continue
        # --- number ---
        if numbers:
            num = lx.parse_number(clean[i:], pauses[i:] if timed else None)
            if num is not None:
                v, L = num
                out.append(Token(NUMBER, t, str(v), clean[i:i + L], _conf(words[i:i + L]), value=v, source=source))
                i += L
                continue
        # --- stutter written with hyphens: "m-mud", "t-t-toe" -> try the last piece ---
        c = clean[i]
        if "-" in c:
            parts = [p for p in c.split("-") if p]
            if len(parts) >= 2 and all(len(p) <= 2 for p in parts[:-1]) and len(parts[-1]) >= 2:
                e = pool.exact([parts[-1]])
                if e is not None:
                    out.append(Token(ITEM, t, e.out, [parts[-1]], _conf(words[i:i + 1]) * 0.8, entry=e, stutter=True, source=source))
                    i += 1
                    continue
        # --- any other word ---
        kind = lx.word_class(c, value_mode=numbers)
        tok = Token(kind, t, re.sub(r"[^A-Z0-9']", "", c.upper()), [c], _conf(words[i:i + 1]), source=source)
        if kind in (OTHER, SPEECH, FILLER):
            tok.near = pool.nearest([c], 3)
            tok.dict_word = ph.is_dictionary_word(c)
            if numbers and c in lx.NUMBER_HOMOPHONES:
                tok.homophone_value = lx.NUMBER_HOMOPHONES[c]
        out.append(tok)
        i += 1
    return out


def token_similarity(a: Token, b: Token) -> float:
    """1.0 same thing; otherwise how alike they sound (0..1)."""
    if a.label == b.label:
        return 1.0
    if a.kind == NUMBER and b.kind == NUMBER:
        return 0.5
    if a.kind in (FILLER, NOISE) and b.kind in (FILLER, NOISE):
        return 0.8
    pa, pb = a.prons(), b.prons()
    s = ph.similarity(pa, pb) if pa and pb else 0.0
    if a.kind in (FILLER, NOISE, SPEECH) and b.kind in (FILLER, NOISE, SPEECH):
        s = max(s, 0.4)
    return s
