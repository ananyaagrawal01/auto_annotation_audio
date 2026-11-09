"""Word pools, spoken numbers, and word classes.

Turns a recogniser's word sequence into typed tokens:

    ITEM    a wordpool entry (possibly several spoken words: "allergy medicine")
    NUMBER  a spoken value ("fifteen", "twenty three", "$15")  -> written as numerals
    FILLER  um / uh / okay ...                                 -> part of a vocalization
    SPEECH  ordinary sentence words ("I don't remember")       -> part of a vocalization
    NOISE   recogniser's rendering of a non-speech sound       -> part of a vocalization
    OTHER   any other word: an extra-list intrusion if said on its own
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import phonetics as ph

ITEM, NUMBER, FILLER, SPEECH, NOISE, OTHER = "ITEM", "NUMBER", "FILLER", "SPEECH", "NOISE", "OTHER"

FILLERS = set("""
um umm uhm uh uhh er erm ah ahh aah oh ooh hm hmm hmmm mm mmm mhm huh eh ugh ha haha hum ahem aha phew whew hmph
okay ok kay yeah yep yup yes no nope nah well so like right alright sorry oops whoops wait hello hi hey
bye thanks thank please god gosh damn shit wow jeez shoot
""".split())
FILLER_COMPOUNDS = {"mm-hmm", "uh-huh", "uh-oh", "mm-mm", "m-hm", "uh-uh", "nuh-uh"}

NOISE_WORDS = set("""
cough coughs coughing laugh laughs laughing laughter sigh sighs sighing groan groans sniff sniffs
gasp gasps breathing inhale exhale noise static click beep music silence stammering mumbling inaudible
""".split())

SPEECH_WORDS = set("""
i i'm i've i'll i'd im ive you you're youre your yours he she it it's its we they them me my mine his her our their
this that these those there here what which who whom whose when where why how
a an the and or but if then than because as of at by for with about against between into through during
before after above below to from up down in out on off over under again further once
is am are was were be been being have has had having do does did doing done don't dont doesn't didn't
can can't cant cannot could couldn't will won't would wouldn't shall should shouldn't may might must
not nor only own same too very just also even still already maybe really actually probably
think thinking thought know knew remember remembered forget forgot guess mean feel want need try trying tried
get got getting go going went gone come came say said saying see saw look let let's lets make made take took
keep give gave put tell told thing things something anything nothing everything
one ones other another any some all more most much many few lot lots last first next second sure
there's that's thats what's where's isn't aren't wasn't weren't haven't hasn't hadn't ain't
gonna wanna kinda sorta gotta else either neither both each every such ever never always now today yet
okay ok was said saying called named anymore anyway anyways anyhow totally definitely honestly obviously
basically literally exactly pretty stuff kinda
""".split())
# Deliberately absent: ordinary nouns and adjectives that also turn up in sentences ("time",
# "list", "word", "name", "man", "hard", "good"). Said on their own they are intrusions and
# must be written down; inside a sentence they are swept into the vocalization anyway.

# Extra sentence words for the Value Courier "item, tip" recall.
VALUE_SPEECH_WORDS = set("tip tips tipped dollar dollars buck bucks cent cents delivered delivery deliver store stores value worth".split())
# Words that lead into a number without standing for anything ("about fifteen", "maybe
# twenty", "for twelve", "it's thirty"): never a placeholder for a forgotten item.
LEAD_IN_WORDS = set("""
a an the and or but so then than to for of at by in on with from about around roughly approximately almost nearly
exactly definitely probably maybe perhaps like just only also even still over under up down
i i'd i'll i'm i've it it's its that that's this he she we they was is are be been
say said says think thought guess mean feel know remember um uh well okay ok oh ah yeah no not
""".split())

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
# Words a recogniser may write when a lone number was said.
NUMBER_HOMOPHONES = {"to": 2, "too": 2, "for": 4, "fore": 4, "ate": 8, "won": 1, "tin": 10, "tree": 3, "sex": 6,
                     "fort": 40, "forte": 40, "fifth": 50, "nein": 9, "tan": 10, "free": 3}
_MONEY_WORDS = {"dollar", "dollars", "buck", "bucks", "cent", "cents"}


def clean(tok: str) -> str:
    """lower-case, strip surrounding punctuation, keep inner apostrophes and hyphens"""
    t = tok.lower().replace("\u2019", "'")
    t = re.sub(r"^[^\w$]+|[^\w]+$", "", t)
    return t


def key_of(text: str) -> str:
    """Letters and digits only, upper-case: 'action_figures' -> 'ACTIONFIGURES'."""
    return re.sub(r"[^A-Z0-9]", "", text.upper().replace("&", "AND"))


def _variant_keys(key: str) -> set[str]:
    """Singular/plural spellings of a key."""
    v = {key}
    if key.endswith("IES") and len(key) > 4:
        v.add(key[:-3] + "Y")
    if key.endswith("ES") and len(key) > 3:
        v.add(key[:-2])
    if key.endswith("S") and not key.endswith("SS") and len(key) > 2:
        v.add(key[:-1])
    if not key.endswith("S"):
        v.add(key + "S")
        if key.endswith(("X", "Z", "CH", "SH")):
            v.add(key + "ES")
        if key.endswith("Y") and len(key) > 2 and key[-2] not in "AEIOU":
            v.add(key[:-1] + "IES")
    else:
        v.add(key + "ES")
    return v


def read_lines(path: str | Path) -> list[str]:
    """Lines of a text file, split the way Java's readLine does (so line numbers agree
    with Penn TotalRecall). UTF-8 if it decodes, otherwise Windows-1252."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    lines = re.split(r"\r\n|\r|\n", text)
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _collapse_doubles(key: str) -> str:
    """'CANNOLI' and 'CANOLLI' -> 'CANOLI': the same word up to doubled letters."""
    return re.sub(r"(.)\1+", r"\1", key)


@dataclass
class PoolEntry:
    num: int                       # 1-based line number in wordpool.txt
    text: str                      # as written in the file
    out: str                       # as it will appear in the annotation
    words: list[str]
    key: str
    prons: list[tuple[str, ...]] = field(default_factory=list)
    in_list: bool = False          # on the list being recalled

    def __hash__(self):
        return hash((self.num, self.key))


class Wordpool:
    def __init__(self, entries: list[PoolEntry]):
        self.entries = entries
        self.by_exact: dict[str, PoolEntry] = {}
        self.by_variant: dict[str, PoolEntry] = {}
        for e in entries:
            self.by_exact.setdefault(e.key, e)
        for e in entries:
            keys = set(_variant_keys(e.key))
            # "sweet-n-low" / "sweet and low"
            if any(w in ("n", "and") for w in e.words):
                alt = key_of("".join("AND" if w in ("n", "and") else w for w in e.words))
                alt2 = key_of("".join("N" if w in ("n", "and") else w for w in e.words))
                keys |= {alt, alt2}
            for k in keys:
                if k not in self.by_exact:
                    cur = self.by_variant.get(k)
                    if cur is None or (e.in_list and not cur.in_list):
                        self.by_variant[k] = e
        # Spellings that differ only in doubled letters. Wordpool files contain
        # misspellings ("canolli", "dumbells") where a recogniser writes the usual
        # spelling, and recognisers misspell too ("mozarella"). Only used when one of
        # the two spellings is not a dictionary word (see `respelled`), so that real
        # word pairs such as desert / dessert are never merged.
        self.by_collapsed: dict[str, PoolEntry] = {}
        for e in entries:
            if len(e.words) == 1 and len(e.key) >= 6:
                for k in _variant_keys(e.key):
                    self.by_collapsed.setdefault(_collapse_doubles(k), e)
        self.max_words = max((len(e.words) for e in entries), default=1)
        self._near_cache: dict[tuple, list] = {}

    # ---- construction -------------------------------------------------
    @classmethod
    def from_files(cls, wordpool_path: str | Path | None, lst_path: str | Path | None = None) -> "Wordpool":
        entries: list[PoolEntry] = []
        seen: set[str] = set()
        if wordpool_path and Path(wordpool_path).exists():
            for i, raw in enumerate(read_lines(wordpool_path), 1):
                t = raw.strip()
                if not t:
                    continue          # Penn TotalRecall skips blank lines but still counts them
                e = cls._entry(i, t)
                if e and e.key not in seen:
                    entries.append(e); seen.add(e.key)
        lst_keys: set[str] = set()
        lst_texts: list[str] = []
        if lst_path and Path(lst_path).exists():
            for raw in read_lines(lst_path):
                t = raw.strip()
                if t:
                    # some .lst files carry extra tab-separated columns; the word is first
                    t = t.split("\t")[0].strip()
                    lst_keys.add(key_of(t)); lst_texts.append(t)
        for e in entries:
            if e.key in lst_keys:
                e.in_list = True
        # list words missing from the wordpool file still count as valid words (number -1)
        for t in lst_texts:
            if key_of(t) not in seen:
                e = cls._entry(-1, t)
                if e:
                    e.in_list = True
                    entries.append(e); seen.add(e.key)
        return cls(entries)

    @staticmethod
    def _entry(num: int, text: str) -> PoolEntry | None:
        words = [w for w in re.split(r"[\s_\-]+", text.lower().replace("\u2019", "'")) if w]
        key = key_of(text)
        if not key:
            return None
        e = PoolEntry(num=num, text=text, out=text.upper(), words=words, key=key)
        e.prons = ph.phrase_pronunciations(words)
        return e

    # ---- lookup -------------------------------------------------------
    def exact(self, words: list[str]) -> PoolEntry | None:
        k = key_of("".join(words))
        if not k:
            return None
        e = self.by_exact.get(k)
        if e:
            return e
        return self.by_variant.get(k)

    def respelled(self, word: str) -> PoolEntry | None:
        """The wordpool entry that `word` is a doubled-letter misspelling of, if any."""
        k = key_of(word)
        if len(k) < 6:
            return None
        e = self.by_collapsed.get(_collapse_doubles(k))
        if e is None:
            return None
        if ph.is_dictionary_word(word) and ph.is_dictionary_word(e.words[0]):
            return None
        return e

    def nearest(self, words: list[str], k: int = 3) -> list[tuple[PoolEntry, float]]:
        """Wordpool entries that sound most like `words` (similarity 0..1)."""
        ck = tuple(words)
        if ck in self._near_cache:
            return self._near_cache[ck][:k]
        prons = ph.phrase_pronunciations(list(words))
        scored = []
        if prons:
            for e in self.entries:
                s = ph.similarity(prons, e.prons)
                if s > 0.45:
                    scored.append((e, s))
        scored.sort(key=lambda x: (-x[1], not x[0].in_list, x[0].num))
        self._near_cache[ck] = scored[:8]
        return scored[:k]

    def __len__(self):
        return len(self.entries)


# ---- numbers ---------------------------------------------------------------
def _digit_value(tok: str) -> int | None:
    t = tok.replace("$", "").replace(",", "")
    t = re.sub(r"(?<=\d)\.(0+)?$", "", t)          # "15." or "15.00"
    if re.fullmatch(r"\d{1,4}", t):
        return int(t)
    return None


def parse_number(tokens: list[str], gaps_ms: list[float] | None = None, max_join_gap_ms: float = 500.0):
    """Try to read a number starting at tokens[0].

    Returns (value, n_tokens_used) or None. `tokens` are cleaned lower-case words;
    `gaps_ms[i]` is the pause between the end of token i and the start of token i+1
    (so "twenty ... five" with a long pause stays two numbers).
    """
    if not tokens:
        return None

    def gap_ok(i: int) -> bool:
        return gaps_ms is None or i >= len(gaps_ms) or gaps_ms[i] <= max_join_gap_ms

    t0 = tokens[0]
    v = _digit_value(t0)
    n = 0
    if v is not None:
        n = 1
    else:
        parts = t0.split("-") if "-" in t0 else [t0]
        if len(parts) == 2 and parts[0] in _TENS and parts[1] in _UNITS and 0 < _UNITS[parts[1]] < 10:
            v, n = _TENS[parts[0]] + _UNITS[parts[1]], 1
        elif t0 in _TENS:
            v, n = _TENS[t0], 1
            if len(tokens) > 1 and tokens[1] in _UNITS and 0 < _UNITS[tokens[1]] < 10 and gap_ok(0):
                v += _UNITS[tokens[1]]; n = 2
        elif t0 in _UNITS:
            v, n = _UNITS[t0], 1
        elif t0 == "a" and len(tokens) > 1 and tokens[1] == "hundred" and gap_ok(0):
            v, n = 1, 1
        else:
            return None
        # "... hundred [and] <0-99>"
        if n < len(tokens) and tokens[n] == "hundred" and 0 < v < 10 and gap_ok(n - 1):
            v *= 100; n += 1
            m = n
            if m < len(tokens) and tokens[m] == "and" and gap_ok(m - 1):
                m += 1
            if m < len(tokens) and gap_ok(m - 1):
                rest = parse_number(tokens[m:], gaps_ms[m:] if gaps_ms else None, max_join_gap_ms)
                if rest and rest[0] < 100:
                    v += rest[0]; n = m + rest[1]
    # swallow "dollars" / "bucks"
    if n < len(tokens) and tokens[n] in _MONEY_WORDS and gap_ok(n - 1):
        n += 1
    return v, n


def word_class(tok: str, value_mode: bool = False) -> str:
    """FILLER / NOISE / SPEECH / OTHER for a cleaned word that is neither item nor number."""
    if not tok:
        return NOISE
    if any(ch in tok for ch in "[]()*"):
        return NOISE
    t = tok.strip("'")
    if t in FILLERS or t in FILLER_COMPOUNDS:
        return FILLER
    if re.fullmatch(r"(u+h+m*|u+m+|m+h*m*|h+m+|a+h+|e+r+m*|o+h+)", t):
        return FILLER
    if t in NOISE_WORDS:
        return NOISE
    if t in SPEECH_WORDS or (value_mode and t in VALUE_SPEECH_WORDS):
        return SPEECH
    if "'" in t and t.split("'")[0] in SPEECH_WORDS:
        return SPEECH
    if "-" in t and all(p in FILLERS or len(p) <= 1 for p in t.split("-")):   # "t-t-t", "m-mud" handled elsewhere
        return NOISE
    return OTHER
