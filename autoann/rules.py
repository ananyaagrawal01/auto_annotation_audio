"""The lab's annotation rules, applied to the voted recognition result.

Source of the rules: the Annotation Gauntlet rulebook (AG_Intro.txt) and, for
Value Courier "free recall of pairs", the VCFROP event parser:

* A wordpool word is marked as that word (plurals count as the pool word), wherever
  it occurs, even inside a sentence.
* A clearly said word that is not in the wordpool is an intrusion: the word itself,
  with number -1.
* Everything else the participant voices (um, okay, sentences, unintelligible
  words) is a vocalization: one ``<>`` at its start.
* Anything lasting more than 1 s gets another ``<>`` at every full second.
* VCFROP: a spoken tip value is written as numerals ("15"), number -1; the event
  parser pairs it with the word said just before it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import lexicon as lx
from . import phonetics as ph
from .acoustic import Burst, Envelope, voiced_ms
from .consensus import VOC, Decision
from .lexicon import ITEM, NUMBER, OTHER, SPEECH, FILLER, NOISE
from .onsets import Unit, is_body, place_units
from .tokens import _spoken_ms

INTRUSION = "INTRUSION"
NOTE = "NOTE"               # not a mark: something for the review sheet only
PLACEHOLDER = "PLACEHOLDER" # "something, 44": a word said in the item's place
PLACEHOLDER_GAP_MS = 2500.0 # the value must follow within this long
SENTENCE_PAUSE_MS = 350.0   # words with less silence than this between them are said in one breath
VOC_JOIN_MS = 700.0         # vocalization words closer than this are one vocalization
VOC_MERGE_GAP_MS = 200.0    # vocalizations separated by less silence than this are one vocalization
MIN_SUPPORT = 0.34          # share of recognition passes that must have heard something
OWN_SOUND_BELOW = 0.5       # below this share, a unit must have a sound of its own to be kept
MIN_WORD_AGREEMENT = 0.5    # an out-of-pool word needs this much agreement to be written down
DISAGREE_BELOW = 0.75       # below this share of the vote, the mark is flagged for review
MAX_PHONES_PER_S = 18.0     # faster than anyone speaks; more words than this in one sound means some are invented
# Rulebook: an unclear word is taken as a wordpool word, a word of the current list first.
LIST_LEAN_WORD = 0.85       # a real word this close in sound to a word on the list is taken as the list word
LIST_LEAN_UNCLEAR = 0.70    # a non-word (the recogniser's rendering of something unclear) needs less
POOL_LEAN_WORD = 0.85       # the same for a wordpool word that is not on the list, if it is long enough
POOL_LEAN_UNCLEAR = 0.75    # ("yodo" for YOYO)
POOL_LEAN_MIN_PHONES = 4    # ("color" for COLLAR yes; "bad" for BAT no: too little to go on)
SPAN_LEAN = 0.75            # two or three words together that sound like a list item of several words
LEAN = "LEAN"
ACOUSTIC_VOC_MIN_MS = 150.0            # an untranscribed sound must last this long ...
ACOUSTIC_VOC_BELOW_SPEECH_DB = 17.0    # ... be within this many dB of the loudest speech ...
#                                        ... and be voiced for most of its length, to be marked <>

_UNTRANSCRIBED = "voiced sound that no recognition pass transcribed (um / uh?)"

_NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
              "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS_WORDS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}


def number_words(v: int) -> list[str]:
    if v < 20:
        return [_NUM_WORDS[v]]
    if v < 100:
        t, u = divmod(v, 10)
        return [_TENS_WORDS[t * 10]] + ([_NUM_WORDS[u]] if u else [])
    if v < 1000:
        h, r = divmod(v, 100)
        return [_NUM_WORDS[h], "hundred"] + (number_words(r) if r else [])
    return [str(v)]


@dataclass
class Event:
    kind: str                      # ITEM | NUMBER | INTRUSION | VOC
    text: str                      # written word ("<>" for VOC)
    num: int = -1                  # wordpool number
    unit: Unit | None = None
    onset_ms: float = 0.0
    end_ms: float = 0.0
    confidence: float = 1.0        # 0..1
    flags: list[str] = field(default_factory=list)
    heard: str = ""                # what the recogniser(s) heard, for the review sheet
    n_cont: int = 0                # number of +1 s continuation marks
    tentative: bool = False        # heard by few passes: keep only if it has a sound of its own
    support: float = 1.0
    last_tau_ms: float = 0.0       # time of the last word folded into this event (vocalization runs)
    acoustic_only: bool = False
    n_phones: int = 0              # how many speech sounds it takes to say (0 = unknown)
    mark_ms: float = 0.0           # where the mark is written (the onset, or mid-word)


def _count_phones(words: list[str]) -> int:
    n = 0
    for w in words:
        if w.isdigit():
            n += _count_phones(number_words(int(w))) if int(w) < 1000 else 4
            continue
        prons = ph.pronunciations(w)
        n += min((len(p) for p in prons), default=3)
    return n


def _first_class(words: list[str]) -> tuple[str, bool]:
    if not words:
        return "", False
    w = words[0]
    if w.isdigit():
        w = number_words(int(w))[0] if int(w) < 1000 else w
    pr = ph.pronunciations(w)
    return ph.first_sound_class(pr), ph.starts_with_s_cluster(pr)


def apply(decisions: list[Decision], numbers: bool, value_range: tuple[int, int] = (1, 50),
          joiner: str = " ", list_items: list = ()) -> list[Event]:
    """Decisions (time ordered) -> events, before acoustic placement. `joiner` is put between
    the words of an intrusion of several words ("ICE CREAM", or "ICE_CREAM" where the wordpool
    itself is written with underscores)."""
    ds = [d for d in sorted(decisions, key=lambda d: d.t_ms)]
    n = len(ds)

    def pause_between(a: int, b: int) -> float:
        """Silence between decisions a < b: the gap between their start times less the
        time it takes to say a (the recogniser only reports where words start)."""
        da = ds[a]
        said = da.words or (da.voc_words[:1] if da.voc_words else [])
        return ds[b].t_ms - da.t_ms - sum(_spoken_ms(w) for w in said)

    def same_breath(i: int, j: int) -> bool:
        a, b = min(i, j), max(i, j)
        return pause_between(a, b) < SENTENCE_PAUSE_MS

    def spoken_neighbour(i: int) -> bool:
        """Is decision i said in one breath with ordinary sentence words?"""
        for j in (i - 1, i + 1):
            if 0 <= j < n and same_breath(i, j) and ds[j].support >= MIN_SUPPORT:
                if (ds[j].kind == VOC and ds[j].voc_kind == SPEECH) or ds[j].kind == OTHER:
                    return True
        return False

    def number_neighbour(i: int) -> bool:
        """Is decision i said in one breath with a real number? ("for fifteen", "to twenty":
        then "for"/"to" are just words, not 4 and 2.)"""
        for j in (i - 1, i + 1):
            if 0 <= j < n and same_breath(i, j) and ds[j].kind == NUMBER:
                return True
        return False

    def list_word(d: Decision):
        """The wordpool word that this out-of-pool word sounds like, if close enough: a word
        of the current list first, then any long enough wordpool word."""
        need = LIST_LEAN_WORD if d.dict_word else LIST_LEAN_UNCLEAR
        for e, sim in d.near:
            if e.in_list and sim >= need:
                return e, sim
        need = POOL_LEAN_WORD if d.dict_word else POOL_LEAN_UNCLEAR
        for e, sim in d.near:
            if sim >= need and min((len(p) for p in e.prons), default=0) >= POOL_LEAN_MIN_PHONES:
                return e, sim
        return None

    def placeholder_word(i: int):
        """In a value-recall task a participant who cannot get the item may still give the
        value: "something, 44", "blank, 12". The word stands in the item's place and is
        written as said, so the value has something to attach to. It must be one clearly
        heard real word, said on its own, with a value straight after it."""
        d = ds[i]
        if d.kind != VOC or d.voc_kind != SPEECH or not d.voc_words or spoken_neighbour(i):
            return None
        word = max(set(w.lower() for w in d.voc_words), key=[w.lower() for w in d.voc_words].count)
        word = re.sub(r"[^a-z']", "", word)
        if not word or lx.word_class(word) == FILLER or word in lx.LEAD_IN_WORDS or not ph.is_dictionary_word(word) \
                or d.agreement < MIN_WORD_AGREEMENT:
            return None
        if i + 1 < n and ds[i + 1].kind == NUMBER and ds[i + 1].t_ms - d.t_ms < PLACEHOLDER_GAP_MS:
            return word
        return None

    # ---- 1. settle what each decision is ----
    kinds: list[str | None] = []
    leans: dict[int, tuple] = {}
    for i, d in enumerate(ds):
        weak = d.support < MIN_SUPPORT
        if d.kind in (ITEM, NUMBER):
            kinds.append(d.kind)
        elif d.kind == OTHER:
            in_sentence = spoken_neighbour(i) or (d.homophone_value is not None and numbers and number_neighbour(i))
            if weak:
                kinds.append(None)
            elif d.homophone_value is not None and numbers and not in_sentence:
                kinds.append("HOMOPHONE")
            elif not in_sentence and list_word(d) is not None:
                leans[i] = list_word(d)
                kinds.append(LEAN)
            elif not d.dict_word or d.agreement < MIN_WORD_AGREEMENT or in_sentence:
                kinds.append(VOC)
            else:
                kinds.append(INTRUSION)
        else:
            if weak:
                kinds.append(None)
            elif d.homophone_value is not None and numbers and not spoken_neighbour(i) and not number_neighbour(i) \
                    and d.voc_kind == SPEECH:
                kinds.append("HOMOPHONE")
            elif numbers and placeholder_word(i):
                kinds.append(PLACEHOLDER)
            else:
                kinds.append(VOC)

    # Two or three words said together and apart from any other talk: if together they sound
    # like a several-word item of the current list ("cart and balls" for COTTON BALLS) they
    # are that item; if they are clear out-of-pool words they are one intrusion of several
    # words ("ice cream", "tennis ball"), not a sentence.
    compound: dict[int, int] = {}          # index of first word -> index of last word
    i = 0
    while i < n:
        j = i
        while j + 1 < n and same_breath(j, j + 1):
            j += 1
        run = range(i, j + 1)              # a run of decisions said in one breath
        if 2 <= len(run) <= 3 and all(kinds[q] == VOC and ds[q].support >= OWN_SOUND_BELOW
                                      and (ds[q].kind == OTHER or ds[q].voc_kind == SPEECH) for q in run):
            said = [w for q in run for w in (ds[q].words or ds[q].voc_words[:1])]
            prons = ph.phrase_pronunciations(said)
            best = None
            for e in list_items:
                if len(e.words) < 2:
                    continue
                sim = ph.similarity(prons, e.prons) if prons else 0.0
                if sim >= SPAN_LEAN and (best is None or sim > best[1]):
                    best = (e, sim)
            if best is not None:
                leans[i] = best
                kinds[i] = LEAN
                for q in range(i + 1, j + 1):
                    kinds[q] = None
            elif all(ds[q].kind == OTHER and ds[q].dict_word and ds[q].agreement >= MIN_WORD_AGREEMENT
                     and ds[q].homophone_value is None for q in run):
                compound[i] = j
                kinds[i] = "COMPOUND"
                for q in range(i + 1, j + 1):
                    kinds[q] = None
        i = j + 1

    # An out-of-pool word said on its own is an intrusion; if the same word then comes
    # up again inside a sentence ("...I don't know if it was badger") it is marked again.
    said_alone = {ds[i].text for i in range(n) if kinds[i] == INTRUSION}
    for i, d in enumerate(ds):
        if kinds[i] == VOC and d.kind == OTHER and d.text in said_alone and d.agreement >= MIN_WORD_AGREEMENT:
            kinds[i] = INTRUSION

    # Stutter ("t.. toe"): the mark goes at the first attempt.
    tau_override: dict[int, float] = {}
    for i in range(n - 1):
        d, nx = ds[i], ds[i + 1]
        if kinds[i] != VOC or kinds[i + 1] != ITEM or nx.t_ms - d.t_ms > 1500.0:
            continue
        frag = re.sub(r"[^a-z]", "", (d.text if d.kind == OTHER else (d.voc_words[0] if d.voc_words else "")).lower())
        word = nx.entry.words[0] if nx.entry and nx.entry.words else ""
        if not frag or not word or len(frag) > 3 or ph.is_dictionary_word(frag) or lx.word_class(frag) == FILLER:
            continue
        if frag[0] == word[0] or frag[-1] == word[0] or word.startswith(frag):
            kinds[i] = None
            tau_override[i + 1] = d.t_ms

    # ---- 2. things that depend on what came before ----
    wants_value = False          # an item was just said and no value has followed yet
    for i, d in enumerate(ds):
        k = kinds[i]
        if k == NUMBER:
            said_one = d.value == 1 and d.words[:1] == ["one"]
            if said_one and spoken_neighbour(i):
                kinds[i] = VOC               # "this one", "not one", "one more"
            else:
                wants_value = False
        elif k == "HOMOPHONE":
            if wants_value:
                wants_value = False
            else:
                kinds[i] = VOC
        elif k in (ITEM, INTRUSION, LEAN, "COMPOUND", PLACEHOLDER):
            wants_value = True

    # ---- 3. build events ----
    events: list[Event] = []
    i = 0
    while i < n:
        d, k = ds[i], kinds[i]
        if k is None:
            i += 1
            continue
        heard = " / ".join(dict.fromkeys(m.text for m in d.slot.members.values())) if d.slot else d.text
        conf = max(0.0, min(1.0, d.agreement * min(1.0, d.support / 0.8)))
        if k == ITEM:
            cls, sc = _first_class(d.entry.words)
            ev = Event(ITEM, d.entry.out, d.entry.num, Unit(tau_override.get(i, d.t_ms), cls, sc, d.time_uncertain),
                       confidence=conf, heard=heard, support=d.support, n_phones=_count_phones(d.entry.words))
            ev.flags += d.notes
            if d.agreement < DISAGREE_BELOW and not any(s.startswith("passes disagreed") for s in d.notes):
                ev.flags.append(f"passes disagreed: heard {heard.lower()}")
            if i in tau_override:
                ev.flags.append("stutter: marked at the first attempt")
            ev.tentative = d.support < OWN_SOUND_BELOW
            events.append(ev)
        elif k == LEAN:
            e, sim = leans[i]
            cls, sc = _first_class(e.words)
            ev = Event(ITEM, e.out, e.num, Unit(d.t_ms, cls, sc, d.time_uncertain), confidence=conf * 0.7, heard=heard,
                       support=d.support, n_phones=_count_phones(e.words))
            ev.flags.append(f'heard "{d.text.lower()}"; taken as the {"list" if e.in_list else "wordpool"} word {e.out}, '
                            f'which sounds like it ({sim:.2f})')
            ev.tentative = d.support < OWN_SOUND_BELOW
            events.append(ev)
        elif k == NUMBER:
            cls, sc = _first_class(number_words(d.value) if d.value < 1000 else d.words)
            ev = Event(NUMBER, str(d.value), -1, Unit(d.t_ms, cls, sc, d.time_uncertain), confidence=conf, heard=heard,
                       support=d.support, n_phones=_count_phones([str(d.value)]))
            ev.flags += d.notes
            # A value feeds the participant's bonus, so any pass that heard another number is reported.
            others = [lab[2:] for lab, _ in d.alternatives if lab.startswith("N:")]
            if d.agreement < DISAGREE_BELOW:
                ev.flags.append(f"passes disagreed: heard {heard.lower()}")
            elif others:
                ev.flags.append(f"{d.value} or {' or '.join(others)}? a recognition pass heard {' and one heard '.join(others)}")
            ev.tentative = d.support < OWN_SOUND_BELOW
            if not (value_range[0] <= d.value <= value_range[1]):
                ev.flags.append(f"value outside {value_range[0]}-{value_range[1]}")
            events.append(ev)
        elif k == "HOMOPHONE":
            v = d.homophone_value
            cls, sc = _first_class(number_words(v))
            as_heard = d.text.lower() if d.text != "<>" else (d.voc_words[0].lower() if d.voc_words else "?")
            ev = Event(NUMBER, str(v), -1, Unit(d.t_ms, cls, sc, d.time_uncertain), confidence=conf * 0.6, heard=heard,
                       support=d.support, n_phones=_count_phones([str(v)]))
            ev.flags.append(f'recognised as "{as_heard}"; taken as the number {v}')
            events.append(ev)
        elif k == "COMPOUND":
            parts = [ds[q] for q in range(i, compound[i] + 1)]
            text = joiner.join(re.sub(r"[^A-Z0-9]", "", q.text.upper()) for q in parts)
            cls, sc = _first_class(d.words)
            ev = Event(INTRUSION, text, -1, Unit(d.t_ms, cls, sc, d.time_uncertain),
                       confidence=min(max(0.0, min(1.0, q.agreement * min(1.0, q.support / 0.8))) for q in parts),
                       heard=" ".join(q.text.lower() for q in parts), support=min(q.support for q in parts),
                       n_phones=sum(_count_phones(q.words) for q in parts))
            ev.flags.append("not in the wordpool (an intrusion of several words?)")
            events.append(ev)
        elif k == PLACEHOLDER:
            word = placeholder_word(i)
            cls, sc = _first_class([word])
            ev = Event(INTRUSION, re.sub(r"[^A-Z0-9]", "", word.upper()), -1, Unit(d.t_ms, cls, sc, d.time_uncertain),
                       confidence=conf, heard=heard, support=d.support, n_phones=_count_phones([word]))
            ev.tentative = d.support < OWN_SOUND_BELOW
            ev.flags.append(f'"{word}" said in place of an item, with a value after it; written as said')
            events.append(ev)
        elif k == INTRUSION:
            cls, sc = _first_class(d.words)
            ev = Event(INTRUSION, re.sub(r"[^A-Z0-9]", "", d.text.upper()) or d.text, -1,
                       Unit(d.t_ms, cls, sc, d.time_uncertain), confidence=conf, heard=heard, support=d.support,
                       n_phones=_count_phones(d.words))
            ev.tentative = d.support < OWN_SOUND_BELOW
            ev.flags.append("not in the wordpool (intrusion?)")
            ev.flags += [s for s in d.notes if s.startswith("sounds like")]
            events.append(ev)
        else:   # VOC: fold the following vocalization words into one event
            j = i
            words, notes = [], []
            while j < n and kinds[j] == VOC and (j == i or ds[j].t_ms - ds[j - 1].t_ms < VOC_JOIN_MS):
                dj = ds[j]
                if dj.kind == OTHER:
                    words.append(dj.text.lower())
                    if any("not an English word" in s for s in dj.notes) or dj.agreement < MIN_WORD_AGREEMENT:
                        near = [s for s in dj.notes if s.startswith("sounds like")]
                        notes.append(f'unclear word "{dj.text.lower()}"' + (f" ({near[0]})" if near else ""))
                elif dj.kind == NUMBER:
                    words.append("one")
                else:
                    words.append((dj.voc_words[0] if dj.voc_words else "?").lower())
                j += 1
            first = ds[i]
            fw = [first.words[0]] if (first.kind == OTHER and first.words) else [w for w in [lx.clean(words[0])] if w]
            cls, _ = _first_class(fw)
            sup = max(ds[q].support for q in range(i, j))
            ev = Event(VOC, "<>", -1, Unit(first.t_ms, cls, False, first.time_uncertain),
                       confidence=max(0.0, min(1.0, first.support / 0.8)), heard=" ".join(words), support=sup,
                       n_phones=_count_phones([lx.clean(w) for w in words if lx.clean(w)]))
            ev.tentative = sup < OWN_SOUND_BELOW
            ev.flags += notes
            ev.last_tau_ms = ds[j - 1].t_ms
            events.append(ev)
            i = j
            continue
        i += 1
    return events


def place(events: list[Event], env: Envelope, bursts: list[Burst], x, sr: int) -> list[Event]:
    """Give every event an onset and an end; drop recogniser-only ghosts; add
    vocalizations that were heard by nobody but are plainly in the audio."""
    events = sorted(events, key=lambda e: e.unit.tau_ms)
    place_units(env, bursts, [e.unit for e in events])

    # Nobody can say "twenty two, twenty three, thirty two" in 0.8 s. When the words placed in
    # one stretch of sound could not physically fit in it, some of them were invented by the
    # recogniser: drop the least-supported ones until the rest fit.
    impossible: set[int] = set()
    i = 0
    while i < len(events):
        j = i
        while j + 1 < len(events) and events[i].unit.body >= 0 and events[j + 1].unit.body == events[i].unit.body:
            j += 1
        group = events[i:j + 1]
        while len(group) >= 2:
            span = max(e.unit.end_ms for e in group) - min(e.unit.onset_ms for e in group)
            phones = sum(e.n_phones for e in group)
            if phones * 1000.0 / max(span, 50.0) <= MAX_PHONES_PER_S:
                break
            weak = [e for e in group if e.support < 0.99]
            if not weak:
                break
            victim = min(weak, key=lambda e: (e.support, e.confidence))
            group.remove(victim)
            impossible.add(id(victim))
        i = j + 1
    if impossible:
        events = [e for e in events if id(e) not in impossible]
        place_units(env, bursts, [e.unit for e in events])

    kept: list[Event] = []
    for i, e in enumerate(events):
        if e.unit.body < 0 and e.support < 0.99:
            continue                    # not every pass heard it, and there is no sound there: invented
        if e.tentative:
            # Heard by a minority of passes: believe it only if it has a sound of its own.
            if e.unit.body < 0:
                continue
            shares = any(0 <= j < len(events) and events[j].unit.body == e.unit.body and not events[j].tentative
                         for j in (i - 1, i + 1))
            if shares:
                continue
            e.flags.append(f"heard by a minority of recognition passes ({e.support:.0%})")
        e.onset_ms = e.unit.onset_ms
        e.end_ms = e.unit.end_ms
        if e.unit.body < 0:
            e.flags.append("no clear sound found here; time is the recogniser's guess")
        elif not e.unit.precise:
            e.flags.append("onset approximate (runs on from the sound before it)")
        if e.unit.time_uncertain:
            e.flags.append("time uncertain")
        kept.append(e)
    events = kept

    # A vocalization made of several words lasts until its last word has been said.
    from .acoustic import audible_end
    for i, e in enumerate(events):
        if e.kind == VOC and e.last_tau_ms > e.unit.tau_ms:
            limit = events[i + 1].onset_ms if i + 1 < len(events) else env.duration_ms
            # the stretch of sound that carries the last word (the recogniser's time for it may
            # fall just after the sound is over, so look for the sound, not at that instant)
            last = [b for b in bursts if is_body(b, env) and e.onset_ms <= b.on_ms <= e.last_tau_ms + 150.0 and b.on_ms < limit]
            if last:
                end2 = audible_end(env, last[-1].on_ms, limit)
                e.end_ms = max(e.end_ms, min(end2, limit))

    # ---- sounds nobody transcribed ----
    claimed = [(e.onset_ms - 60.0, e.end_ms + 60.0) for e in events]
    last = len(env.t_ms) - 1
    free = [b for b in bursts if is_body(b, env)
            and b.i0 > 2 and b.i1 < last - 2           # sound cut by the start/end of the file: the recall beep
            and not any(a <= b.on_ms <= z or a <= b.off_ms <= z or (b.on_ms <= a and b.off_ms >= z) for a, z in claimed)]
    groups: list[list[Burst]] = []
    for b in free:
        if groups and b.on_ms - groups[-1][-1].off_ms < 250.0:
            groups[-1].append(b)
        else:
            groups.append([b])
    for g in groups:
        on, off = g[0].on_ms, g[-1].off_ms
        if off - on < ACOUSTIC_VOC_MIN_MS:
            continue
        if max(b.level_db for b in g) < env.speech_peak_db - ACOUSTIC_VOC_BELOW_SPEECH_DB:
            continue                    # too faint to be the participant
        v = voiced_ms(x, sr, on, off)
        if v < 100.0 or v < 0.5 * (off - on):
            continue                    # mostly unvoiced: breath, rustle, bump
        u = Unit(on + 40.0)
        u.onset_ms, u.how, u.precise, u.body = max(0.0, on - 5.0), "sound-start", True, 0
        ev = Event(VOC, "<>", -1, u, onset_ms=u.onset_ms, end_ms=off, confidence=0.5, heard="(not transcribed)", acoustic_only=True)
        ev.flags.append(_UNTRANSCRIBED)
        events.append(ev)
    events.sort(key=lambda e: e.onset_ms)

    # Vocalizations that follow one another without a real break are one vocalization
    # ("ummm I don't know"): one mark at its start, then one per full second.
    merged: list[Event] = []
    for e in events:
        p = merged[-1] if merged else None
        if p is not None and p.kind == VOC and e.kind == VOC and e.onset_ms - p.end_ms < VOC_MERGE_GAP_MS:
            if p.acoustic_only != e.acoustic_only:      # part transcribed, part not: no longer a doubtful sound on its own
                for q in (p, e):
                    q.flags = [f for f in q.flags if f != _UNTRANSCRIBED]
            p.end_ms = max(p.end_ms, e.end_ms)
            p.heard = (p.heard + " " + e.heard).strip()
            p.flags += [f for f in e.flags if f not in p.flags]
            p.acoustic_only = p.acoustic_only and e.acoustic_only
            p.confidence = max(p.confidence, e.confidence)
            continue
        merged.append(e)
    events = merged

    # ends cannot run past the next event
    for i, e in enumerate(events[:-1]):
        e.end_ms = min(e.end_ms, events[i + 1].onset_ms)

    # ---- continuation marks: one <> per full second ----
    for e in events:
        dur = e.end_ms - e.onset_ms
        e.n_cont = int(max(0.0, (dur - 1.0) // 1000.0))
        if 880.0 <= dur <= 1120.0:
            e.flags.append(f"lasts about 1 s ({dur:.0f} ms): check whether a second mark is needed")
    return events


def pair_notes(events: list[Event]) -> None:
    """Value Courier pairs: every recalled item is expected to be followed by its tip
    value, so a word without a value, or a value without a word, is worth a second
    listen (the recogniser may have missed something)."""
    words = [i for i, e in enumerate(events) if e.kind in (ITEM, INTRUSION)]
    lonely: list[int] = []
    last_word, has_value = None, False
    between: list[Event] = []          # vocalizations since the last word
    for i, e in enumerate(events):
        if e.kind in (ITEM, INTRUSION):
            if last_word is not None and not has_value:
                lonely.append(last_word)
            last_word, has_value = i, False
            between = []
        elif e.kind == VOC:
            between.append(e)
        elif e.kind == NUMBER:
            if last_word is None:
                e.flags.append("value with no word before it")
            elif has_value:
                e.flags.append("second value for the same word (the event parser keeps the last one)")
            else:
                # The lab's analysis pairs a value with the recall just before it and lets a
                # vocalization in between break the pair, so the doubtful ones are worth a look.
                w = events[last_word]
                if w.n_cont > 0:
                    w.flags.append(f"judged longer than 1 s, which puts a <> between this word and its value {e.text}: check its length")
                for v in between:
                    if v.acoustic_only:
                        v.flags.append("falls between a word and its value: keep it only if it is a real vocalization")
            has_value = True
            between = []
    if last_word is not None and not has_value:
        lonely.append(last_word)
    # If most words have no value this participant is simply not saying them: no point flagging each.
    if words and len(lonely) <= 0.5 * len(words):
        for i in lonely:
            events[i].flags.append("no value heard after this word")


def words_only(events: list[Event]) -> list[Event]:
    """The VCFROP convention: only words and values are marked, nothing else. Vocalizations
    and the one-per-second continuation marks go; a vocalization that might have been a
    mumbled word is kept as a note for the review sheet (it produces no mark)."""
    out: list[Event] = []
    for e in events:
        if e.kind == VOC:
            unclear = [f for f in e.flags if f.startswith("unclear word")]
            if unclear:
                e.kind, e.text, e.num, e.n_cont = NOTE, "", -1, 0
                e.flags = ["no mark written: sounded like talk, but one word was unclear"] + unclear
                out.append(e)
            continue
        e.n_cont = 0
        e.flags = [f for f in e.flags if not (f.startswith("lasts about 1 s") or f.startswith("judged longer than 1 s"))]
        out.append(e)
    return out


def untranscribed_to_notes(events: list[Event]) -> list[Event]:
    """Sounds that no recognition pass could turn into words (a hum, a throat noise, a
    mumble) are not written as marks; they go on the review sheet instead, for a person
    to decide. Vocalizations the recogniser heard as speech sounds ("um", "uh", "I don't
    know") are unaffected."""
    for e in events:
        if e.kind == VOC and e.acoustic_only:
            e.kind, e.text, e.num, e.n_cont = NOTE, "", -1, 0
            e.heard = "a voiced sound nobody could transcribe"
            e.flags = ["no mark written: could be an mm / hmm, or just a breath or noise; add a <> only if it is a vocalization"]
    return events
