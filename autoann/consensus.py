"""Combine several recognition passes ("views") of the same recording.

A recogniser's output for a hard stretch of audio flips with tiny changes to its
input (gain, a few milliseconds of shift), and different recognisers make different
mistakes. Instead of trusting one pass, each recording is decoded several ways and
the passes vote, word slot by word slot. The share of passes that agree is also the
most useful confidence signal for deciding what a person should double-check.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

from .lexicon import ITEM, NUMBER, FILLER, SPEECH, NOISE, OTHER, PoolEntry, key_of, _variant_keys
from .tokens import Token, token_similarity, _spoken_ms

VOC = "VOC"


@dataclass
class View:
    name: str
    tokens: list[Token]
    weight: float = 1.0
    t0_ms: float | None = None      # for untimed views: the stretch of audio they cover
    t1_ms: float | None = None

    @property
    def timed(self) -> bool:
        return self.t0_ms is None


@dataclass
class Slot:
    members: dict[str, Token] = field(default_factory=dict)    # view name -> token
    t_ms: float = 0.0
    time_uncertain: bool = False

    def add(self, view: str, tok: Token):
        self.members[view] = tok
        ts = [m.t_ms for m in self.members.values() if m.t_ms is not None]
        if ts:
            self.t_ms = float(median(ts))

    def rep(self) -> list[Token]:
        return list(self.members.values())


def _sim_to_slot(slot: Slot, tok: Token) -> float:
    return max(token_similarity(m, tok) for m in slot.members.values())


def _align(costs_match, n: int, m: int, skip_a: float, skip_b: float):
    """Needleman-Wunsch. costs_match(i, j) -> cost or None (not allowed).
    Returns list of (i, j) matches."""
    INF = 1e18
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, how = INF, 0
            if i > 0 and D[i - 1][j] + skip_a < best:
                best, how = D[i - 1][j] + skip_a, 1
            if j > 0 and D[i][j - 1] + skip_b < best:
                best, how = D[i][j - 1] + skip_b, 2
            if i > 0 and j > 0:
                c = costs_match(i - 1, j - 1)
                if c is not None and D[i - 1][j - 1] + c < best:
                    best, how = D[i - 1][j - 1] + c, 3
            D[i][j], bt[i][j] = best, how
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        how = bt[i][j]
        if how == 3:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif how == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def build_slots(views: list[View], max_dt_ms: float = 450.0) -> list[Slot]:
    slots: list[Slot] = []
    # ---- views that carry word times ----
    for v in [v for v in views if v.timed]:
        toks = [t for t in v.tokens if t.t_ms is not None]
        if not slots:
            for t in toks:
                s = Slot(); s.add(v.name, t); slots.append(s)
            continue

        def cost(i, j, slots=slots, toks=toks):
            dt = abs(slots[i].t_ms - toks[j].t_ms)
            if dt > max_dt_ms:
                return None
            sim = _sim_to_slot(slots[i], toks[j])
            if sim < 0.3 and dt > 220.0:
                return None
            return dt / 250.0 + (1.0 - sim)

        pairs = _align(cost, len(slots), len(toks), 0.9, 0.9)
        used = set()
        for i, j in pairs:
            slots[i].add(v.name, toks[j]); used.add(j)
        for j, t in enumerate(toks):
            if j not in used:
                s = Slot(); s.add(v.name, t); slots.append(s)
        slots.sort(key=lambda s: s.t_ms)

    # ---- views without word times (aligned by order and sound) ----
    for v in [v for v in views if not v.timed]:
        idx = [k for k, s in enumerate(slots) if v.t0_ms - 200 <= s.t_ms <= v.t1_ms + 200]
        toks = v.tokens

        def cost(i, j, idx=idx, toks=toks):
            sim = _sim_to_slot(slots[idx[i]], toks[j])
            if sim < 0.35:
                return None
            return 1.0 - sim

        pairs = _align(cost, len(idx), len(toks), 0.55, 0.55)
        matched = {j: idx[i] for i, j in pairs}
        for j, k in matched.items():
            slots[k].add(v.name, toks[j])
        # unmatched tokens become new slots, placed between their matched neighbours
        new = []
        for j, t in enumerate(toks):
            if j in matched:
                continue
            prev_t = max([slots[matched[q]].t_ms for q in matched if q < j], default=v.t0_ms)
            next_t = min([slots[matched[q]].t_ms for q in matched if q > j], default=v.t1_ms)
            s = Slot(time_uncertain=True)
            s.members[v.name] = t
            # several unmatched tokens in a row are spread evenly
            run = [q for q in range(len(toks)) if q not in matched and
                   max([p for p in matched if p < q], default=-1) == max([p for p in matched if p < j], default=-1)]
            pos = (run.index(j) + 1) / (len(run) + 1)
            s.t_ms = prev_t + (next_t - prev_t) * pos
            new.append(s)
        slots.extend(new)
        slots.sort(key=lambda s: s.t_ms)
    return slots


@dataclass
class Decision:
    kind: str                         # ITEM, NUMBER, OTHER (intrusion candidate) or VOC
    text: str
    t_ms: float
    entry: PoolEntry | None = None
    value: int | None = None
    agreement: float = 1.0            # share of the vote behind this label
    support: float = 1.0              # share of passes that heard anything here
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    time_uncertain: bool = False
    words: list[str] = field(default_factory=list)
    voc_words: list[str] = field(default_factory=list)   # what the vocalization sounded like
    voc_kind: str = ""                # FILLER / SPEECH / NOISE for VOC decisions
    slot: Slot | None = None
    homophone_value: int | None = None
    near: list[tuple[PoolEntry, float]] = field(default_factory=list)   # OTHER: closest wordpool entries
    dict_word: bool = True            # OTHER: an English word as recognised?


def _is_part_of(tok: Token, item: Token) -> bool:
    """Is `tok` (one word) one of the words of a several-word wordpool item some other pass heard whole?"""
    if item.entry is None or len(item.entry.words) < 2 or len(tok.words) != 1:
        return False
    k = key_of(tok.words[0])
    return any(k in _variant_keys(key_of(w)) for w in item.entry.words)


def decide(slots: list[Slot], views: list[View], min_support: float = 0.34) -> list[Decision]:
    wsum_all = sum(v.weight for v in views)
    weights = {v.name: v.weight for v in views}
    out: list[Decision] = []
    absorb_views: set[str] = set()      # passes that heard a several-word item in pieces ...
    absorb_until = -1.0                 # ... whose remaining pieces, up to this time, are part of that item
    for s in slots:
        if s.t_ms <= absorb_until and set(s.members) <= absorb_views \
                and all(m.kind not in (ITEM, NUMBER) for m in s.members.values()):
            continue
        covering = sum(v.weight for v in views if v.timed or (v.t0_ms - 200 <= s.t_ms <= v.t1_ms + 200)) or wsum_all
        scores: dict[str, float] = {}
        best_tok: dict[str, Token] = {}
        present = 0.0
        for vname, tok in s.members.items():
            w = weights.get(vname, 1.0) * (0.5 + 0.5 * tok.conf)
            present += weights.get(vname, 1.0)
            if tok.kind in (FILLER, SPEECH, NOISE):
                lab = VOC
            else:
                lab = tok.label
            if tok.kind == ITEM:
                w *= 1.25 if tok.entry.in_list else 1.12
                if not tok.exact:
                    w *= 0.9
            scores[lab] = scores.get(lab, 0.0) + w
            if lab not in best_tok or tok.conf > best_tok[lab].conf:
                best_tok[lab] = tok
            # a word that merely sounds like a wordpool entry lends that entry part of its vote
            if tok.kind in (OTHER, SPEECH, FILLER) and tok.near:
                for e, sim in tok.near[:2]:
                    credit = max(0.0, (sim - 0.6) / 0.4)
                    if credit <= 0:
                        continue
                    credit *= 0.9 if (tok.kind == OTHER and not tok.dict_word) else 0.45
                    if e.in_list:
                        credit *= 1.2
                    lab2 = f"I:{e.key}"
                    scores[lab2] = scores.get(lab2, 0.0) + w * credit
                    if lab2 not in best_tok:
                        best_tok[lab2] = Token(ITEM, tok.t_ms, e.out, tok.words, tok.conf, entry=e, exact=False, source=tok.source)
        total = sum(scores.values())
        support = present / covering
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top, top_score = ranked[0]
        tok = best_tok[top]
        lean_note = None
        if tok.kind == OTHER and len(ranked) > 1:
            # Rulebook: "when a word is unclear ... err on the side of words that are part
            # of the wordpool", list words first. The passes disagreeing is what unclear
            # looks like here: if some pass heard a wordpool word outright and the leading
            # non-pool word sounds like it, take the wordpool word.
            heard_items = [m for m in s.members.values() if m.kind == ITEM and m.exact]
            cands = []
            for m in heard_items:
                sim = token_similarity(tok, m)
                if _is_part_of(tok, m):
                    sim = 1.0                   # "protein" where other passes heard "protein shakes"
                if sim >= 0.7:
                    cands.append((m.entry.in_list, sim, m))
            if cands:
                cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
                m = cands[0][2]
                lean_note = f'passes disagreed ("{tok.text.lower()}" / "{m.entry.out.lower()}"); took the wordpool word'
                top = m.label
                top_score = scores.get(top, 0.0)
                tok = best_tok.get(top, m)
        d = Decision(kind=VOC, text="<>", t_ms=s.t_ms, agreement=top_score / total if total else 0.0, support=support,
                     time_uncertain=s.time_uncertain or all(m.t_ms is None for m in s.members.values()), slot=s)
        d.alternatives = [(lab, sc / total) for lab, sc in ranked[1:4]]
        # members that are really present under this label
        direct = [m for m in s.members.values() if (VOC if m.kind in (FILLER, SPEECH, NOISE) else m.label) == top]
        if top == VOC:
            d.kind = VOC
            d.voc_words = [m.text for m in direct]
            kinds = [m.kind for m in direct]
            d.voc_kind = max(set(kinds), key=kinds.count) if kinds else SPEECH
            hv = [m.homophone_value for m in direct if m.homophone_value is not None]
            if hv and len(hv) >= max(1, len(direct) // 2):
                d.homophone_value = max(set(hv), key=hv.count)
        elif tok.kind == ITEM:
            d.kind, d.text, d.entry, d.words = ITEM, tok.entry.out, tok.entry, tok.words
            if lean_note:
                d.notes.append(lean_note)
            inexact = [m for m in direct if not m.exact]
            if not direct:
                d.notes.append("sound-alike: no pass heard this wordpool word outright")
            elif len(inexact) * 2 >= len(direct):
                said = ", ".join(dict.fromkeys('"' + " ".join(m.words) + '"' for m in inexact))
                d.notes.append(f"sound-alike match to the wordpool: {len(inexact)} of {len(direct)} passes heard {said}")
            if any(m.stutter for m in direct):
                d.notes.append("stutter")
        elif tok.kind == NUMBER:
            d.kind, d.text, d.value, d.words = NUMBER, str(tok.value), tok.value, tok.words
        else:   # OTHER word
            d.kind, d.text, d.words = OTHER, tok.text, tok.words
            hv = [m.homophone_value for m in direct if m.homophone_value is not None]
            if hv:
                d.homophone_value = max(set(hv), key=hv.count)
            d.near, d.dict_word = list(tok.near), tok.dict_word
            if not tok.dict_word:
                d.notes.append("not an English word as recognised")
            if tok.near:
                d.notes.append("sounds like wordpool: " + ", ".join(f"{e.out} ({sim:.2f})" for e, sim in tok.near[:3]))
        if support < min_support:
            d.notes.append(f"heard by only {present:.0f} of {covering:.0f} passes")
        if d.kind == ITEM and d.entry is not None and len(d.entry.words) > 1:
            absorb_views = {vn for vn, m in s.members.items() if not (m.kind == ITEM and m.entry is d.entry)}
            absorb_until = s.t_ms + sum(_spoken_ms(w) for w in d.entry.words) + 400.0
        out.append(d)
    return out
