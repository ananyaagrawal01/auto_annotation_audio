"""End-to-end annotation of one recall recording."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import rules
from .acoustic import Burst, Envelope, compute_envelope, find_bursts
from .annfile import Mark, VOCALIZATION
from .asr import Word
from .audio import peak_normalize, resample
from .consensus import View, build_slots, decide
from .lexicon import Wordpool
from .tokens import tokenize
from .views import DEFAULT_VIEWS, ViewSpec, render

MID_WORD_MAX_MS = 500.0

EXTRA_VIEWS = [ViewSpec("g60s40", 0.6, 40.0), ViewSpec("g05s67", 0.05, 67.0),
               ViewSpec("fast2", 0.5, 20.0, (50, 53)), ViewSpec("slow2", 0.9, 0.0, (53, 50))]


@dataclass
class Config:
    numbers: bool = False          # spoken numbers are answers (Value Courier pairs) -> written as numerals
    n_views: int = 5               # recognition passes with the main recogniser (1-9)
    whisper: str | None = None     # also consult Whisper: "turbo", "small.en", "base.en"
    threads: int | None = None
    value_range: tuple[int, int] = (1, 50)   # values outside this range are flagged for review
    vocalizations: bool = True     # False: write only words and values, no <> marks at all
    all_sounds: bool = False       # True: also mark voiced sounds no recognition pass could transcribe (hums, mumbles)
    mark_at: str = "start"         # "start": 5 ms before the sound (the gauntlet rule); "middle": halfway through the word

    def view_specs(self) -> list[ViewSpec]:
        return (DEFAULT_VIEWS + EXTRA_VIEWS)[: max(1, min(9, self.n_views))]


@dataclass
class FileResult:
    marks: list[Mark]
    events: list[rules.Event]
    duration_ms: float
    n_views: int
    env: Envelope | None = None
    bursts: list[Burst] = field(default_factory=list)

    @property
    def n_flagged(self) -> int:
        return sum(1 for e in self.events if e.flags)


class Engine:
    """Loaded recognisers (created once, reused for every file)."""

    def __init__(self, cfg: Config):
        from .asr import Parakeet, Whisper
        self.cfg = cfg
        self.parakeet = Parakeet(cfg.threads)
        self.whisper = Whisper(cfg.whisper, cfg.threads) if cfg.whisper else None

    def timed_views(self, x16: np.ndarray) -> dict[str, list[Word]]:
        out: dict[str, list[Word]] = {}
        pieces = split_long(x16)
        for spec in self.cfg.view_specs():
            words: list[Word] = []
            for a, b in pieces:
                y, scale, off = render(x16[a:b], spec)
                tr = self.parakeet.transcribe(y)
                for w in tr.words:
                    w.t_ms = w.t_ms * scale - off + a / 16.0
                words += tr.words
            out[spec.name] = words
        return out

    @property
    def note(self) -> str:
        """One line for file headers: what produced the marks."""
        s = f"Recogniser: Parakeet TDT 0.6b v2, {len(self.cfg.view_specs())} passes"
        if self.whisper is not None:
            s += f" + {self.whisper.name}"
        return s

    def untimed_views(self, x16: np.ndarray, bursts: list[Burst]) -> list[tuple[str, float, float, list[Word]]]:
        if self.whisper is None:
            return []
        out = []
        for a, b in whisper_windows(len(x16) / 16.0, bursts):
            seg = peak_normalize(x16[int(a * 16):int(b * 16)])
            tr = self.whisper.transcribe(seg)
            out.append((f"{self.whisper.name}@{a / 1000:.0f}s", a, b, tr.words))
        return out


def split_long(x16: np.ndarray, max_s: float = 90.0, search_s: float = 30.0) -> list[tuple[int, int]]:
    """Cut a long recording (16 kHz samples) into pieces of at most `max_s` seconds for the
    recogniser, each cut at the quietest moment of the last `search_s` seconds. A normal
    recall period (75 s) is a single piece."""
    n = len(x16)
    if n <= int((max_s + 15.0) * 16000):
        return [(0, n)]
    win = 4800                                  # 300 ms
    c = np.concatenate([[0.0], np.cumsum(x16.astype(np.float64) ** 2)])
    pieces = []
    start = 0
    while n - start > int((max_s + 15.0) * 16000):
        lo = start + int((max_s - search_s) * 16000)
        hi = start + int(max_s * 16000)
        cand = np.arange(lo, hi, 800)
        e = c[cand + win] - c[cand]
        cut = int(cand[int(np.argmin(e))] + win // 2)
        pieces.append((start, cut))
        start = cut
    pieces.append((start, n))
    return pieces


def whisper_windows(duration_ms: float, bursts: list[Burst], max_ms: float = 27000.0, overlap_ms: float = 6000.0):
    """Cut a recording into overlapping stretches of at most `max_ms`, with cuts in silence."""
    if duration_ms <= max_ms + 2000.0:
        return [(0.0, min(duration_ms, 29500.0))]
    wins = []
    start = 0.0
    while start < duration_ms - 1000.0:
        end = min(duration_ms, start + max_ms)
        if end < duration_ms:
            # move the cut to the widest silent gap in the last 4 s
            gaps = [(bursts[i + 1].on_ms - bursts[i].off_ms, (bursts[i].off_ms + bursts[i + 1].on_ms) / 2)
                    for i in range(len(bursts) - 1) if end - 4000.0 <= bursts[i].off_ms and bursts[i + 1].on_ms <= end]
            if gaps:
                end = max(gaps)[1]
        wins.append((start, end))
        if end >= duration_ms:
            break
        start = max(start + 1000.0, end - overlap_ms)
    return wins


def annotate_audio(x: np.ndarray, sr: int, pool: Wordpool, cfg: Config, engine: Engine | None = None,
                   timed: dict[str, list[Word]] | None = None,
                   untimed: list[tuple[str, float, float, list[Word]]] | None = None) -> FileResult:
    """Annotate one recording. `timed` / `untimed` let callers supply recognition
    passes they already have (used by tests and the evaluation cache)."""
    env = compute_envelope(x, sr)
    bursts = find_bursts(env)
    if timed is None or (untimed is None and cfg.whisper):
        x16 = resample(x, sr, 16000)
        if engine is None:
            engine = Engine(cfg)
        if timed is None:
            timed = engine.timed_views(x16)
        if untimed is None:
            untimed = engine.untimed_views(x16, bursts)
    untimed = untimed or []

    views: list[View] = []
    for name, words in timed.items():
        views.append(View(name, tokenize(words, pool, numbers=cfg.numbers, source=name)))
    for name, a, b, words in untimed:
        toks = tokenize([Word(w.text, None) for w in words], pool, numbers=cfg.numbers, source=name)
        for t in toks:
            t.t_ms = None
        views.append(View(name, toks, weight=1.0, t0_ms=a, t1_ms=b))

    slots = build_slots(views)
    decisions = decide(slots, views)
    joiner = "_" if any("_" in e.text for e in pool.entries) else " "
    events = rules.apply(decisions, numbers=cfg.numbers, value_range=cfg.value_range, joiner=joiner,
                         list_items=[e for e in pool.entries if e.in_list])
    events = rules.place(events, env, bursts, x, sr)
    if cfg.numbers:
        rules.pair_notes(events)
    if not cfg.vocalizations:
        events = rules.words_only(events)
    elif not cfg.all_sounds:
        events = rules.untranscribed_to_notes(events)
    marks: list[Mark] = []
    for e in events:
        e.mark_ms = e.onset_ms
        if cfg.mark_at == "middle" and e.kind in (rules.ITEM, rules.NUMBER, rules.INTRUSION) and e.end_ms > e.onset_ms:
            # halfway through the word, but never more than half a second in (a sound that runs on
            # into noise must not push the mark off the word); vocalizations keep their onset
            e.mark_ms = e.onset_ms + min((e.end_ms - e.onset_ms) / 2.0, MID_WORD_MAX_MS)
        if e.kind == rules.NOTE:
            continue
        marks.append(Mark(round(e.mark_ms, 3), e.num, e.text))
        for k in range(1, e.n_cont + 1):
            marks.append(Mark(round(e.onset_ms + 1000.0 * k, 3), -1, VOCALIZATION))
    marks.sort(key=lambda m: m.time_ms)
    return FileResult(marks=marks, events=events, duration_ms=env.duration_ms, n_views=len(views), env=env, bursts=bursts)
