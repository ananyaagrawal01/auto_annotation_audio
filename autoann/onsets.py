"""Attach each recognised unit (word, number, vocalization) to an acoustic onset.

Steps
1. Find "bodies": stretches of sound long and loud enough to carry a syllable.
   Clicks, lip smacks, breaths and other faint or very short sounds are not bodies
   and never anchor a word.
2. Assign every unit to a body, in order, by a small dynamic programme that keeps
   recogniser times and bodies in step. Units said without a pause share a body.
3. Inside its body, place the unit's onset with a rule that depends on the first
   sound of the word (known from the recognised word):
     stops (p t k ch; b d g j)  the burst out of silence (voiced ones may hum first)
     fricatives (f s sh th h..) the first hiss, which can precede the vowel by 100-300 ms
     nasals, glides, vowels     where voicing becomes clearly audible
   A unit that follows another inside the same body starts where some frequency
   band jumps up between them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .acoustic import Burst, Envelope, audible_end, boundary, sharp_rise, voiced_band_onset

MARK_LEAD_MS = 5.0        # lab rule: the mark goes 5 ms before the first audible sound
TDT_LAG_MS = 40.0         # recogniser's typical lateness when nothing better is known
BODY_MIN_MS = 90.0        # shortest stretch of sound that can carry a word
BODY_BELOW_SPEECH_DB = 32.0   # a body is at most this far below the loudest speech in the file
# How long before the recogniser's time a word's sound may begin, by first sound.
LOOK_BACK_MS = {"stop": 220.0, "vstop": 220.0, "nasal": 240.0, "glide": 240.0, "vowel": 240.0, "fricative": 460.0, "": 460.0}
# Which frequency bands show the start of a word, by its first sound (band indices; None = all).
WATCH_BANDS = {"stop": (2, 3), "fricative": (2, 3), "vstop": None, "nasal": (0, 1), "glide": (0, 1), "vowel": (0, 1), "": None}
CLUSTER_GAP_MS = 120.0    # closure after the "s" of sp-, st-, sk-
FLUSH_GAP_MS = 30.0       # tiny dip between a hiss and the following vowel


@dataclass
class Unit:
    tau_ms: float                 # recogniser time
    first_class: str = ""         # 'stop' | 'fricative' | 'nasal' | 'glide' | 'vowel' | ''
    s_cluster: bool = False       # word starts fricative + stop ("stick", "spoon", "ski")
    time_uncertain: bool = False  # recogniser time is only a guess (e.g. interpolated)
    # filled in by place_units:
    onset_ms: float = 0.0
    how: str = ""
    precise: bool = False
    body: int = -1                # index into bursts
    end_ms: float = 0.0           # where this unit's sound stops being clearly audible


def is_body(b: Burst, env: Envelope) -> bool:
    return b.dur_ms >= BODY_MIN_MS and b.level_db >= env.speech_peak_db - BODY_BELOW_SPEECH_DB


def _cost(b: Burst, tau: float) -> float | None:
    """How well body `b` fits a unit with recogniser time `tau` (lower is better)."""
    t_in = tau + 60.0
    if b.on_ms - 5.0 <= t_in <= b.off_ms:
        return 0.0
    if b.on_ms > t_in:
        d = b.on_ms - t_in                  # recogniser early: seen up to ~200 ms
        return d if d <= 330.0 else None
    d = (t_in - b.off_ms) * 1.5             # sound over before the recogniser's time
    return d if d <= 330.0 else None


def assign_bodies(units: list[Unit], bursts: list[Burst], env: Envelope) -> list[int]:
    """Monotonic assignment of units to body bursts (-1 = no sound found)."""
    bodies = [k for k, b in enumerate(bursts) if is_body(b, env)]
    n, m = len(units), len(bodies)
    if n == 0:
        return []
    NONE = 400.0          # cost of leaving a unit without a body
    SHARE = 60.0          # extra cost for putting two units in a body that is short for two
    INF = 1e18
    D = np.full((n, m + 1), INF)
    back = np.zeros((n, m + 1), dtype=int)
    for i, u in enumerate(units):
        for k in range(m + 1):
            if k < m:
                c = _cost(bursts[bodies[k]], u.tau_ms)
                if c is None:
                    continue
            else:
                c = NONE
            if i == 0:
                D[i][k] = c
                continue
            best, arg = INF, 0
            for kp in range(m + 1):
                if D[i - 1][kp] >= INF:
                    continue
                if kp < m and k < m and kp > k:
                    continue                     # keep order
                extra = 0.0
                if kp == k and k < m:
                    b = bursts[bodies[k]]
                    span = u.tau_ms - units[i - 1].tau_ms
                    if b.dur_ms < 320.0 or span < 120.0:
                        extra = SHARE
                v = D[i - 1][kp] + extra
                if v < best:
                    best, arg = v, kp
            D[i][k] = best + c
            back[i][k] = arg
    k = int(np.argmin(D[n - 1]))
    out = [0] * n
    for i in range(n - 1, -1, -1):
        out[i] = bodies[k] if k < m else -1
        k = int(back[i][k])
    return out


def _hissy(env: Envelope, b: Burst) -> bool:
    """More energy above 2.5 kHz than below: frication rather than voicing."""
    rel = env.db[:, b.i0:b.i1] - env.floor[:, b.i0:b.i1]
    if rel.shape[0] < 3 or rel.shape[1] == 0:
        return False
    return float(rel[2:].max()) >= float(rel[:2].max()) - 3.0


def _first_burst(bursts: list[Burst], env: Envelope, k: int, u: Unit, earliest_ms: float) -> int:
    """Walk back from body `k` over a directly preceding hiss that belongs to the same
    word: the "s" of "stick" before its closure, or an "f" a few ms ahead of the vowel."""
    if u.first_class != "fricative":
        return k
    gap = CLUSTER_GAP_MS if u.s_cluster else FLUSH_GAP_MS
    first = k
    while first > 0:
        p = bursts[first - 1]
        if bursts[first].on_ms - p.off_ms > gap or p.on_ms < earliest_ms:
            break
        if is_body(p, env) or not _hissy(env, p) or p.dur_ms < 25.0:
            break
        first -= 1
    return first


def place_units(env: Envelope, bursts: list[Burst], units: list[Unit]) -> None:
    """Fill onset_ms / how / precise / end_ms for every unit (units sorted by tau)."""
    assign = assign_bodies(units, bursts, env)
    prev_on = -1e9
    for i, u in enumerate(units):
        k = assign[i]
        u.body = k
        lower = prev_on + 60.0
        look = LOOK_BACK_MS.get(u.first_class, 460.0)
        if k < 0:
            u.onset_ms, u.how, u.precise = max(lower, u.tau_ms - TDT_LAG_MS, 0.0), "recogniser", False
            prev_on = u.onset_ms
            continue
        b = bursts[k]
        shared_with_prev = i > 0 and assign[i - 1] == k
        too_early = b.on_ms < u.tau_ms - look
        if shared_with_prev or too_early or b.on_ms < lower - 10.0:
            back = min(look, 300.0) if shared_with_prev else look
            lo = max(lower, u.tau_ms - back, b.on_ms)
            hi = min(b.off_ms, u.tau_ms + 150.0)
            v = boundary(env, lo, hi, u.tau_ms - 30.0, WATCH_BANDS.get(u.first_class)) if hi - lo > 20.0 else None
            if v is not None:
                u.onset_ms, u.how, u.precise = max(lower, v[0] - MARK_LEAD_MS), "boundary", v[1] >= 15.0
            else:
                u.onset_ms, u.how, u.precise = max(lower, u.tau_ms - TDT_LAG_MS), "recogniser", False
            prev_on = u.onset_ms
            continue
        first = _first_burst(bursts, env, k, u, max(lower - 10.0, u.tau_ms - look))
        fb = bursts[first]
        on, how = fb.on_ms, "sound-start"
        if u.first_class == "stop":
            # a stop begins with a burst out of silence; faint sound just before it is not the word
            j = sharp_rise(env, fb.i0, env.idx(u.tau_ms + 150.0))
            if j is not None:
                t_j = float(env.t_ms[j])
                if t_j - on > 25.0:
                    pre = float(env.exc[fb.i0:j].max()) if j > fb.i0 else 0.0
                    post = float(env.exc[j:j + env.n(25.0)].max())
                    if post - pre >= 10.0:
                        on, how = t_j, "stop-burst"
        elif u.first_class in ("nasal", "glide", "vowel"):
            j = voiced_band_onset(env, fb.i0, min(fb.i1, fb.i0 + env.n(250.0)))
            if j is not None and float(env.t_ms[j]) > on:
                on, how = float(env.t_ms[j]), "voicing"
        u.onset_ms, u.how, u.precise = max(0.0, on - MARK_LEAD_MS), how, True
        prev_on = u.onset_ms
    # ---- where each unit's sound stops being clearly audible ----
    for i, u in enumerate(units):
        limit = units[i + 1].onset_ms if i + 1 < len(units) else env.duration_ms
        if u.body < 0:
            u.end_ms = min(limit, u.onset_ms + 300.0)
        else:
            u.end_ms = audible_end(env, u.onset_ms, limit)
