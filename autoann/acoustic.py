"""Acoustic front end: where does sound start and stop?

Speech recognisers say *what* was said and roughly when. Annotators mark the first
audible moment of each vocalization to within a few milliseconds, and that moment
is often a quiet consonant (the hiss of an "s" or "f", the burst of a "k") that
carries little overall energy but is obvious in the high frequencies. So onsets
are found here from the signal itself, band by band; the recogniser's timestamps
only decide which acoustic onset belongs to which word.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.ndimage import percentile_filter, uniform_filter1d

# Frequency bands (Hz). Voicing lives in the lowest band; stop bursts and
# fricatives in the upper ones.
BANDS = ((100.0, 600.0), (600.0, 2500.0), (2500.0, 6000.0), (6000.0, 16000.0))
# How far above the background a band must rise to count as sound. The lowest band
# needs more: room rumble lives there, and quiet low-frequency sound is hard to hear.
BAND_THR_DB = (18.0, 8.0, 8.0, 8.0)
HI_EXTRA_DB = 6.0     # a sound must somewhere exceed threshold + this to be real

WIN_MS = 8.0          # analysis window
HOP_MS = 1.0          # nominal hop (actual hop is a whole number of samples)
SMOOTH_MS = 5.0       # power smoothing before taking dB
FLOOR_WIN_S = 8.0     # rolling window for the noise floor
FLOOR_PCT = 15        # percentile regarded as "background"


@dataclass
class Envelope:
    sr: int
    hop_ms: float           # actual hop
    t_ms: np.ndarray        # [T] frame centre times
    db: np.ndarray          # [B, T] band energy, dB
    floor: np.ndarray       # [B, T] time-varying noise floor, dB
    sd: np.ndarray          # [B] noise variability, dB
    thr: np.ndarray         # [B] detection threshold above floor, dB
    act: np.ndarray         # [T] max over bands of (db - floor - thr); > 0 = sound
    exc: np.ndarray         # [T] max over bands of (db - floor): dB above background
    total_db: np.ndarray    # [T] broadband level, dB
    speech_peak_db: float   # level of the loudest speech in the file (99.5th percentile)
    noise_db: float = -200.0    # broadband level of the background

    def idx(self, t_ms: float) -> int:
        return int(np.clip(round((t_ms - self.t_ms[0]) / self.hop_ms), 0, len(self.t_ms) - 1))

    def n(self, ms: float) -> int:
        return max(1, int(round(ms / self.hop_ms)))

    @property
    def duration_ms(self) -> float:
        return float(self.t_ms[-1]) if len(self.t_ms) else 0.0


def compute_envelope(x: np.ndarray, sr: int, k_sd: float = 3.0) -> Envelope:
    nper = max(16, int(round(sr * WIN_MS / 1000.0)))
    hop = max(1, int(round(sr * HOP_MS / 1000.0)))
    if len(x) < nper + hop:
        x = np.concatenate([x, np.zeros(nper + hop - len(x), dtype=x.dtype)])
    hop_ms = hop / sr * 1000.0
    nyq = sr / 2.0
    k_smooth = max(1, int(round(SMOOTH_MS / hop_ms)))
    f = np.fft.rfftfreq(nper, 1.0 / sr)
    masks, min_thr = [], []
    for (lo, hi), base in zip(BANDS, BAND_THR_DB):
        hi = min(hi, nyq)
        if lo >= hi - 200:      # band not available at this sample rate
            continue
        masks.append((f >= lo) & (f < hi))
        min_thr.append(base)
    masks.append(f >= 100.0)    # broadband

    # Short-time spectrum in blocks of 10 s (same frames as one long transform, a
    # fraction of the memory: a 10-minute recording would otherwise need gigabytes).
    n_frames = (len(x) - nper) // hop + 1
    power = np.empty((len(masks), n_frames))
    block = 10000
    for k0 in range(0, n_frames, block):
        k1 = min(n_frames, k0 + block)
        seg = x[k0 * hop:(k1 - 1) * hop + nper].astype(np.float64)
        _, _, S = signal.stft(seg, fs=sr, window="hann", nperseg=nper, noverlap=nper - hop, boundary=None, padded=False)
        P = S.real ** 2 + S.imag ** 2
        for b, m in enumerate(masks):
            power[b, k0:k1] = P[m].sum(axis=0)
    t_ms = (np.arange(n_frames) * hop + nper / 2.0) / sr * 1000.0
    power = uniform_filter1d(power, size=k_smooth, axis=1, mode="nearest")
    db = 10.0 * np.log10(power[:-1] + 1e-16)
    total_db = 10.0 * np.log10(power[-1] + 1e-16)

    # Time-varying noise floor: a low rolling percentile, computed on a decimated
    # copy for speed and then interpolated back.
    dec = max(1, int(round(50.0 / hop_ms)))            # one sample every ~50 ms
    win = max(3, int(round(FLOOR_WIN_S * 1000.0 / (hop_ms * dec))))
    floor = np.empty_like(db)
    sd = np.empty(db.shape[0])
    for b in range(db.shape[0]):
        coarse = db[b, ::dec]
        g = np.percentile(db[b], FLOOR_PCT)
        fl = percentile_filter(coarse, FLOOR_PCT, size=win, mode="nearest")
        fl = np.clip(fl, g - 3.0, g + 10.0)
        fl = uniform_filter1d(fl, size=max(1, win // 4), mode="nearest")
        floor[b] = np.interp(np.arange(db.shape[1]), np.arange(len(coarse)) * dec, fl)
        resid = db[b] - floor[b]
        quiet = resid[resid < 4.0]
        if len(quiet) > 50:
            mad = np.median(np.abs(quiet - np.median(quiet)))
            sd[b] = 1.4826 * mad
        else:
            sd[b] = 2.0
    thr = np.maximum(np.array(min_thr), k_sd * sd)
    rel = db - floor
    act = (rel - thr[:, None]).max(axis=0)
    exc = rel.max(axis=0)
    return Envelope(sr=sr, hop_ms=hop_ms, t_ms=t_ms, db=db, floor=floor, sd=sd, thr=thr, act=act, exc=exc,
                    total_db=total_db, speech_peak_db=float(np.percentile(total_db, 99.5)),
                    noise_db=float(np.percentile(total_db, FLOOR_PCT)))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of True runs."""
    if not mask.any():
        return []
    d = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1) + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(len(mask))
    return list(zip(starts, ends))


@dataclass
class Burst:
    """A stretch of continuous sound."""
    on_ms: float
    off_ms: float
    peak_db: float      # loudest point, dB above background
    i0: int
    i1: int
    level_db: float = 0.0   # loudest broadband level (dB re full scale)

    @property
    def dur_ms(self) -> float:
        return self.off_ms - self.on_ms


def find_bursts(env: Envelope, min_dur_ms: float = 12.0, bridge_ms: float = 8.0,
                walk_back_ms: float = 0.0) -> list[Burst]:
    """Stretches of sound, by hysteresis.

    A burst is a run where some band stays above its threshold (dips shorter than
    `bridge_ms` ignored) and that somewhere exceeds threshold + HI_EXTRA_DB. Faint
    sound that never gets that far (distant noise, the quietest part of a breath)
    is not a burst.
    """
    hop = env.hop_ms
    mask = env.act > 0
    gap = env.n(bridge_ms)
    for s, e in _runs(~mask):
        if s > 0 and e < len(mask) and (e - s) <= gap:
            mask[s:e] = True
    out: list[Burst] = []
    for s, e in _runs(mask):
        if (e - s) * hop < min_dur_ms:
            continue
        if float(env.act[s:e].max()) < HI_EXTRA_DB:
            continue
        s2 = _walk_back(env, s, walk_back_ms) if walk_back_ms > 0 else s
        if out and s2 <= out[-1].i1:
            s2 = s
        out.append(Burst(on_ms=float(env.t_ms[s2]), off_ms=float(env.t_ms[e - 1]),
                         peak_db=float(env.exc[s:e].max()), i0=s2, i1=e,
                         level_db=float(env.total_db[s:e].max())))
    return out


def _walk_back(env: Envelope, s: int, max_ms: float = 15.0, stop_db: float = 2.5) -> int:
    """From a threshold crossing, step back down the rising edge towards its foot.

    The threshold is crossed a few ms after a sound actually starts. Follow the
    level backwards while it keeps falling and is still above background, for at
    most `max_ms`.
    """
    j = s
    cur = env.exc[s]
    lo = max(0, s - env.n(max_ms))
    while j > lo:
        nxt = env.exc[j - 1]
        if nxt <= stop_db or nxt > cur + 0.5:   # reached background, or it rises again
            break
        cur = min(cur, nxt)
        j -= 1
    return j


def sharp_rise(env: Envelope, i0: int, i1: int, rise_db: float = 12.0, within_ms: float = 15.0,
               min_level_db: float = 15.0) -> int | None:
    """Index of the foot of the first sharp rise in [i0, i1): the level climbs by
    `rise_db` within `within_ms` and reaches at least `min_level_db` above background.
    This is what the burst of a stop consonant (p t k b d g ch j) looks like."""
    w = env.n(within_ms)
    e = env.exc
    i1 = min(i1, len(e) - w - 1)
    for i in range(max(i0, 0), i1):
        if e[i + w] - e[i] >= rise_db and e[i + w] >= min_level_db:
            # step forward to the last low point before the climb
            j = i
            while j + 1 < i + w and e[j + 1] <= e[j] + 1.0:
                j += 1
            return j
    return None


def valley(env: Envelope, lo_ms: float, hi_ms: float, expect_ms: float) -> tuple[float, float] | None:
    """Best word boundary inside continuous sound: a dip in level followed by a rise.
    Returns (time_ms, strength_db) or None."""
    i0, i1 = env.idx(lo_ms), env.idx(hi_ms)
    if i1 - i0 < 5:
        return None
    k = env.n(15.0)
    sm = uniform_filter1d(env.exc, size=k, mode="nearest")
    left, right = env.n(80.0), env.n(60.0)
    best = None
    for i in range(i0 + 1, i1 - 1):
        if sm[i] <= sm[i - 1] and sm[i] < sm[i + 1]:
            depth = float(sm[max(0, i - left):i].max() - sm[i]) if i > 0 else 0.0
            rise = float(sm[i:i + right].max() - sm[i])
            strength = min(depth, rise)
            score = strength - abs(env.t_ms[i] - expect_ms) / 25.0
            if strength >= 3.0 and (best is None or score > best[0]):
                best = (score, i, strength)
    if best is None:
        return None
    _, i, strength = best
    # foot of the rise: last frame still within 2 dB of the dip
    j = i
    while j + 1 < len(sm) and sm[j + 1] <= sm[i] + 2.0 and j - i < env.n(40.0):
        j += 1
    return float(env.t_ms[j]), strength


def voiced_ms(x: np.ndarray, sr: int, t0_ms: float, t1_ms: float) -> float:
    """Roughly how many ms of the stretch are voiced (periodic at a speech pitch).
    Tells "umm" from a click, a bump or a breath."""
    a, b = int(t0_ms * sr / 1000.0), int(t1_ms * sr / 1000.0)
    seg = x[max(0, a):min(len(x), b)].astype(np.float64)
    frame, hop = int(0.040 * sr), int(0.010 * sr)
    if len(seg) < frame:
        return 0.0
    lag_lo, lag_hi = int(sr / 400.0), int(sr / 70.0)
    voiced = 0
    for s in range(0, len(seg) - frame, hop):
        fr = seg[s:s + frame]
        fr = fr - fr.mean()
        e = float(np.dot(fr, fr))
        if e <= 0:
            continue
        ac = signal.correlate(fr, fr, mode="full", method="fft")[frame - 1:]
        ac = ac / (ac[0] + 1e-12)
        if lag_hi < len(ac) and float(ac[lag_lo:lag_hi].max()) >= 0.45:
            voiced += 1
    return voiced * 10.0     # (counts frame starts, so it reads about 30 ms short; the thresholds allow for that)


def boundary(env: Envelope, lo_ms: float, hi_ms: float, expect_ms: float,
             bands: tuple[int, ...] | None = None) -> tuple[float, float] | None:
    """Boundary between two words said without a pause.

    Sound never stops between them, but the level in the bands that carry the next
    word's first sound dips and then jumps up (a burst, a hiss starting, voicing
    returning). The boundary is the first substantial rise after the dip.
    `bands`: indices of the bands to watch (None = all). Returns (time_ms, rise_db).
    """
    nb = env.db.shape[0]
    sel = [b for b in (bands if bands is not None else range(nb)) if b < nb] or list(range(nb))
    a, fwd = env.n(5.0), env.n(15.0)
    i0 = max(env.idx(lo_ms), a)
    i1 = min(env.idx(hi_ms), env.db.shape[1] - fwd - 1)
    if i1 - i0 < 5:
        return None
    rel = (env.db - env.floor)[sel]
    lvl = uniform_filter1d(rel.max(axis=0), size=env.n(15.0), mode="nearest")
    i_dip_max = int(np.clip(env.idx(expect_ms + 80.0), i0 + 1, i1))
    iv = i0 + int(np.argmin(lvl[i0:i_dip_max]))
    idx = np.arange(iv, i1)
    if len(idx) < 2:
        return None
    rise = rel[:, idx + fwd] - rel[:, idx - a]
    ok = rel[:, idx + fwd] >= env.thr[sel][:, None]
    r = np.where(ok, rise, 0.0).max(axis=0)
    span = r[: env.n(150.0)]
    need = max(8.0, 0.5 * float(span.max()))
    hit = np.flatnonzero(span >= need)
    if len(hit) == 0:
        return None
    j = int(hit[0])
    return float(env.t_ms[idx[j]]), float(r[j])


def voiced_band_onset(env: Envelope, i0: int, i1: int, mid_thr_db: float = 12.0) -> int | None:
    """First frame in [i0, i1) where the voicing bands (below 2.5 kHz) are clearly up.
    Words that start with a vowel, nasal or glide begin there; fainter high-frequency
    sound before it is breath or lip noise."""
    rel = env.db[:2, i0:i1] - env.floor[:2, i0:i1]
    if rel.shape[1] == 0:
        return None
    thr = np.array([env.thr[0], max(env.thr[1], mid_thr_db)])[: rel.shape[0], None]
    up = (rel >= thr).any(axis=0)
    need = env.n(10.0)                      # must stay up for 10 ms
    run = 0
    for j, v in enumerate(up):
        run = run + 1 if v else 0
        if run >= need:
            return i0 + j - need + 1
    return None


def audible_end(env: Envelope, on_ms: float, limit_ms: float, below_peak_db: float = 22.0,
                gap_ms: float = 200.0, above_noise_db: float = 6.0) -> float:
    """Where a sound that starts at `on_ms` stops being clearly audible: the last
    moment its level is within `below_peak_db` of its own peak, carrying on through
    gaps shorter than `gap_ms`, never past `limit_ms`."""
    i0, i1 = env.idx(on_ms), env.idx(limit_ms)
    if i1 - i0 < 3:
        return limit_ms
    if float(env.act[i0:min(i1, i0 + env.n(300.0))].max()) <= 0.0:
        return on_ms            # nothing but background here: there is no sound to follow
    sm = uniform_filter1d(env.total_db[i0:i1], size=env.n(20.0), mode="nearest")
    pk = float(sm[: env.n(1500.0)].max())
    # "within 22 dB of its peak" must not sink into the background for a faint sound
    above = sm >= max(pk - below_peak_db, env.noise_db + above_noise_db)
    gap = env.n(gap_ms)
    end, run_gap, started = 0, 0, False
    for j in range(len(above)):
        if above[j]:
            end, run_gap, started = j, 0, True
        elif started:
            run_gap += 1
            if run_gap > gap:
                break
    return float(env.t_ms[i0 + end])
