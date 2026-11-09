"""Onset placement and durations on synthetic sounds whose true timing is known."""
import numpy as np
import pytest
from scipy.signal import butter, resample_poly, sosfilt

from autoann.acoustic import compute_envelope, find_bursts
from autoann.onsets import Unit, place_units
from autoann.pipeline import split_long

SR = 44100


def noise(n, rng, lo=None, hi=None, sr=SR):
    x = rng.standard_normal(n)
    if lo or hi:
        if lo and hi:
            sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
        elif lo:
            sos = butter(4, lo, btype="high", fs=sr, output="sos")
        else:
            sos = butter(4, hi, btype="low", fs=sr, output="sos")
        x = sosfilt(sos, x)
    return x / (np.abs(x).max() + 1e-12)


def voiced(dur_s, f0=140.0, sr=SR):
    """A vowel-like buzz: harmonics of f0 with a falling spectrum, 10 ms rise, slow fall."""
    t = np.arange(int(dur_s * sr)) / sr
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 25))
    env = np.minimum(1.0, t / 0.010) * np.minimum(1.0, (dur_s - t) / 0.05)
    x = x * env
    return x / np.abs(x).max()


def scene(parts, total_s=6.0, noise_db=-75.0, level_db=-25.0, seed=1, sr=SR):
    """parts: list of (start_s, samples in [-1, 1], relative level dB)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(total_s * sr)) * 10 ** (noise_db / 20)
    for start, clip, rel in parts:
        i = int(round(start * sr))
        x[i:i + len(clip)] += clip * 10 ** ((level_db + rel) / 20)
    return x.astype(np.float32)


def place(x, units, sr=SR):
    env = compute_envelope(x, sr)
    bursts = find_bursts(env)
    place_units(env, bursts, units)
    return units


def test_vowel_onset():
    x = scene([(2.0, voiced(0.4), 0)])
    u, = place(x, [Unit(2040.0, "vowel")])
    assert u.body >= 0 and u.precise
    assert abs(u.onset_ms - (2000.0 - 5.0)) <= 8.0


def test_fricative_onset_is_the_start_of_the_hiss_not_the_vowel():
    rng = np.random.default_rng(2)
    hiss = noise(int(0.15 * SR), rng, lo=4000.0) * np.minimum(1.0, np.arange(int(0.15 * SR)) / (0.02 * SR))
    x = scene([(2.0, hiss, -22), (2.15, voiced(0.4), 0)])
    u, = place(x, [Unit(2150.0, "fricative")])
    assert abs(u.onset_ms - (2000.0 - 5.0)) <= 15.0
    # the same sound taken as a vowel-initial word starts at the voicing instead
    v, = place(x, [Unit(2150.0, "vowel")])
    assert abs(v.onset_ms - (2150.0 - 5.0)) <= 15.0


def test_stop_burst_after_faint_noise():
    rng = np.random.default_rng(3)
    breath = noise(int(0.12 * SR), rng, lo=1000.0, hi=5000.0)
    burst = noise(int(0.012 * SR), rng, lo=2000.0)
    aspiration = noise(int(0.045 * SR), rng, lo=1500.0)          # a "k" or "t": burst, then breathy noise until the vowel
    x = scene([(1.85, breath, -38), (2.0, burst, -8), (2.01, aspiration, -24), (2.05, voiced(0.35), 0)])
    u, = place(x, [Unit(2060.0, "stop")])
    assert abs(u.onset_ms - (2000.0 - 5.0)) <= 10.0


def test_two_words_two_sounds_in_order():
    x = scene([(1.0, voiced(0.3), 0), (2.5, voiced(0.3, f0=180.0), 0)])
    a, b = place(x, [Unit(1040.0, "vowel"), Unit(2540.0, "vowel")])
    assert abs(a.onset_ms - 995.0) <= 8.0 and abs(b.onset_ms - 2495.0) <= 8.0
    assert a.body != b.body
    assert 1250.0 <= a.end_ms <= 1330.0 and 2750.0 <= b.end_ms <= 2830.0


def test_word_with_no_sound_keeps_the_recognisers_time_and_says_so():
    x = scene([(1.0, voiced(0.3), 0)])
    a, ghost = place(x, [Unit(1040.0, "vowel"), Unit(4000.0, "vowel")])
    assert ghost.body < 0 and not ghost.precise and ghost.how == "recogniser"


@pytest.mark.parametrize("gain_db", [-30.0, 0.0, 20.0])
def test_recording_level_does_not_matter(gain_db):
    x = scene([(2.0, voiced(0.4), 0)]) * 10 ** (gain_db / 20)
    u, = place(x.astype(np.float32), [Unit(2040.0, "vowel")])
    assert abs(u.onset_ms - 1995.0) <= 8.0


@pytest.mark.parametrize("sr", [16000, 22050, 48000])
def test_other_sample_rates(sr):
    x = scene([(2.0, voiced(0.4), 0)])
    from math import gcd
    g = gcd(sr, SR)
    y = resample_poly(x, sr // g, SR // g).astype(np.float32)
    u, = place(y, [Unit(2040.0, "vowel")], sr=sr)
    assert abs(u.onset_ms - 1995.0) <= 10.0


def test_long_sound_gets_a_mark_every_full_second():
    from autoann import rules
    x = scene([(1.0, voiced(2.6), 0), (4.5, voiced(0.9), 0)])
    env = compute_envelope(x, SR)
    bursts = find_bursts(env)
    evs = [rules.Event("VOC", "<>", -1, Unit(1040.0, "vowel")), rules.Event("VOC", "<>", -1, Unit(4540.0, "vowel"))]
    evs = rules.place(evs, env, bursts, x, SR)
    assert [e.n_cont for e in evs] == [2, 0]


def test_untranscribed_voiced_sound_becomes_a_vocalization_but_clicks_do_not():
    from autoann import rules
    rng = np.random.default_rng(5)
    click = noise(int(0.02 * SR), rng)
    x = scene([(1.0, voiced(0.4), 0), (3.0, voiced(0.5, f0=120.0), -3), (4.5, click, 0)])
    env = compute_envelope(x, SR)
    bursts = find_bursts(env)
    evs = rules.place([rules.Event("ITEM", "APPLE", 1, Unit(1040.0, "vowel"))], env, bursts, x, SR)
    assert [(e.kind, e.acoustic_only) for e in evs] == [("ITEM", False), ("VOC", True)]
    assert abs(evs[1].onset_ms - 2995.0) <= 10.0 and evs[1].flags
    # by default such a sound is a note for the review sheet, not a mark
    evs = rules.untranscribed_to_notes(evs)
    assert [e.kind for e in evs] == ["ITEM", "NOTE"] and evs[1].n_cont == 0


def test_silence_gives_nothing():
    from autoann import rules
    x = scene([])
    env = compute_envelope(x, SR)
    assert rules.place([], env, find_bursts(env), x, SR) == []


def test_long_recordings_are_cut_in_quiet_places():
    sr = 16000
    x = np.zeros(sr * 400, dtype=np.float32)
    rng = np.random.default_rng(0)
    for start in range(0, 400, 4):                      # 3 s of sound, 1 s of quiet, repeated
        x[start * sr:(start + 3) * sr] = rng.standard_normal(3 * sr) * 0.1
    pieces = split_long(x)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(x)
    assert all(a2 == b1 for (_, b1), (a2, _) in zip(pieces, pieces[1:]))
    assert all((b - a) / sr <= 105 for a, b in pieces)
    for _, b in pieces[:-1]:
        assert (b / sr) % 4 >= 3.0                      # every cut falls in a quiet second
    assert split_long(np.zeros(sr * 75, dtype=np.float32)) == [(0, sr * 75)]


def test_marks_can_go_mid_word():
    from autoann.lexicon import Wordpool
    from autoann.pipeline import Config, annotate_audio
    from autoann.asr import Word
    import tempfile, pathlib
    d = pathlib.Path(tempfile.mkdtemp()); (d / "w.txt").write_text("apple\n")
    pool = Wordpool.from_files(d / "w.txt")
    x = scene([(2.0, voiced(0.4), 0)])
    timed = {f"v{i}": [Word("apple", 2040.0, -0.05)] for i in range(5)}
    start = annotate_audio(x, SR, pool, Config(numbers=True, mark_at="start"), timed=timed)
    mid = annotate_audio(x, SR, pool, Config(numbers=True, mark_at="middle"), timed=timed)
    assert abs(start.marks[0].time_ms - 1995.0) <= 8.0
    assert 2150.0 <= mid.marks[0].time_ms <= 2250.0          # the sound runs 2000-2400 ms
    assert abs(mid.events[0].mark_ms - mid.marks[0].time_ms) < 0.001
