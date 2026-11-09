"""Build synthetic "free recall of pairs" sessions with exactly known answers.

NOTE: needs a sherpa-onnx release that still bundles the text-to-speech front end
(1.12.x; e.g. `pip install sherpa-onnx==1.12.40` in a separate environment). The
annotator itself does not need this script or those models.

    python tools/synth_vcfrop.py OUT_DIR --pool all_items.txt --tts ~/tts-models --sessions 3 --seed 7
    python tools/score_synthetic.py OUT_DIR

Each list: 15 Courier items with tip values 1-50; a simulated participant recalls
some of them as "item ... value", with fillers, intrusions, corrections and the
odd sentence. Speech comes from a multi-speaker text-to-speech model, so the true
word identities and the true start time of every utterance are known.

Output layout mirrors the lab's folders:
    <out>/VCFROP/<SUBJ>/all_items.txt                 the item pool (wordpool)
    <out>/VCFROP/<SUBJ>/session_0/{0..9}.wav, {0..9}.lst
    <out>/_gold/<SUBJ>/session_0/{0..9}.ann           (answers, kept out of the session folder)
    <out>/_gold/<SUBJ>/session_0/{0..9}.truth.json    (exact acoustic onsets)
"""
import argparse, json, os, random, sys
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
import sherpa_onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoann.rules import number_words
from autoann.annfile import Mark, write_ann

# Folder holding the unpacked text-to-speech models (kokoro-en-v0_19, vits-piper-en_US-libritts_r-medium)
# from https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models, and the Courier item pool
# (all_items.txt, one item per line). Both can be set on the command line.
TTS_DIR = Path(os.environ.get('AUTOANN_TTS', Path.home() / '.cache' / 'autoann' / 'tts'))
POOL_FILE = Path(os.environ.get('AUTOANN_POOL', 'all_items.txt'))
SR = 44100
NON_POOL = ["sandwich", "pencil", "ladder", "umbrella", "blanket", "candle", "wallet", "kettle", "pillow", "bicycle"]
SENTENCES = ["I can't remember any more", "that's all I've got", "I don't know", "what else was there",
             "I think that's it", "there was something else", "I don't remember the rest"]
FILLERS = ["um", "uh", "hmm", "okay"]


def speak_text(item: str) -> str:
    t = item.replace('_', ' ').replace('-n-', ' and ').replace('-', ' ')
    return {'CDs': 'C Ds', 'q tips': 'Q tips', 'x ray machine': 'X ray machine'}.get(t, t)


class Voice:
    def __init__(self, kind: str):
        if kind == 'libritts':
            d = TTS_DIR / 'vits-piper-en_US-libritts_r-medium'
            cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(d / 'en_US-libritts_r-medium.onnx'), tokens=str(d / 'tokens.txt'),
                                                         data_dir=str(d / 'espeak-ng-data')), num_threads=2))
        else:
            d = TTS_DIR / 'kokoro-en-v0_19'
            cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(model=str(d / 'model.onnx'), voices=str(d / 'voices.bin'),
                                                             tokens=str(d / 'tokens.txt'), data_dir=str(d / 'espeak-ng-data')), num_threads=2))
        self.tts = sherpa_onnx.OfflineTts(cfg)
        self.cache = {}

    def say(self, text: str, sid: int, speed: float) -> np.ndarray:
        key = (text, sid, round(speed, 2))
        if key not in self.cache:
            a = self.tts.generate(text, sid=sid, speed=speed)
            x = np.asarray(a.samples, dtype=np.float32)
            from math import gcd
            g = gcd(SR, a.sample_rate)
            x = resample_poly(x, SR // g, a.sample_rate // g).astype(np.float32)
            self.cache[key] = trim(x)
        return self.cache[key]


def env_db(x, win):
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    e = (c[win:] - c[:-win]) / win
    return 10 * np.log10(e + 1e-14)


def trim(x: np.ndarray):
    """Cut to the speech itself. Returns (audio, lead_ms) where audio starts at the first sample
    whose 3 ms energy is within 45 dB of the clip's peak energy, and lead_ms is how much later
    it reaches 30 dB below peak (a fade-in consonant makes the two differ)."""
    win = int(SR * 0.003)
    e = env_db(x, win)
    pk = e.max()
    i45 = int(np.argmax(e >= pk - 45))
    i30 = int(np.argmax(e >= pk - 30))
    last = len(e) - int(np.argmax(e[::-1] >= pk - 35))
    y = x[i45:last + win].copy()
    return y, (i30 - i45) / SR * 1000.0


def make_list(rng, voice, sid, items, values, earlier_items, outside_items, speed0):
    """Return (audio, gold marks, truth) for one recall period."""
    dur = 75.0
    buf = np.zeros(int(SR * dur), dtype=np.float32)
    marks, truth = [], []
    t = rng.uniform(0.9, 2.5)

    def put(text, kind, word, num, t, pause_after):
        nonlocal buf
        sp = speed0 * rng.uniform(0.92, 1.08)
        clip, lead = voice.say(text, sid, sp)
        clip = clip * rng.uniform(0.6, 1.0)
        i = int(t * SR)
        if i + len(clip) >= len(buf):
            return None
        buf[i:i + len(clip)] += clip
        on = t * 1000.0
        d_ms = len(clip) / SR * 1000.0
        mark_t = max(0.0, on - 5.0)                     # lab rule: 5 ms before the first audible sound
        marks.append(Mark(mark_t, num, word))
        truth.append({'kind': kind, 'word': word, 'onset_ms': on, 'onset30_ms': on + lead, 'dur_ms': d_ms, 'text': text})
        if d_ms > 1000.0:
            for k in range(1, int((d_ms - 1) // 1000) + 1):
                marks.append(Mark(mark_t + 1000.0 * k, -1, '<>'))
        return t + d_ms / 1000.0 + pause_after

    n_rec = rng.randint(4, 11)
    order = rng.sample(range(len(items)), n_rec)
    order.sort(key=lambda k: k + rng.gauss(0, 4))       # roughly forward order with jumps
    for k in order:
        if t > dur - 8:
            break
        if rng.random() < 0.15:
            t2 = put(rng.choice(FILLERS), 'VOC', '<>', -1, t, rng.uniform(0.25, 1.0))
            if t2 is None: break
            t = t2
        r = rng.random()
        if r < 0.05 and earlier_items:
            name, num = rng.choice(earlier_items); val = rng.randint(1, 50); kind = 'ITEM'
        elif r < 0.08 and outside_items:
            name, num = rng.choice(outside_items); val = rng.randint(1, 50); kind = 'ITEM'
        elif r < 0.11:
            name, num = rng.choice(NON_POOL), -1; val = rng.randint(1, 50); kind = 'INTRUSION'
        else:
            name, num = items[k]; kind = 'ITEM'
            val = values[k] if rng.random() < 0.7 else rng.randint(1, 50)
        word = name.upper() if num != -1 or kind == 'ITEM' else name.upper()
        fluent = rng.random() < 0.2
        gap = rng.uniform(0.06, 0.14) if fluent else rng.uniform(0.2, 0.9)
        t2 = put(speak_text(name), kind, word, num, t, gap)
        if t2 is None: break
        t = t2
        if rng.random() < 0.92:      # says a value
            if rng.random() < 0.05:  # correction: "forty ... forty one"
                wrong = max(1, min(50, val + rng.choice([-10, -5, -1, 1, 5, 10])))
                t2 = put(' '.join(number_words(wrong)), 'NUMBER', str(wrong), -1, t, rng.uniform(0.3, 0.8))
                if t2 is None: break
                t = t2
            txt = ' '.join(number_words(val))
            if rng.random() < 0.1:
                txt += ' dollars'
            t2 = put(txt, 'NUMBER', str(val), -1, t, rng.uniform(0.8, 4.5))
            if t2 is None: break
            t = t2
        else:
            t += rng.uniform(0.8, 3.0)
    if rng.random() < 0.3 and t < dur - 6:
        t += rng.uniform(0.5, 2.0)
        put(rng.choice(SENTENCES), 'VOC', '<>', -1, t, 0)
    # level and background
    peak = np.abs(buf).max() + 1e-9
    buf *= 10 ** (rng.uniform(-28, -18) / 20) / peak          # quiet recording, like the lab's
    n = len(buf)
    white = rng_np(rng).standard_normal(n).astype(np.float32)
    pink = np.cumsum(white) ; pink = pink - np.convolve(pink, np.ones(2000) / 2000, mode='same')  # band-limited drift
    pink = pink / (np.abs(pink).max() + 1e-9)
    noise_db = rng.uniform(-78, -66)
    buf += white * 10 ** (noise_db / 20) + pink.astype(np.float32) * 10 ** ((noise_db + 6) / 20)
    # tail of the recall beep at the very start
    if rng.random() < 0.7:
        m = int(SR * rng.uniform(0.1, 0.3)); tt = np.arange(m) / SR
        buf[:m] += (0.02 * np.sin(2 * np.pi * 1000 * tt) * np.linspace(1, 0.7, m)).astype(np.float32)
    # a few clicks
    for _ in range(rng.randint(0, 4)):
        i = rng.randint(0, n - 500); L = rng.randint(40, 300)
        buf[i:i + L] += (rng_np(rng).standard_normal(L) * 10 ** (rng.uniform(-45, -30) / 20)).astype(np.float32)
    return np.clip(buf, -1, 1), sorted(marks, key=lambda m: m.time_ms), truth


_rngs = {}
def rng_np(rng):
    if id(rng) not in _rngs:
        _rngs[id(rng)] = np.random.default_rng(rng.randint(0, 2 ** 31))
    return _rngs[id(rng)]


def main(out_dir, n_sessions=3, n_lists=10, seed=7, voice='kokoro'):
    """voice: 'kokoro' (11 clear voices; the default) or 'libritts' (904 voices whose
    isolated words are often slurred at the start: a stress test, not a fair one)."""
    out = Path(out_dir)
    rng = random.Random(seed)
    pool = [l.strip() for l in POOL_FILE.read_text().splitlines() if l.strip()]
    v = Voice(voice)
    speakers = list(range(v.tts.num_speakers)); rng.shuffle(speakers)
    for s in range(n_sessions):
        kind = voice
        sid = speakers[s % len(speakers)]
        subj = f'SYN{s + 1:03d}'
        sess = out / 'VCFROP' / subj / 'session_0'; gold = out / '_gold' / subj / 'session_0'
        sess.mkdir(parents=True, exist_ok=True); gold.mkdir(parents=True, exist_ok=True)
        (sess.parent / 'all_items.txt').write_text('\n'.join(pool) + '\n')     # where the lab keeps the Courier item pool
        idx = list(range(len(pool))); rng.shuffle(idx)
        used = idx[: n_lists * 15]; outside = [(pool[i], i + 1) for i in idx[n_lists * 15:]]
        speed0 = rng.uniform(0.85, 1.1)
        earlier = []
        for L in range(n_lists):
            ids = used[L * 15:(L + 1) * 15]
            items = [(pool[i], i + 1) for i in ids]
            values = [rng.randint(1, 50) for _ in ids]
            (sess / f'{L}.lst').write_text('\n'.join(p for p, _ in items) + '\n')
            audio, marks, truth = make_list(rng, v, sid, items, values, earlier, outside, speed0)
            sf.write(sess / f'{L}.wav', audio, SR, subtype='PCM_16')
            write_ann(gold / f'{L}.ann', marks, annotator='synthetic truth')
            json.dump({'voice': kind, 'sid': sid, 'values': dict(zip([p for p, _ in items], values)), 'events': truth},
                      open(gold / f'{L}.truth.json', 'w'), indent=1)
            earlier += items
        print(subj, kind, 'speaker', sid, 'done', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out_dir')
    ap.add_argument('--sessions', type=int, default=3)
    ap.add_argument('--lists', type=int, default=10)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--voice', choices=['kokoro', 'libritts'], default='kokoro')
    ap.add_argument('--pool', help='Courier item pool (all_items.txt)')
    ap.add_argument('--tts', help='folder with the unpacked text-to-speech models')
    a = ap.parse_args()
    if a.pool:
        POOL_FILE = Path(a.pool)
    if a.tts:
        TTS_DIR = Path(a.tts)
    main(a.out_dir, a.sessions, a.lists, a.seed, a.voice)
