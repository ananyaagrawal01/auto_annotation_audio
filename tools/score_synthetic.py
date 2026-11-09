"""Run the pipeline on synthetic "item ... value" sessions (made by tools/synth_vcfrop.py) and
score it against the known truth.

    python tools/score_synthetic.py <synth_dir> [-v] [--passes N] [--recache]

Recognition passes are cached next to the synthetic data (they are the slow part),
so rules can be re-tuned and re-scored in seconds.
"""
import json, sys, time
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoann.audio import load_audio, resample
from autoann.asr import Word
from autoann.lexicon import Wordpool
from autoann.pipeline import Config, Engine, annotate_audio
from autoann.annfile import read_ann
from autoann import evaluate as ev


def sessions(root: Path):
    for s in sorted(p for p in root.glob('VCFROP/*/session_*')):
        yield s, root / '_gold' / s.parent.name / s.name


def get_views(sess: Path, cache: dict, engine_box: list, cfg: Config, recache=False):
    out = {}
    for wav in sorted(sess.glob('*.wav'), key=lambda p: int(p.stem)):
        key = f'{sess.parent.name}/{sess.name}/{wav.stem}'
        if key not in cache or recache:
            if not engine_box:
                engine_box.append(Engine(Config(numbers=True, n_views=5)))
            x, sr = load_audio(wav)
            t0 = time.time()
            tv = engine_box[0].timed_views(resample(x, sr, 16000))
            cache[key] = {n: [(w.text, w.t_ms, w.logprob) for w in ws] for n, ws in tv.items()}
            print(f'  recognised {key} in {time.time() - t0:.0f}s', flush=True)
        out[wav.stem] = cache[key]
    return out


def main(root, verbose=False, n_passes=5, recache=False, only=None):
    root = Path(root)
    cpath = root / '_views_cache.json'
    cache = json.load(open(cpath)) if cpath.exists() else {}
    n0 = len(cache)
    engine_box = []
    cfg = Config(numbers=True, n_views=n_passes)
    names = [s.name for s in cfg.view_specs()]
    S = ev.Summary()
    per_voice = {}
    onset_err = {'ITEM': [], 'NUMBER': [], 'VOC': [], 'INTRUSION': []}
    P, P2 = ev.PairSummary(), ev.PairSummary(voc_breaks=True)
    flagged = flagged_wrong = wrong_total = n_events = 0
    for sess, gold in sessions(root):
        if only and sess.parent.name not in only:
            continue
        views = get_views(sess, cache, engine_box, cfg, recache)
        if len(cache) != n0:
            json.dump(cache, open(cpath, 'w')); n0 = len(cache)
        Ssess = ev.Summary()
        for stem, v in views.items():
            x, sr = load_audio(sess / f'{stem}.wav')
            pool = Wordpool.from_files(sess.parent / 'all_items.txt', sess / f'{stem}.lst')
            timed = {n: [Word(t, ms, lp) for t, ms, lp in v[n]] for n in names}
            res = annotate_audio(x, sr, pool, cfg, timed=timed)
            qc = read_ann(gold / f'{stem}.ann')
            cm = ev.compare(res.marks, qc)
            S.add(cm); Ssess.add(cm)
            truth = json.load(open(gold / f'{stem}.truth.json'))
            # onset error against the exact acoustic start (automatic marks aim 5 ms before it)
            for c in cm:
                if c.kind == ev.MATCH:
                    t = min(truth['events'], key=lambda e: abs(e['onset_ms'] - 5.0 - c.qc.time_ms))
                    if abs(t['onset_ms'] - 5.0 - c.qc.time_ms) < 1e-2:
                        onset_err[t['kind']].append(c.test.time_ms - t['onset_ms'])
            P.add(res.marks, qc); P2.add(res.marks, qc)
            # does the review flagging point at the real mistakes?
            bad_times = [(c.qc or c.test).time_ms for c in cm if c.kind != ev.MATCH]
            for e in res.events:
                n_events += 1
                isbad = any(abs(e.onset_ms - bt) < 400 for bt in bad_times)
                if e.flags:
                    flagged += 1; flagged_wrong += isbad
                wrong_total += isbad
            if verbose:
                d = ev.describe(cm)
                if d:
                    print(f'--- {sess.parent.name} list {stem}')
                    for line in d: print(line)
        per_voice[sess.parent.name] = Ssess
    print(S.text(f'== synthetic VCFROP sessions in {root.name}, {n_passes} passes'))
    print()
    for k, Sv in per_voice.items():
        d = Sv.word_diffs
        print(f'  {k}: words right {Sv.words_found}/{Sv.n_qc_words}, values right {Sv.numbers_matched}/{Sv.n_qc_numbers}, '
              f'extra words {Sv.words_only_test}, word mismatches {Sv.word_mismatch}, timing errors {Sv.timing_words}')
    print()
    print(P.text())
    print(P2.text())
    for k, d in onset_err.items():
        if d:
            print(f'  onset vs true start, {k:9s} n={len(d):4d}: median {median(d):+6.1f} ms, median |e| {median(abs(v) for v in d):5.1f}, '
                  f'within 10 ms of -5: {100 * sum(abs(v + 5) <= 10 for v in d) / len(d):5.1f}%, within 25: {100 * sum(abs(v + 5) <= 25 for v in d) / len(d):5.1f}%')
    print(f'Events: {n_events}; flagged for review: {flagged} ({100 * flagged / max(n_events, 1):.0f}%); '
          f'events near a real disagreement: {wrong_total}, of which flagged: {flagged_wrong}')
    return S


if __name__ == '__main__':
    a = sys.argv[1:]
    n = int(a[a.index('--passes') + 1]) if '--passes' in a else 5
    only = a[a.index('--only') + 1].split(',') if '--only' in a else None
    main(a[0], '-v' in a, n, '--recache' in a, only)
