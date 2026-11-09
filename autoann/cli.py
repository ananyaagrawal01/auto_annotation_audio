"""Command line: ``autoann draft | compare | undo | models``."""
from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

from . import __version__
from . import evaluate as ev
from . import session as ss
from .annfile import annotator_of, read_ann, write_ann
from .report import Outcome, event_rows, one_line, save_record, write_sheet


def _say(*a, **k):
    print(*a, **k, flush=True)


def _config(args):
    from .pipeline import Config
    lo, hi = 1, 50
    if getattr(args, "value_range", None):
        try:
            lo, hi = (int(v) for v in args.value_range.split("-"))
        except ValueError:
            raise SystemExit("--value-range must look like 1-50")
    words_only, mark_at = args.words_only, args.mark_at
    if getattr(args, "vcfrop", False):
        words_only, mark_at = True, "middle"
    return Config(numbers=not args.no_values, n_views=args.passes, whisper=args.whisper, threads=args.threads,
                  value_range=(lo, hi), vocalizations=not words_only, all_sounds=args.all_sounds, mark_at=mark_at)


def _settings_line(cfg, engine) -> str:
    s = engine.note
    s += ". Spoken numbers written as values" if cfg.numbers else ". Plain free recall (numbers are not values)"
    if not cfg.vocalizations:
        s += ". Words and values only, no <> marks"
    elif cfg.all_sounds:
        s += ". <> marks include untranscribed sounds"
    s += ". Marks placed mid-word" if cfg.mark_at == "middle" else ". Marks placed at the start of each sound"
    return s


def _gather(paths, args):
    recs, skipped = [], []
    for p in paths:
        r, s = ss.find_recordings(p, wordpool=args.wordpool, every_wav=args.all_wavs)
        recs += r
        skipped += s
    seen, uniq = set(), []
    for r in recs:
        k = r.wav.resolve()
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq, skipped


def _annotate(rec, cfg, engine):
    from .audio import load_audio
    from .lexicon import Wordpool
    from .pipeline import annotate_audio
    x, sr = load_audio(rec.wav)
    if len(x) < sr * 0.2:
        raise ValueError("recording is empty or shorter than 0.2 s")
    pool = Wordpool.from_files(rec.wordpool, rec.lst)
    return annotate_audio(x, sr, pool, cfg, engine=engine), len(x) / sr


def _by_session(items, key):
    out: dict = {}
    for it in items:
        out.setdefault(key(it), []).append(it)
    return out


# ---- draft ---------------------------------------------------------------------------

def cmd_draft(args) -> int:
    recs, skipped = _gather(args.paths, args)
    if not recs:
        _say("No recall recordings (.wav) found under: " + ", ".join(args.paths))
        return 1
    cfg = _config(args)
    by_sess = _by_session(recs, lambda r: r.session_dir)
    # ---- say what will happen before doing anything slow ----
    plan = []
    for r in recs:
        st = ss.state_of(r)
        if r.wordpool is None:
            plan.append((r, False, "no wordpool file found (looked for wordpool.txt / all_items.txt; use --wordpool)"))
        elif st == ss.TODO or (st == ss.OWN_DRAFT and args.redo):
            plan.append((r, True, ""))
        else:
            why = {ss.ANNOTATED: "already has a finished .ann", ss.PARSED: "already has a .par",
                   ss.IN_PROGRESS: "a person has an annotation in progress (.tmp)",
                   ss.OWN_DRAFT: "automatic draft already there (use --redo to replace it)"}[st]
            plan.append((r, False, why))
    todo = [r for r, go, _ in plan if go]
    _say(f"autoann {__version__}: {len(recs)} recording(s) in {len(by_sess)} session folder(s); {len(todo)} to draft.")
    pools = sorted({str(r.wordpool) for r in recs if r.wordpool})
    for p in pools:
        _say(f"  wordpool: {p}")
    no_lst = [r for r in todo if r.lst is None]
    if no_lst:
        _say(f"  note: {len(no_lst)} recording(s) have no .lst file; the tool then cannot favour that list's own words")
    if skipped:
        _say(f"  other .wav files, left alone: {', '.join(sorted({s.name for s in skipped}))} (use --all-wavs to include them)")
    if args.dry_run:
        for r, go, why in plan:
            _say(f"  {r.name}: " + ("would draft" if go else f"skip, {why}"))
        return 0
    reasons: dict[str, list[str]] = {}
    for r, go, why in plan:
        if not go:
            reasons.setdefault(why, []).append(r.name)
    for why, names in reasons.items():
        shown = ", ".join(names[:6]) + (f", ... ({len(names)} in all)" if len(names) > 6 else "")
        _say(f"  skipping, {why}: {shown}")

    outcomes: list[Outcome] = [Outcome(r.name, r.wav, "skipped", why) for r, go, why in plan if not go]
    engine = None
    if todo:
        from .pipeline import Engine
        _say("Loading the speech recogniser ...")
        engine = Engine(cfg)
    settings = _settings_line(cfg, engine) if engine else ""
    for r in todo:
        t0 = time.time()
        try:
            res, dur = _annotate(r, cfg, engine)
            wr = ss.write_draft(r, res.marks, engine.note, redo=args.redo, as_ann=args.as_ann)
            if wr.wrote:
                o = Outcome(r.name, r.wav, "drafted", "", wr.path, event_rows(res.events), len(res.marks), dur, time.time() - t0,
                            settings, time.strftime("%Y-%m-%d %H:%M"))
                save_record(r.session_dir / ss.REPORT_DIR, o)
            else:
                o = Outcome(r.name, r.wav, "skipped", wr.reason)
        except Exception as exc:                     # one bad file must not stop the rest
            if args.debug:
                traceback.print_exc()
            o = Outcome(r.name, r.wav, "failed", f"{type(exc).__name__}: {exc}")
        outcomes.append(o)
        _say(one_line(o))

    for sess_dir, rs in by_sess.items():
        mine = [o for o in outcomes if o.wav.parent == sess_dir]
        if not any(o.status == "drafted" for o in mine):
            continue
        sheet = write_sheet(sess_dir, sess_dir / ss.REPORT_DIR, rs[0].label, mine)
        _say(f"Review sheet: {sheet}")
    n_ok = sum(o.status == "drafted" for o in outcomes)
    n_fail = sum(o.status == "failed" for o in outcomes)
    n_skip = sum(o.status == "skipped" for o in outcomes)
    kind = ".ann files (plus an AUTOMATED_ANNOT marker)" if args.as_ann else ".tmp drafts"
    _say(f"Done: {n_ok} {kind} written, {n_skip} skipped, {n_fail} failed.")
    if n_ok and not args.as_ann:
        _say("Open the recordings in Penn TotalRecall: the draft marks load automatically. Check, fix, mark complete.")
    return 1 if n_fail else 0


# ---- compare -------------------------------------------------------------------------

def cmd_compare(args) -> int:
    recs, _ = _gather(args.paths, args)
    have = []
    for r in recs:
        ann = r.sibling("ann")
        if not ann.exists():
            continue
        if r.wordpool is None:
            _say(f"  {r.name}: no wordpool file found (use --wordpool); left out")
            continue
        who = annotator_of(ann) or ""
        if (who.lower().startswith(("autoann", "whisper", "assembly", "automated")) or (r.session_dir / ss.MARKER_FILE).exists()) \
                and not args.include_automatic:
            _say(f"  {r.name}: its .ann looks automatic and uncorrected (annotator '{who}'); left out")
            continue
        have.append(r)
    if not have:
        _say("No recordings with a finished human .ann (and a wordpool) found under: " + ", ".join(args.paths))
        return 1
    cfg = _config(args)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    from .pipeline import Engine
    _say(f"autoann {__version__}: comparing against {len(have)} human-annotated recording(s). Nothing is written to the session folders.")
    _say("Loading the speech recogniser ...")
    engine = Engine(cfg)
    tol = float(args.timing_tolerance)
    total, pairs_total, pairs_strict = ev.Summary(tolerance_ms=tol), ev.PairSummary(), ev.PairSummary(voc_breaks=True)
    per_session: dict[str, ev.Summary] = {}
    rows = []
    num_clash: list[str] = []
    t_audio = t_run = 0.0
    for r in have:
        t0 = time.time()
        try:
            res, dur = _annotate(r, cfg, engine)
        except Exception as exc:
            if args.debug:
                traceback.print_exc()
            _say(f"  {r.name}: FAILED, {type(exc).__name__}: {exc}")
            continue
        t_audio += dur
        t_run += time.time() - t0
        qc = read_ann(r.sibling("ann"))
        cm = ev.compare(res.marks, qc, tol)
        total.add(cm)
        per_session.setdefault(r.label, ev.Summary(tolerance_ms=tol)).add(cm)
        if cfg.numbers:
            pairs_total.add(res.marks, qc)
            pairs_strict.add(res.marks, qc)
        d = out / r.label.replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        write_ann(d / f"{r.stem}.ann", res.marks, annotator=f"autoann {__version__}", extra_header=[engine.note])
        one = ev.Summary(tolerance_ms=tol)
        one.add(cm)
        _say(f"  {r.name}: words right {one.words_found}/{one.n_qc_words}, to fix {one.edits_needed} of {one.n_qc_words + one.n_qc_vocs} marks")
        for c in cm:
            if c.kind == ev.MATCH and not c.qc.is_vocalization and not c.qc.is_number and c.qc.num != c.test.num:
                num_clash.append(f"{c.qc.word}: human {c.qc.num}, automatic {c.test.num}")
            if c.kind == ev.MATCH and abs(c.diff) <= tol:
                continue
            kind = {ev.MATCH: "timing", ev.MISMATCH: "label", ev.QC_ONLY: "missed", ev.TEST_ONLY: "extra"}[c.kind]
            rows.append([r.name, kind, f"{(c.qc or c.test).time_ms:.0f}", c.qc.word if c.qc else "", c.test.word if c.test else "",
                         f"{c.diff:.0f}" if c.diff is not None else ""])
    title = f"autoann {__version__} against human annotations: {len(have)} recordings, {t_audio / 60:.1f} min of audio"
    text = total.text(title)
    text += f"\n(QC = the human annotations, test = the automatic ones. A mark more than {tol:.0f} ms from the human one is a timing error.)"
    if cfg.numbers:
        text += "\n" + pairs_total.text() + "\n" + pairs_strict.text()
    text += f"\nRunning time: {t_run / 60:.1f} min ({t_audio / max(t_run, 1e-9):.1f}x faster than real time). {engine.note}.\n"
    if num_clash:
        uniq = list(dict.fromkeys(num_clash))
        text += (f"\nWARNING: {len(num_clash)} matched word(s) carry a different wordpool number in the human files "
                 f"(e.g. {'; '.join(uniq[:3])}). The annotators may be loading a different wordpool file in Penn TotalRecall "
                 f"than the one used here; point --wordpool at theirs.\n")
    if len(per_session) > 1:
        text += "\nBy session:\n"
        for lab, S in per_session.items():
            text += (f"  {lab}: words right {S.words_found}/{S.n_qc_words}, word timing errors {S.timing_words}, "
                     f"marks to fix {S.edits_needed} of {S.n_qc_words + S.n_qc_vocs}\n")
    _say("")
    _say(text)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    with open(out / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recording", "type", "time_ms", "human", "automatic", "automatic_minus_human_ms"])
        w.writerows(rows)
    _say(f"Saved: {out / 'summary.txt'}, {out / 'disagreements.csv'}, and the automatic annotations under {out}")
    return 0


# ---- undo / models ---------------------------------------------------------------------

def cmd_undo(args) -> int:
    recs, _ = _gather(args.paths, args)
    gone = ss.remove_drafts(recs)
    for g in gone:
        _say(f"  removed {g}")
    _say(f"Removed {len(gone)} untouched automatic draft(s). Anything a person has edited was left alone.")
    return 0


def cmd_models(args) -> int:
    from .asr import ensure_model, model_dir
    ensure_model("parakeet")
    if args.whisper:
        ensure_model(f"whisper-{args.whisper}")
    _say(f"Models are in {model_dir()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autoann", description="Automatic draft annotations for spoken recall recordings "
                                                            "(Penn TotalRecall format), for a person to check.")
    p.add_argument("--version", action="version", version=f"autoann {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, paths=True):
        if paths:
            q.add_argument("paths", nargs="+", help="session folder(s), subject folder(s) or .wav file(s)")
            q.add_argument("--wordpool", help="wordpool file (default: wordpool.txt or all_items.txt in the session or subject folder)")
            q.add_argument("--all-wavs", action="store_true", help="include every .wav, not just numbered lists and final recall")
        q.add_argument("--no-values", action="store_true", help="plain free recall: do not treat spoken numbers as tip values")
        q.add_argument("--vcfrop", action="store_true",
                       help="the VCFROP convention: words and values only (no <> marks), each mark placed in the middle "
                            "of the word; the same as --words-only --mark-at middle")
        q.add_argument("--words-only", action="store_true",
                       help="write only words and values, no <> marks at all")
        q.add_argument("--mark-at", choices=["start", "middle"], default="start",
                       help="where a word's mark goes: 5 ms before its sound starts (default, the gauntlet rule) "
                            "or halfway through the word")
        q.add_argument("--all-sounds", action="store_true",
                       help="also write <> for voiced sounds the recogniser could not transcribe (hums, mumbles); "
                            "by default those are only listed on the review sheet")
        q.add_argument("--value-range", default="1-50", help="values outside this range are flagged (default 1-50)")
        q.add_argument("--passes", type=int, default=5, help="recognition passes per recording, 1-9 (default 5; more = slower, steadier)")
        q.add_argument("--whisper", choices=["turbo", "small.en", "base.en"], help="also consult a Whisper model (slower)")
        q.add_argument("--threads", type=int, help="CPU threads for the recogniser")
        q.add_argument("--debug", action="store_true", help="show full error traces")

    d = sub.add_parser("draft", help="write draft annotations next to recordings that have none")
    common(d)
    d.add_argument("--redo", action="store_true", help="replace this program's own drafts that nobody has edited")
    d.add_argument("--as-ann", action="store_true", help="write finished-looking .ann files plus an AUTOMATED_ANNOT marker "
                                                         "instead of .tmp drafts (only if your pipeline expects that)")
    d.add_argument("--dry-run", action="store_true", help="only list what would be done")
    d.set_defaults(func=cmd_draft)

    c = sub.add_parser("compare", help="score the program against recordings people have already annotated")
    common(c)
    c.add_argument("--out", default="autoann_compare", help="folder for the report (default ./autoann_compare)")
    c.add_argument("--include-automatic", action="store_true", help="also compare against .ann files that look automatic")
    c.add_argument("--timing-tolerance", default=25, type=float, metavar="MS",
                   help="a mark further than this from the human one is a timing error (default 25, the gauntlet rule; "
                        "where marks are placed anywhere on the word, as in VCFROP, use 1000)")
    c.set_defaults(func=cmd_compare)

    u = sub.add_parser("undo", help="remove this program's drafts that nobody has edited")
    u.add_argument("paths", nargs="+")
    u.set_defaults(func=cmd_undo, wordpool=None, all_wavs=True, words_only=False, all_sounds=False, mark_at="start")

    m = sub.add_parser("models", help="download the recognition model(s) now")
    m.add_argument("--whisper", choices=["turbo", "small.en", "base.en"])
    m.set_defaults(func=cmd_models)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        _say(f"autoann: {exc}")
        return 2
    except KeyboardInterrupt:
        _say("\nStopped. Drafts already written are complete; nothing is left half-written.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
