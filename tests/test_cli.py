"""The command line, with the slow recogniser replaced by a stand-in."""
import pytest

from autoann import cli, session as ss
from autoann.annfile import HEADER_START, Mark, read_ann
from autoann.onsets import Unit
from autoann.pipeline import FileResult
from autoann.rules import Event


class FakeEngine:
    note = "Recogniser: stand-in"

    def __init__(self, cfg):
        self.cfg = cfg


def fake_annotate(rec, cfg, engine):
    if rec.stem == "2":
        raise ValueError("pretend this file is broken")
    evs = [Event("ITEM", "APPLE", 1, Unit(1000.0), onset_ms=995.0, end_ms=1400.0, heard="apple"),
           Event("NUMBER", "15", -1, Unit(1500.0), onset_ms=1495.0, end_ms=1900.0, heard="fifteen",
                 flags=["passes disagreed: heard fifteen / fifty"]),
           Event("VOC", "<>", -1, Unit(3000.0), onset_ms=2995.0, end_ms=5200.0, heard="um", n_cont=2)]
    for e in evs:
        e.unit.how = "sound-start"
        e.mark_ms = e.onset_ms if cfg.mark_at == "start" or e.kind == "VOC" else (e.onset_ms + e.end_ms) / 2
    marks = [Mark(evs[0].mark_ms, 1, "APPLE"), Mark(evs[1].mark_ms, -1, "15"), Mark(2995.0, -1, "<>"), Mark(3995.0, -1, "<>"), Mark(4995.0, -1, "<>")]
    if not cfg.vocalizations:
        evs = evs[:2]
        marks = marks[:2]
    if cfg.all_sounds:
        evs.append(Event("VOC", "<>", -1, Unit(7000.0), onset_ms=6995.0, end_ms=7300.0, heard="(not transcribed)", acoustic_only=True))
        marks.append(Mark(6995.0, -1, "<>"))
    return FileResult(marks=marks, events=evs, duration_ms=2000.0, n_views=5), 2.0


@pytest.fixture
def fake(monkeypatch):
    import autoann.pipeline as pl
    monkeypatch.setattr(cli, "_annotate", fake_annotate)
    monkeypatch.setattr(pl, "Engine", FakeEngine)


def test_dry_run_writes_nothing(session, fake, capsys):
    before = sorted(p.name for p in session.rglob("*"))
    assert cli.main(["draft", str(session), "--dry-run"]) == 0
    assert sorted(p.name for p in session.rglob("*")) == before
    out = capsys.readouterr().out
    assert "would draft" in out and "mic test.wav" in out


def test_draft_session(session, fake, capsys):
    human = HEADER_START + "\n#Annotator: RA\n\n100.0\t1\tAPPLE\n"
    (session / "0.ann").write_text(human)
    rc = cli.main(["draft", str(session)])
    out = capsys.readouterr().out
    assert rc == 1                                    # one file failed -> non-zero exit, but the rest were done
    assert (session / "0.ann").read_text() == human and not (session / "0.tmp").exists()
    assert not (session / "2.tmp").exists() and "FAILED" in out
    assert not (session / "mic test.tmp").exists()
    for stem in ("1", "10", "final recall"):
        tmp = session / f"{stem}.tmp"
        assert tmp.exists() and ss.draft_is_untouched(tmp)
        assert [m.word for m in read_ann(tmp)] == ["APPLE", "15", "<>", "<>", "<>"]
    rep = session / "auto_annotation"
    sheet = (rep / "review.txt").read_text()
    assert "LTP999/session_0" in sheet and "15 (value)" in sheet and "passes disagreed" in sheet
    assert "2.wav: failed" in sheet and "0.wav: skipped" in sheet
    rows = (rep / "marks.csv").read_text().splitlines()
    assert rows[0].startswith("recording,time_ms") and len(rows) == 1 + 3 * 3
    assert not (session / ss.MARKER_FILE).exists()

    # a second run does nothing new and keeps the sheet complete
    cli.main(["draft", str(session)])
    assert "3 recording(s) drafted" in (rep / "review.txt").read_text()

    # undo removes untouched drafts only
    with open(session / "1.tmp", "a") as f:
        f.write("9999.0\t-1\t<>\n")
    cli.main(["undo", str(session)])
    assert (session / "1.tmp").exists() and not (session / "10.tmp").exists()


def test_no_wordpool_is_an_explicit_skip(session, fake, capsys):
    (session.parent / "all_items.txt").unlink()
    cli.main(["draft", str(session)])
    assert "no wordpool file found" in capsys.readouterr().out
    assert not list(session.glob("*.tmp"))


def test_compare_only_reads_session_folder(session, fake, tmp_path, capsys):
    (session / "0.ann").write_text(HEADER_START + "\n#Annotator: RA\n\n1000.0\t1\tAPPLE\n1500.0\t-1\t15\n3000.0\t-1\t<>\n")
    (session / "1.ann").write_text(HEADER_START + "\n#Annotator: whisperx\n\n1000.0\t1\tAPPLE\n")
    before = sorted(p.name for p in session.rglob("*"))
    out_dir = tmp_path / "cmp"
    assert cli.main(["compare", str(session), "--out", str(out_dir)]) == 0
    assert sorted(p.name for p in session.rglob("*")) == before
    text = (out_dir / "summary.txt").read_text()
    assert "Total words in QC: 2" in text and "Word-value pairs" in text
    assert "looks automatic" in capsys.readouterr().out
    assert "WARNING" not in text
    assert (out_dir / "disagreements.csv").exists()
    assert (out_dir / "LTP999_session_0" / "0.ann").exists()


def test_missing_path_is_a_clean_error(capsys):
    assert cli.main(["draft", "/no/such/folder"]) == 2
    assert "no such file or folder" in capsys.readouterr().out


def test_compare_warns_when_wordpool_numbers_disagree(session, fake, tmp_path):
    (session / "0.ann").write_text(HEADER_START + "\n#Annotator: RA\n\n1000.0\t7\tAPPLE\n")     # the stand-in says APPLE is 1
    out_dir = tmp_path / "cmp"
    cli.main(["compare", str(session), "--out", str(out_dir)])
    assert "different wordpool number" in (out_dir / "summary.txt").read_text()


def test_words_only_flag_reaches_the_config(session, fake):
    cli.main(["draft", str(session / "1.wav"), "--words-only"])
    assert [m.word for m in read_ann(session / "1.tmp")] == ["APPLE", "15"]
    assert "no <> marks" in (session / "auto_annotation" / "review.txt").read_text()


def test_compare_timing_tolerance(session, fake, tmp_path):
    (session / "0.ann").write_text(HEADER_START + "\n#Annotator: RA\n\n1200.0\t1\tAPPLE\n1700.0\t-1\t15\n")   # marks 200 ms late
    out_dir = tmp_path / "cmp"
    cli.main(["compare", str(session / "0.wav"), "--words-only", "--out", str(out_dir)])
    assert "Timing errors on words (> 25 ms):      2" in (out_dir / "summary.txt").read_text()
    cli.main(["compare", str(session / "0.wav"), "--words-only", "--timing-tolerance", "1000", "--out", str(out_dir)])
    text = (out_dir / "summary.txt").read_text()
    assert "Timing errors on words (> 1000 ms):      0" in text
    assert "Words found with the right label:      2" in text


def test_all_sounds_flag_reaches_the_config(session, fake):
    cli.main(["draft", str(session / "1.wav"), "--all-sounds"])
    assert [m.time_ms for m in read_ann(session / "1.tmp")][-1] == 6995.0


def test_vcfrop_preset(session, fake):
    cli.main(["draft", str(session / "1.wav"), "--vcfrop"])
    got = read_ann(session / "1.tmp")
    assert [(m.word, m.time_ms) for m in got] == [("APPLE", 1197.5), ("15", 1697.5)]     # mid-word, no <>
    assert "mid-word" in (session / "auto_annotation" / "review.txt").read_text()
