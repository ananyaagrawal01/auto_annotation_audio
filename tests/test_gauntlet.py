"""End to end, with the real recogniser, on the lab's Annotation Gauntlet (real recall
recordings with expert annotations; https://github.com/pennmem/annotation_gauntlet).

Skipped unless you point it at a copy:

    AUTOANN_GAUNTLET=/path/to/annotation_gauntlet python -m pytest tests/test_gauntlet.py

It takes a few minutes and downloads the recognition model on first use.
"""
import os
from pathlib import Path

import pytest

G = os.environ.get("AUTOANN_GAUNTLET")
pytestmark = pytest.mark.skipif(not G, reason="set AUTOANN_GAUNTLET to a copy of pennmem/annotation_gauntlet")


def test_gauntlet_scores_do_not_regress():
    from autoann import evaluate as ev
    from autoann.annfile import read_ann
    from autoann.audio import load_audio
    from autoann.lexicon import Wordpool
    from autoann.pipeline import Config, Engine, annotate_audio

    qc = Path(G) / "session_0_QC"
    cfg = Config(numbers=False, n_views=5)
    engine = Engine(cfg)
    S = ev.Summary()
    for wav in sorted(qc.glob("*.wav"), key=lambda p: int(p.stem)):
        x, sr = load_audio(wav)
        pool = Wordpool.from_files(Path(G) / "RAM_wordpool.txt", wav.with_suffix(".lst"))
        res = annotate_audio(x, sr, pool, cfg, engine=engine)
        S.add(ev.compare(res.marks, read_ann(wav.with_suffix(".ann"))))
    print(S.text("Annotation Gauntlet"))
    d = S.word_diffs
    assert S.n_qc_words == 83
    assert S.words_found >= 76                                        # 79 when this was written
    assert S.words_only_test <= 1                                     # 0
    assert sum(abs(v) <= 25 for v in d) / len(d) >= 0.80              # 0.85
    assert S.edits_needed <= 80                                       # 72
