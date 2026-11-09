import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

POOL = ["apple", "", "baseball_bat", "CDs", "canolli", "dentist's_chair", "half-and-half", "horse", "q-tips", "sandals",
        "sweet-n-low", "tulips", "x-ray_machine", "heart", "cape", "flour", "breaks", "locks", "mozzarella", "knot",
        "construction_paper"]


def tone(sr=44100, seconds=1.0, freq=220.0, amp=0.1):
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def session(tmp_path):
    """A pinched-looking session folder: VCFROP/LTP999/session_0 with three lists."""
    subj = tmp_path / "VCFROP" / "LTP999"
    sess = subj / "session_0"
    sess.mkdir(parents=True)
    (subj / "all_items.txt").write_text("\n".join(POOL) + "\n")
    rng = np.random.default_rng(0)
    for i in (0, 1, 2, 10):
        x = (rng.standard_normal(44100 * 2) * 1e-3).astype(np.float32)
        sf.write(sess / f"{i}.wav", x, 44100, subtype="PCM_16")
        (sess / f"{i}.lst").write_text("apple\ntulips\nhorse\n")
    sf.write(sess / "final recall.wav", tone(seconds=0.5), 44100, subtype="PCM_16")
    sf.write(sess / "mic test.wav", tone(seconds=0.5), 44100, subtype="PCM_16")
    return sess
