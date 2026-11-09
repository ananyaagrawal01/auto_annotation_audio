"""Speech recognisers (via sherpa-onnx; CPU only, no PyTorch needed).

Two recognisers are used because they fail in different ways:

* **Parakeet TDT 0.6b v2** - gives a timestamp for every token, keeps filled pauses
  ("um", "uh"), rarely invents speech. Used as the backbone.
* **Whisper (turbo)** - better on some short isolated words, but can skip or invent
  material and gives no reliable word times here. Used as a second opinion on short
  clips.

Models are downloaded once from the sherpa-onnx GitHub releases into a cache folder.
"""
from __future__ import annotations

import os
import sys
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

MODELS = {
    "parakeet": {
        "archive": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
        "dir": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "size_mb": 460,
    },
    "whisper-turbo": {
        "archive": "sherpa-onnx-whisper-turbo.tar.bz2",
        "dir": "sherpa-onnx-whisper-turbo",
        "prefix": "turbo",
        "size_mb": 540,
    },
    "whisper-small.en": {
        "archive": "sherpa-onnx-whisper-small.en.tar.bz2",
        "dir": "sherpa-onnx-whisper-small.en",
        "prefix": "small.en",
        "size_mb": 610,
    },
    "whisper-base.en": {
        "archive": "sherpa-onnx-whisper-base.en.tar.bz2",
        "dir": "sherpa-onnx-whisper-base.en",
        "prefix": "base.en",
        "size_mb": 200,
    },
}
VAD_FILE = "silero_vad.onnx"


def model_dir() -> Path:
    d = os.environ.get("AUTOANN_MODELS")
    return Path(d) if d else Path.home() / ".cache" / "autoann" / "models"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}", file=sys.stderr)

    def hook(blocks, block_size, total):
        if total > 0 and blocks % 2000 == 0:
            done = blocks * block_size / 1e6
            print(f"\r  {done:7.0f} / {total / 1e6:.0f} MB", end="", file=sys.stderr)

    try:
        urllib.request.urlretrieve(url, part, reporthook=hook)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the recognition model from {url} ({exc}). Check the internet connection, or download "
            f"the file on another machine, unpack it into {dest.parent}, and run again.") from exc
    print("", file=sys.stderr)
    part.replace(dest)


def ensure_model(name: str) -> Path:
    """Return the folder of a model, downloading and unpacking it if needed."""
    spec = MODELS[name]
    root = model_dir()
    d = root / spec["dir"]
    if d.exists() and any(d.glob("*.onnx")):
        return d
    root.mkdir(parents=True, exist_ok=True)
    arc = root / spec["archive"]
    print(f"Model '{name}' not found locally; fetching it once (~{spec['size_mb']} MB) into {root}", file=sys.stderr)
    _download(f"{RELEASE}/{spec['archive']}", arc)
    with tarfile.open(arc, "r:bz2") as tf:
        _extract(tf, root)
    arc.unlink()
    return d


def _extract(tf: tarfile.TarFile, root: Path) -> None:
    """Unpack, refusing anything that would land outside `root`."""
    try:
        tf.extractall(root, filter="data")          # Python 3.12+, and patched 3.9-3.11
        return
    except TypeError:
        pass
    base = root.resolve()
    for m in tf.getmembers():
        target = (base / m.name).resolve()
        if base != target and base not in target.parents:
            raise RuntimeError(f"unsafe path in model archive: {m.name}")
        if not (m.isfile() or m.isdir()):
            raise RuntimeError(f"unexpected entry in model archive: {m.name}")
    tf.extractall(root)


def ensure_vad() -> Path:
    p = model_dir() / VAD_FILE
    if not p.exists():
        _download(f"{RELEASE}/{VAD_FILE}", p)
    return p


@dataclass
class Word:
    text: str                 # as recognised (case and punctuation kept)
    t_ms: float               # recogniser's time for the first token (approximate!)
    logprob: float = 0.0      # mean token log-probability (confidence)
    end_ms: float | None = None
    source: str = ""

    def norm(self) -> str:
        return "".join(ch for ch in self.text.upper() if ch.isalnum() or ch in "'-$.")


@dataclass
class Transcript:
    text: str
    words: list[Word] = field(default_factory=list)


def _words_from_tokens(tokens, timestamps, logprobs, offset_ms: float, source: str) -> list[Word]:
    """Join sub-word tokens into words. A token that starts with a space (or the
    sentencepiece marker) starts a new word."""
    words: list[Word] = []
    cur, t0, lps = "", None, []
    has_lp = logprobs is not None and len(logprobs) == len(tokens)
    for i, tok in enumerate(tokens):
        ts = timestamps[i] if i < len(timestamps) else (timestamps[-1] if len(timestamps) else 0.0)
        starts = tok.startswith(" ") or tok.startswith("\u2581")
        piece = tok.replace("\u2581", " ").strip()
        if starts and cur:
            words.append(Word(cur, t0 * 1000.0 + offset_ms, float(np.mean(lps)) if lps else 0.0, source=source))
            cur, t0, lps = "", None, []
        if not piece:
            continue
        if t0 is None:
            t0 = ts
        cur += piece
        if has_lp:
            lps.append(float(logprobs[i]))
    if cur:
        words.append(Word(cur, (t0 or 0.0) * 1000.0 + offset_ms, float(np.mean(lps)) if lps else 0.0, source=source))
    return words


class Parakeet:
    name = "parakeet"

    def __init__(self, num_threads: int | None = None):
        import sherpa_onnx
        d = ensure_model("parakeet")
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            num_threads=num_threads or max(1, min(8, os.cpu_count() or 2)),
            model_type="nemo_transducer", decoding_method="greedy_search")

    def transcribe(self, x16: np.ndarray, offset_ms: float = 0.0) -> Transcript:
        s = self.rec.create_stream()
        s.accept_waveform(16000, x16)
        self.rec.decode_stream(s)
        r = s.result
        lp = getattr(r, "ys_log_probs", None)
        words = _words_from_tokens(list(r.tokens), list(r.timestamps), lp, offset_ms, self.name)
        return Transcript(r.text.strip(), words)


class Whisper:
    def __init__(self, size: str = "turbo", num_threads: int | None = None):
        import sherpa_onnx
        key = f"whisper-{size}"
        spec = MODELS[key]
        d = ensure_model(key)
        p = spec["prefix"]
        self.name = key
        self.rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(d / f"{p}-encoder.int8.onnx"), decoder=str(d / f"{p}-decoder.int8.onnx"),
            tokens=str(d / f"{p}-tokens.txt"), language="en", task="transcribe",
            num_threads=num_threads or max(1, min(8, os.cpu_count() or 2)))

    def transcribe(self, x16: np.ndarray, offset_ms: float = 0.0) -> Transcript:
        """Text only (no usable word times); `x16` must be shorter than 30 s."""
        s = self.rec.create_stream()
        s.accept_waveform(16000, x16[: 16000 * 29])
        self.rec.decode_stream(s)
        r = s.result
        text = r.text.strip()
        lp = getattr(r, "ys_log_probs", None)
        conf = float(np.mean(lp)) if lp is not None and len(lp) else 0.0
        words = [Word(w, offset_ms, conf, source=self.name) for w in text.split()]
        return Transcript(text, words)
