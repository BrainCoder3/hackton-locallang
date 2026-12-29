"""Manifests, audio loading and text normalisation shared by the ASR scripts."""

import csv
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class Clip:
    audio: Path
    text: str
    speaker: str | None


def read_manifest(path: str | Path) -> list[Clip]:
    """Read a CSV with `audio_path` and `transcript`, and optionally `speaker_code`.

    This is the format exported by https://github.com/BrainCoder3/corpus-dioula.
    Audio paths are relative to the manifest.
    """
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = {"audio_path", "transcript"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(sorted(missing))}")
        clips = [
            Clip(path.parent / row["audio_path"], row["transcript"], row.get("speaker_code") or None)
            for row in reader
        ]
    if not clips:
        raise ValueError(f"{path}: no clips")
    return clips


def check_disjoint(train: list[Clip], held_out: list[Clip]) -> None:
    """Refuse a split that would leak a voice or a recording into the evaluation."""
    speakers = {c.speaker for c in train if c.speaker} & {c.speaker for c in held_out if c.speaker}
    if speakers:
        raise ValueError(f"Speakers in both splits: {', '.join(sorted(speakers)[:5])}")
    if {c.audio.resolve() for c in train} & {c.audio.resolve() for c in held_out}:
        raise ValueError("The same recording is in both splits")


def load_audio(path: str | Path) -> np.ndarray:
    """Decode any format ffmpeg reads (webm, ogg, mp3, wav...) to 16 kHz mono."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{path}: {result.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def normalize(text: str, alphabet: set[str]) -> str:
    """Lowercase and reduce a transcript to the letters MMS can output.

    A letter outside the alphabet loses its accent if that makes it valid
    (ô -> o in Dioula). Apostrophes, punctuation and digits become spaces.
    """
    result = []
    for char in unicodedata.normalize("NFC", text).lower():
        if char not in alphabet:
            char = unicodedata.normalize("NFD", char)[0]
        # A hyphen is in the MMS alphabets, but it is a spelling convention, not a sound.
        result.append(char if char.isalpha() and char in alphabet else " ")
    return " ".join("".join(result).split())


def unsupported_letters(text: str, alphabet: set[str]) -> set[str]:
    """Letters that `normalize` changes or drops, to report how lossy it is."""
    return {c for c in unicodedata.normalize("NFC", text).lower() if c.isalpha() and c not in alphabet}
