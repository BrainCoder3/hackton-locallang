import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from data import SAMPLE_RATE, Clip, check_disjoint, load_audio, normalize, read_manifest, unsupported_letters
from metrics import error_rates
from prepare_koumankan import export

DYU = set("-abcdefghijklmnoprstuvwyzŋɔɛɲ")
MOS = set("-abdefghiklmnoprstuvwyzãõĩũɛɩʋẽ")


@pytest.mark.parametrize(
    "text, alphabet, expected",
    [
        ("N bɛ Taa, sugu la!", DYU, "n bɛ taa sugu la"),
        ("A tôgô bi", DYU, "a togo bi"),
        ("a b'a fɔ", DYU, "a b a fɔ"),
        ("Tɔ\u0300nɔ", DYU, "tɔ nɔ"),
        ("Wẽnnaam yãame", MOS, "wẽnnaam yãame"),
        ("We\u0303nnaam 12", MOS, "wẽnnaam"),
        ("x 2027 ?", DYU, ""),
    ],
)
def test_normalize(text, alphabet, expected):
    assert normalize(text, alphabet) == expected


def test_unsupported_letters():
    assert unsupported_letters("A tôgô bi, x!", DYU) == {"ô", "x"}


def test_reads_a_corpus_dioula_export(tmp_path):
    (tmp_path / "manifest.csv").write_text(
        "id,speaker_code,prompt,region,transcript,duration_ms,created_at,audio_path\r\n"
        '"ab","S01","Bonjour","","I ni ""sogoma""","1200","2026-12-01","audio/ab.webm"\r\n',
        encoding="utf-8",
    )
    assert read_manifest(tmp_path / "manifest.csv") == [Clip(tmp_path / "audio/ab.webm", 'I ni "sogoma"', "S01")]


def test_rejects_a_manifest_without_transcripts(tmp_path):
    (tmp_path / "m.csv").write_text("audio_path\na.wav\n")
    with pytest.raises(ValueError, match="transcript"):
        read_manifest(tmp_path / "m.csv")


def test_split_leaks_are_refused(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    check_disjoint([Clip(a, "x", "S1")], [Clip(b, "x", "S2")])
    check_disjoint([Clip(a, "x", None)], [Clip(b, "x", None)])
    with pytest.raises(ValueError, match="S1"):
        check_disjoint([Clip(a, "x", "S1")], [Clip(b, "x", "S1")])
    with pytest.raises(ValueError, match="recording"):
        check_disjoint([Clip(a, "x", None)], [Clip(a, "x", None)])


def test_load_audio_resamples_to_mono(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros((44_100, 2)), 44_100)
    audio = load_audio(tmp_path / "a.wav")
    assert audio.ndim == 1 and abs(len(audio) - SAMPLE_RATE) < 50
    with pytest.raises(RuntimeError):
        load_audio(tmp_path / "missing.wav")


def test_error_rates_are_corpus_level():
    result = error_rates(["a b c d", "a b"], ["a b c d", "a x"], resamples=200)
    assert result["wer"] == pytest.approx(1 / 6)
    assert result["cer"] == pytest.approx(1 / 10)
    assert result["ci_resampled_by"] == "clip"
    low, high = result["wer_ci95"]
    assert low <= result["wer"] <= high


def test_error_rates_resample_known_speakers():
    result = error_rates(["a b"] * 4, ["a b", "a b", "x y", "x y"], ["S1", "S1", "S2", "S2"], resamples=200)
    assert (result["speakers"], result["ci_resampled_by"]) == (2, "speaker")
    assert result["wer_ci95"] == [0.0, 1.0]
    assert "wer_ci95" not in error_rates(["a"] * 2, ["a"] * 2, ["S1", "S1"])


def test_koumankan_export(tmp_path):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(4410), 44_100, format="WAV")
    rows = [{"dyu": f"tile {i}", "audio": {"bytes": buffer.getvalue(), "path": None}} for i in range(3)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "x.parquet")
    assert export([str(tmp_path / "x.parquet")], "test", tmp_path, limit=2) == 2
    clips = read_manifest(tmp_path / "test.csv")
    assert [c.text for c in clips] == ["tile 0", "tile 1"]
    assert len(load_audio(clips[1].audio)) == 1600
