"""Runs the real training loop on a tiny random model: no download, a few seconds."""

import json

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor

import finetune_mms
from mms import adapter_parameters, load_adapter, save_adapter


@pytest.fixture
def tiny(tmp_path):
    vocab = {t: i for i, t in enumerate(["<pad>", "<s>", "</s>", "<unk>", "|", *"abeilnost"])}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    processor = Wav2Vec2Processor(
        Wav2Vec2FeatureExtractor(return_attention_mask=True),
        Wav2Vec2CTCTokenizer(tmp_path / "vocab.json", word_delimiter_token="|"),
    )
    torch.manual_seed(0)
    config = Wav2Vec2Config(
        vocab_size=len(vocab), pad_token_id=0, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=16, conv_dim=(16, 16, 16), conv_stride=(5, 8, 8), conv_kernel=(10, 8, 8),
        num_feat_extract_layers=3, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
        adapter_attn_dim=4, do_stable_layer_norm=True, feat_extract_norm="layer",
    )
    return Wav2Vec2ForCTC(config).eval(), processor


def write_split(folder, name, speaker):
    rng = np.random.default_rng(0)
    lines = ["audio_path,transcript,speaker_code"]
    for i in range(3):
        sf.write(folder / f"{name}{i}.wav", rng.normal(0, 0.1, 16_000), 16_000)
        lines.append(f"{name}{i}.wav,i ni sini,{speaker}")
    (folder / f"{name}.csv").write_text("\n".join(lines))
    return str(folder / f"{name}.csv")


def test_only_the_adapter_is_trained(tiny, tmp_path, monkeypatch):
    model, processor = tiny
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    monkeypatch.setattr(finetune_mms, "load_model", lambda lang: (model, processor))
    monkeypatch.setattr(
        "sys.argv",
        ["finetune_mms.py", "--lang", "dyu", "--train", write_split(tmp_path, "train", "S1"),
         "--dev", write_split(tmp_path, "dev", "S2"), "--output", str(tmp_path / "run"),
         "--epochs", "3", "--grad-accum", "2", "--lr", "0.01"],
    )
    finetune_mms.main()

    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    adapter = set(adapter_parameters(model))
    assert changed and changed <= adapter
    assert any("adapter_layer" in n for n in changed) and "lm_head.weight" in changed
    epochs = json.loads((tmp_path / "run/history.json").read_text())["epochs"]
    assert [e["epoch"] for e in epochs] == [0, 1, 2, 3]
    assert epochs[-1]["train_loss"] < epochs[1]["train_loss"]


def test_adapter_round_trip(tiny, tmp_path):
    model, _ = tiny
    path = tmp_path / "adapter.dyu.safetensors"
    save_adapter(model, path)
    original = model.lm_head.weight.detach().clone()
    torch.nn.init.zeros_(model.lm_head.weight)
    load_adapter(model, path)
    assert torch.equal(model.lm_head.weight, original)
