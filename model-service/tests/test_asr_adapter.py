"""Chargement d'un adaptateur MMS fine-tune, sans telecharger de modele."""

import pytest
import torch
from safetensors.torch import save_file

from app.services.asr import ASR


@pytest.fixture
def asr(tmp_path):
    instance = ASR.__new__(ASR)
    instance.model = torch.nn.ModuleDict({"lm_head": torch.nn.Linear(2, 2, bias=False)})
    instance._adapter_dir = tmp_path
    return instance


def test_uses_the_finetuned_adapter(asr, tmp_path):
    save_file({"lm_head.weight": torch.ones(2, 2)}, tmp_path / "adapter.dyu.safetensors")
    asr._load_finetuned_adapter("dyu")
    assert torch.equal(asr.model["lm_head"].weight, torch.ones(2, 2))


@pytest.mark.parametrize("directory_set", [True, False])
def test_keeps_the_released_adapter_without_a_file(asr, directory_set):
    if not directory_set:
        asr._adapter_dir = None
    before = asr.model["lm_head"].weight.detach().clone()
    asr._load_finetuned_adapter("mos")
    assert torch.equal(asr.model["lm_head"].weight, before)


def test_rejects_a_file_that_is_not_an_adapter(asr, tmp_path):
    save_file({"other.weight": torch.ones(1)}, tmp_path / "adapter.dyu.safetensors")
    with pytest.raises(ValueError):
        asr._load_finetuned_adapter("dyu")
