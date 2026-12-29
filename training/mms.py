"""Load MMS for one language, transcribe clips and score them."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, Wav2Vec2ForCTC

from data import SAMPLE_RATE, Clip, load_audio, normalize, unsupported_letters
from metrics import error_rates

MODEL_NAME = "facebook/mms-1b-all"
LANGUAGES = ("dyu", "mos")
MAX_EVAL_SECONDS = 30


def load_model(lang: str, adapter: str | Path | None = None, model_name: str = MODEL_NAME):
    """Return (model, processor) with the language adapter Meta released, or `adapter`."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_name, target_lang=lang)
    model = Wav2Vec2ForCTC.from_pretrained(
        model_name,
        target_lang=lang,
        ignore_mismatched_sizes=True,
        # The frozen base alone needs 3.9 GB in float32, 1.9 GB in float16.
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    if adapter:
        load_adapter(model, adapter)
    return model.to(device).eval(), processor


def alphabet(processor) -> set[str]:
    return {token for token in processor.tokenizer.get_vocab() if len(token) == 1 and token != "|"}


def adapter_parameters(model) -> dict[str, torch.nn.Parameter]:
    """The language-specific weights: one small adapter per layer and the output layer."""
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if "adapter_layer" in name or name.startswith("lm_head.")
    }


def save_adapter(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: p.detach().to("cpu", torch.float32).contiguous() for name, p in adapter_parameters(model).items()}
    save_file(state, path, metadata={"format": "pt"})


def load_adapter(model, path: str | Path) -> None:
    state = load_file(path)
    expected = adapter_parameters(model)
    if state.keys() != expected.keys():
        raise ValueError(f"{path} is not an adapter for this model")
    with torch.no_grad():
        for name, parameter in expected.items():
            parameter.copy_(state[name])


@torch.inference_mode()
def transcribe(model, processor, audio: np.ndarray) -> str:
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(model.device)
    with torch.autocast(model.device.type, dtype=torch.float16, enabled=model.device.type == "cuda"):
        logits = model(**inputs).logits
    return processor.batch_decode(logits.argmax(-1))[0]


def evaluate(model, processor, clips: list[Clip]) -> tuple[dict, list[dict]]:
    """Return the summary and one row per scored clip."""
    letters = alphabet(processor)
    rows, skipped, changed, seconds = [], 0, set(), 0.0
    for clip in clips:
        reference = normalize(clip.text, letters)
        audio = load_audio(clip.audio)
        duration = len(audio) / SAMPLE_RATE
        # Under 0.1 s there is no frame to decode.
        if not reference or not 0.1 <= duration <= MAX_EVAL_SECONDS:
            skipped += 1
            continue
        changed |= unsupported_letters(clip.text, letters)
        seconds += duration
        hypothesis = normalize(transcribe(model, processor, audio), letters)
        rows.append(
            {"audio": clip.audio.name, "speaker": clip.speaker, "reference": reference, "hypothesis": hypothesis}
        )
    if not rows:
        raise ValueError("No clip could be scored")
    summary = error_rates(
        [r["reference"] for r in rows], [r["hypothesis"] for r in rows], [r["speaker"] for r in rows]
    )
    summary |= {
        "minutes": round(seconds / 60, 2),
        "skipped": skipped,
        "letters_outside_mms_alphabet": "".join(sorted(changed)),
    }
    return summary, rows
