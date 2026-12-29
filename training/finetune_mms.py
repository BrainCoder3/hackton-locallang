"""Fine-tune the MMS adapter of one language. The 1B-parameter base stays frozen.

python finetune_mms.py --lang dyu --train corpus/train.csv --dev corpus/dev.csv --output runs/dyu

Writes adapter.<lang>.safetensors only when it beats the released adapter on
the dev set (lowest CER). Keep the test set for evaluate_mms.py, once, at the end.
"""

import argparse
import json
import random
from pathlib import Path

import torch

from data import SAMPLE_RATE, check_disjoint, load_audio, normalize, read_manifest
from mms import LANGUAGES, adapter_parameters, alphabet, evaluate, load_model, save_adapter


def prepare_for_training(model) -> list[torch.nn.Parameter]:
    """Freeze the base and return the trainable adapter weights, in float32."""
    model.requires_grad_(False)
    parameters = list(adapter_parameters(model).values())
    for parameter in parameters:
        # GradScaler needs float32 weights; autocast still computes in float16.
        parameter.data = parameter.data.float()
        parameter.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.layerdrop = 0.0
    model.config.ctc_zero_infinity = True
    model.config.ctc_loss_reduction = "mean"
    return parameters


def make_batch(processor, items: list[tuple]) -> dict[str, torch.Tensor]:
    audio, texts = zip(*items)
    batch = processor(list(audio), sampling_rate=SAMPLE_RATE, padding=True, return_attention_mask=True, return_tensors="pt")
    labels = processor.tokenizer(list(texts), padding=True, return_tensors="pt")
    batch["labels"] = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
    return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", required=True, choices=LANGUAGES)
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-seconds", type=float, default=15, help="skip longer training clips (memory)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, dev = read_manifest(args.train), read_manifest(args.dev)
    check_disjoint(train, dev)

    model, processor = load_model(args.lang)
    letters = alphabet(processor)
    # Decoded clips stay in memory: about 230 MB per hour of speech.
    items = [(load_audio(clip.audio), normalize(clip.text, letters)) for clip in train]
    items = [(a, t) for a, t in items if t and 0.5 <= len(a) / SAMPLE_RATE <= args.max_seconds]
    if not items:
        raise SystemExit("No usable training clip")
    print(f"{len(items)}/{len(train)} training clips, {sum(len(a) for a, _ in items) / SAMPLE_RATE / 60:.1f} min")

    baseline, _ = evaluate(model, processor, dev)
    print(f"epoch 0 (released adapter): dev WER {baseline['wer']:.3f} CER {baseline['cer']:.3f}")
    history, best = [{"epoch": 0, **baseline}], baseline["cer"]

    parameters = prepare_for_training(model)
    use_amp = model.device.type == "cuda"
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batches_per_epoch = -(-len(items) // args.batch_size)
    updates = args.epochs * -(-batches_per_epoch // args.grad_accum)
    warmup = max(1, updates // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0.0, (updates - step) / max(1, updates - warmup)))
    )
    adapter_path = args.output / f"adapter.{args.lang}.safetensors"
    args.output.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(items)
        batches = [items[i : i + args.batch_size] for i in range(0, len(items), args.batch_size)]
        total = 0.0
        for start in range(0, len(batches), args.grad_accum):
            group = batches[start : start + args.grad_accum]
            for batch in group:
                inputs = make_batch(processor, batch).to(model.device)
                with torch.autocast(model.device.type, dtype=torch.float16, enabled=use_amp):
                    loss = model(**inputs).loss
                scaler.scale(loss / len(group)).backward()
                total += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        model.eval()
        summary, _ = evaluate(model, processor, dev)
        history.append({"epoch": epoch, "train_loss": total / len(batches), **summary})
        print(f"epoch {epoch}: loss {total / len(batches):.3f} dev WER {summary['wer']:.3f} CER {summary['cer']:.3f}")
        if summary["cer"] < best:
            best = summary["cer"]
            save_adapter(model, adapter_path)
        config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        (args.output / "history.json").write_text(json.dumps({"args": config, "epochs": history}, indent=2))

    if best < baseline["cer"]:
        print(f"Best adapter (dev CER {best:.3f}): {adapter_path}")
    else:
        print("No epoch beat the released adapter; nothing saved")


if __name__ == "__main__":
    main()
