"""Score MMS on a manifest: the baseline, or a fine-tuned adapter with --adapter.

python evaluate_mms.py --lang dyu --manifest corpus/test.csv --output results/baseline-dyu
"""

import argparse
import csv
import json
from pathlib import Path

from data import read_manifest
from mms import LANGUAGES, MODEL_NAME, evaluate, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", required=True, choices=LANGUAGES)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--adapter", help="adapter written by finetune_mms.py")
    parser.add_argument("--output", required=True, type=Path, help="writes <output>.json and <output>.csv")
    args = parser.parse_args()

    clips = read_manifest(args.manifest)
    model, processor = load_model(args.lang, args.adapter)
    summary, rows = evaluate(model, processor, clips)
    summary = {
        "model": MODEL_NAME,
        "adapter": args.adapter or "released by Meta",
        "lang": args.lang,
        "manifest": args.manifest,
        **summary,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(f"{args.output}.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
