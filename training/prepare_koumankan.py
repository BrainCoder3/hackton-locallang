"""Turn Koumankan4Dyula (Common Voice Dioula) into WAV files and a manifest.

The dataset is gated: accept its terms at
https://huggingface.co/datasets/uvci/koumankan4dyula, then run `hf auth login`.

python prepare_koumankan.py --split test --output corpus
"""

import argparse
import csv
import io
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

REPO = "uvci/koumankan4dyula"


def export(parquet_files: list[str], split: str, output: Path, limit: int | None = None) -> int:
    audio_dir = output / "audio" / split
    audio_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as file:
        # No speaker_code: the dataset does not publish speaker identifiers.
        writer = csv.writer(file)
        writer.writerow(["audio_path", "transcript"])
        for parquet in parquet_files:
            for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64, columns=["dyu", "audio"]):
                for row in batch.to_pylist():
                    if limit is not None and count >= limit:
                        return count
                    samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]))
                    path = audio_dir / f"{count:05d}.wav"
                    sf.write(path, samples, rate)
                    writer.writerow([path.relative_to(output).as_posix(), row["dyu"]])
                    count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["train", "dev", "test"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="keep only the first N clips")
    args = parser.parse_args()

    names = sorted(
        name
        for name in HfApi().list_repo_files(REPO, repo_type="dataset")
        if name.startswith(f"data/{args.split}-") and name.endswith(".parquet")
    )
    files = [hf_hub_download(REPO, name, repo_type="dataset") for name in names]
    print(f"{export(files, args.split, args.output, args.limit)} clips -> {args.output / args.split}.csv")


if __name__ == "__main__":
    main()
