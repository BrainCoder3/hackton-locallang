# ASR baseline and fine-tuning for Dioula and Mooré

Two questions, in this order:

1. **Baseline**: how well does `facebook/mms-1b-all` transcribe Dioula (`dyu`) and Mooré (`mos`) as released?
2. **Fine-tuning**: does training its small language adapter on more speech lower the error rate?

The model service already uses MMS when `ASR_BACKEND=local`, so the baseline measures that backend.

## Results

No result yet. A number belongs here only with the JSON file written by `evaluate_mms.py`: model, adapter,
number of clips, minutes of audio and 95% interval.

| Language | Test set | Clips | Adapter | WER | CER |
|----------|----------|-------|---------|-----|-----|
| dyu | Koumankan4Dyula test | – | released by Meta | not run | not run |
| dyu | Koumankan4Dyula test | – | fine-tuned | not run | not run |

## Setup

Python 3.11 and `ffmpeg`. For a GPU, install the CUDA build of PyTorch first.

```bash
cd training
pip install -r requirements.txt
python -m pytest        # offline, uses a tiny random model
```

## Data

A dataset is a CSV with `audio_path` (relative to the CSV), `transcript` and, if known, `speaker_code`.

- **[corpus-dioula](https://github.com/BrainCoder3/corpus-dioula)**: its export (`manifest.csv` and `audio/`)
  works as is.
- **[Koumankan4Dyula](https://huggingface.co/datasets/uvci/koumankan4dyula)**: Common Voice Dioula, 8,065 train,
  1,471 dev and 1,393 test clips. Accept its terms on Hugging Face, run `hf auth login`, then:

  ```bash
  python prepare_koumankan.py --split test --output corpus     # then dev and train
  ```

Do not commit audio or transcripts: `training/corpus/` and `training/runs/` are git-ignored.

## 1. Baseline

```bash
python evaluate_mms.py --lang dyu --manifest corpus/test.csv --output results/baseline-dyu
```

## 2. Fine-tuning

```bash
python finetune_mms.py --lang dyu --train corpus/train.csv --dev corpus/dev.csv --output runs/dyu
python evaluate_mms.py --lang dyu --manifest corpus/test.csv \
    --adapter runs/dyu/adapter.dyu.safetensors --output results/finetuned-dyu
```

Only the adapter layers and the output layer are trained; the base model stays frozen in half precision.
Epoch 0 is the released adapter scored on dev, and a file is saved only if an epoch beats it. Lower
`--batch-size` or `--max-seconds` if the GPU runs out of memory. Choose settings on dev, and run the
test set once at the end.

## 3. Use the adapter in the service

```bash
ASR_BACKEND=local MMS_ADAPTER_DIR=/path/to/runs/dyu uvicorn app.main_asr:app --port 8001
```

A language without a file in that folder keeps Meta's adapter.

## Reading the numbers

- **Normalisation.** Reference and output are lowercased and reduced to the letters MMS can produce.
  Punctuation, digits and apostrophes are removed. The JSON lists the letters that had to be changed.
- **Spelling.** Written Dioula varies (`tôgô` or `tɔgɔ`), so a correct transcription can count as wrong. CER
  suffers less than WER.
- **Intervals.** They resample speakers when `speaker_code` is present, and clips otherwise. Koumankan does not
  publish speakers, so its interval is probably too narrow, and overlap between its splits cannot be checked.
- **Bible recordings.** MMS was trained on readings of religious texts. Do not use Bible audio as a Mooré test
  set: it may already have been seen.
- **Licence.** `facebook/mms-1b-all` is CC-BY-NC 4.0, so adapters built on it are for non-commercial use.
