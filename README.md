# AI Exam Grader

Arabic handwriting recognition built on TrOCR, with a scorer to measure how well it reads. The repo holds one recognition script, `test_htr.py`, that loads a TrOCR checkpoint, reads a photo of a handwritten Arabic line and prints the text, and `evaluate.py`, which turns a set of known transcripts into character and word error rates.

It does not grade anything yet. There is no answer key and no exam model in the repo; the name is the plan, and the code is the recognition step plus the tool that measures it.

## What it does

1. Loads `TrOCRProcessor` and `VisionEncoderDecoderModel` from `models/htr/ArTrOCR-HTR`.
2. Picks CUDA when PyTorch sees a GPU, CPU otherwise.
3. Sets `interpolate_pos_encoding = True` on the ViT encoder and patches the encoder's forward pass to pass the flag through, which the resized line images need.
4. Reads the image path from the command line, resizes the line to 102 px high with the aspect ratio kept, and pastes it on a 512x102 white canvas. A line wider than 512 px is squashed to fit.
5. Generates up to 140 tokens and prints the decoded text.

## Measure it

`evaluate.py` scores predictions against transcripts you trust. The input is a CSV with a header row and three columns: `id`, `reference`, `prediction`.

```csv
id,reference,prediction
line-1,الطالب مجتهد,الطالب مجتهد
line-2,الامتحان صعب,الامتحان سهل
```

```bash
python evaluate.py samples.csv
python evaluate.py samples.csv --json-out report.json --quiet
```

It prints one line per sample, then a summary:

```
line-1       CER 0.0000  WER 0.0000  0/12 chars
line-2       CER 0.2500  WER 0.5000  3/12 chars
  reference: الامتحان صعب
  predicted: الامتحان سهل
samples 2 | exact 1 | CER 0.1250 | WER 0.2500
```

- CER is the character edit distance over the reference characters, WER the same over words, both from a Levenshtein distance implemented in the file. Zero means an exact match; either can pass 1 when the prediction runs longer than the reference.
- The summary is the aggregate over the whole set, not the average of the per-line rates, so long lines weigh more than short ones.
- `--json-out` writes the per-sample rows and the summary for tracking runs over time. A sample with an empty reference reports `n/a` and is left out of the totals.

## The model directory

`models/htr/ArTrOCR-HTR/` holds `config.json` and `generation_config.json` only. The config is a ViT encoder with 768 hidden size and 12 layers over a TrOCR decoder with a 50,314-token vocabulary.

The weights are not in the repo. `from_pretrained` on this directory fails on a fresh clone until a `pytorch_model.bin` or `model.safetensors` sits next to the config files.

## Run it

```bash
pip install -r requirements.txt
python test_htr.py data/samples/arabic_line.jpg
python evaluate.py samples.csv
```

The GPU memory line at the end of a recognition run only prints when the run is on CUDA. The scorer needs nothing beyond the standard library, so it runs anywhere.

Tests:

```bash
pip install pytest
python -m pytest tests -q
```

Eleven tests cover the edit distance, the two error rates, the aggregation and the CSV reader, including Arabic strings.

## Layout

| Path | What is in it |
| --- | --- |
| `test_htr.py` | the recognition pipeline: load, preprocess, generate, decode |
| `evaluate.py` | CER and WER against a CSV of known transcripts |
| `tests/test_evaluate.py` | tests for the scorer |
| `models/htr/ArTrOCR-HTR/` | model config and generation config, no weights |
| `data/samples/arabic_line.jpg` | one sample line image |
| `requirements.txt` | torch, transformers, opencv-python, pillow, numpy, pytest |

## Limits

- Single line images only. No page segmentation and no layout detection.
- No training or fine-tuning code, and no record of how the checkpoint was trained.
- The scorer measures; it does not produce predictions. To score a set you still have to run `test_htr.py` on each image and collect the output, or supply predictions from another run.
- No accuracy figure is quoted here because the repo holds no scored run yet.
