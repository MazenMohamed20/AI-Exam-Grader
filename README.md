# AI Exam Grader

Arabic handwriting recognition built on TrOCR. The repo holds one script, `test_htr.py`, that loads a TrOCR checkpoint, reads a photo of a handwritten Arabic line and prints the text the model reads back.

It does not grade anything yet. There is no answer key, no scoring and no exam model in the repo. The name is the plan; the code is the recognition step.

## What it does

1. Loads `TrOCRProcessor` and `VisionEncoderDecoderModel` from `models/htr/ArTrOCR-HTR`.
2. Picks CUDA when PyTorch sees a GPU, CPU otherwise.
3. Sets `interpolate_pos_encoding = True` on the ViT encoder and patches the encoder's forward pass to pass the flag through, which the resized line images need.
4. Reads the image path from the command line, resizes the line to 102 px high with the aspect ratio kept, and pastes it on a 512x102 white canvas. A line wider than 512 px is squashed to fit.
5. Generates up to 140 tokens and prints the decoded text.

## The model directory

`models/htr/ArTrOCR-HTR/` holds `config.json` and `generation_config.json` only. The config is a ViT encoder with 768 hidden size and 12 layers over a TrOCR decoder with a 50,314-token vocabulary.

The weights are not in the repo. `from_pretrained` on this directory fails on a fresh clone until a `pytorch_model.bin` or `model.safetensors` sits next to the config files.

## Run it

```bash
pip install torch transformers opencv-python pillow numpy
python test_htr.py data/samples/arabic_line.jpg
```

The GPU memory line at the end only prints when the run is on CUDA.

## Layout

| Path | What is in it |
| --- | --- |
| `test_htr.py` | the whole pipeline: load, preprocess, generate, decode |
| `models/htr/ArTrOCR-HTR/` | model config and generation config, no weights |
| `data/samples/arabic_line.jpg` | one sample line image |

## Limits

- Single line images only. No page segmentation and no layout detection.
- No training or fine-tuning code, and no record of how the checkpoint was trained.
- No accuracy figures. Nothing in the repo evaluates the model on a labelled set.
- No requirements file; the dependencies are the five listed above.
