import sys
import torch
import cv2
import numpy as np

from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_PATH = "models/htr/ArTrOCR-HTR"

def main():
    print("=" * 50)
    print("       Arabic Handwriting Recognition Test")
    print("=" * 50)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\n[1/4] Loading processor...")
    processor = TrOCRProcessor.from_pretrained(MODEL_PATH)

    print("[2/4] Loading model...")
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH)
    model.to(device)

    # Required model configuration
    model.config.encoder.interpolate_pos_encoding = True

    original_forward = model.encoder.forward

    def patched_forward(pixel_values, *args, **kwargs):
        kwargs["interpolate_pos_encoding"] = True
        return original_forward(pixel_values, *args, **kwargs)

    model.encoder.forward = patched_forward
    model.eval()

    print("[3/4] Model loaded successfully!")

    if len(sys.argv) < 2:
        print("\nNo image supplied.")
        print("Usage: python test_htr.py path_to_image.png")
        return

    image_path = sys.argv[1]
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    print("[4/4] Processing image...")

    img = Image.fromarray(image).convert("RGB")

    target_h = 102
    target_w = 512

    w, h = img.size
    scale = target_h / h
    new_w = int(w * scale)

    img = img.resize(
        (new_w, target_h),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new("RGB", (target_w, target_h), 255)

    if new_w <= target_w:
        canvas.paste(img, (0, 0))
    else:
        img = img.resize(
            (target_w, target_h),
            Image.Resampling.LANCZOS
        )
        canvas.paste(img, (0, 0))

    processed_image = cv2.cvtColor(
        np.array(canvas),
        cv2.COLOR_BGR2RGB
    )

    pixel_values = processor(
        processed_image,
        return_tensors="pt"
    ).pixel_values.to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            pixel_values,
            max_length=140
        )

    predicted_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    print("\n" + "=" * 50)
    print("RECOGNIZED ARABIC TEXT:")
    print("=" * 50)
    print(predicted_text)
    print("=" * 50)

    print(f"\nGPU Memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB"
          if device == "cuda" else "")

if __name__ == "__main__":
    main()
