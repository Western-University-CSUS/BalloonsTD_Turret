"""Draw saved dataset annotations on copies of 20 randomly sampled images."""

from pathlib import Path
from random import Random

import cv2

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def write_previews(samples, output):
    sample = Random(5).sample(samples, min(20, len(samples)))
    output.mkdir(parents=True, exist_ok=True)

    for number, (image_path, label_path) in enumerate(sample, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            raise SystemExit(f"Could not open {image_path}")
        height, width = image.shape[:2]

        for row in label_path.read_text().splitlines():
            if not row.strip():
                continue
            _, cx, cy, box_width, box_height = row.split()
            cx, cy, box_width, box_height = map(float, (cx, cy, box_width, box_height))
            left = round((cx - box_width / 2) * width)
            right = round((cx + box_width / 2) * width)
            top = round((cy - box_height / 2) * height)
            bottom = round((cy + box_height / 2) * height)
            cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)

        preview = output / f"{number:02d}_{image_path.stem}.jpg"
        if not cv2.imwrite(str(preview), image):
            raise SystemExit(f"Could not save {preview}")

    print(f"Saved {len(sample)} previews in {output}")


def main():
    data_root = Path(__file__).resolve().parents[1] / "pinpoint-data"
    dataset = data_root / "prepared" / "serhiibiruk"
    samples = [
        (image, dataset / "labels" / image.with_suffix(".txt").name)
        for image in sorted((dataset / "images").iterdir())
        if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES
    ]
    write_previews(samples, data_root / "previews" / "serhiibiruk")


if __name__ == "__main__":
    main()
