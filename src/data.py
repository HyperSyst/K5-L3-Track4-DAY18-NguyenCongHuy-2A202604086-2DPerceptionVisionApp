"""Render independent synthetic tray sources and record slot labels."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs" / "dataset"
SIZE = (300, 208)
CENTERS = tuple((x, y) for y in (56, 152) for x in (58, 150, 242))
SLOTS = tuple(f"slot_{number}" for number in range(1, len(CENTERS) + 1))
FIELDS = ("image", "source", *SLOTS)

# Each tuple defines a separate source: seed, palette, lighting angle and surface.
SOURCES = {
    "train": (
        (211, (76, 91, 98), 0.3, "grain"), (229, (170, 151, 127), 1.4, "lines"),
        (241, (110, 110, 116), 2.3, "grain"), (257, (46, 67, 57), 3.4, "lines"),
        (263, (177, 162, 183), 4.2, "grain"), (277, (97, 119, 149), 5.5, "lines"),
        (283, (186, 188, 174), 0.9, "grain"), (293, (114, 80, 72), 2.8, "lines"),
    ),
    "val": (
        (401, (130, 111, 91), 0.7, "lines"), (419, (71, 97, 111), 3.7, "grain"),
        (433, (159, 163, 152), 5.0, "marks"),
    ),
    "test": (
        (601, (147, 136, 112), 2.1, "marks"), (619, (77, 91, 121), 4.8, "lines"),
        (641, (126, 130, 134), 0.4, "wash"),
    ),
}
SOURCE_COUNTS = {"train": 72, "val": 40, "test": 12}
Y, X = np.indices((SIZE[1], SIZE[0]), dtype=np.float32)


def circle(x, y, radius):
    return (x - radius, y - radius, x + radius, y + radius)


def paint_token(draw, rng, x, y, palette, wash):
    x, y = x + rng.integers(-5, 6), y + rng.integers(-5, 6)
    radius = int(rng.integers(15, 27))
    colors = ((192, 143, 72), (188, 185, 177), (146, 98, 77), (91, 100, 113))
    color = np.array(colors[rng.integers(len(colors))], dtype=float)
    if wash:
        color = 0.20 * color + 0.80 * np.asarray(palette)
    color += rng.integers(-17, 18)

    def shade(delta):
        return tuple(np.clip(color + delta, 0, 255).astype(int))

    draw.ellipse(circle(x + 2, y + 3, radius), fill=shade(-29 if wash else -53))
    draw.ellipse(circle(x, y, radius), fill=shade(0), outline=shade(27), width=2)
    draw.ellipse(circle(x, y, radius - 3), outline=shade(-17), width=1)
    draw.arc(circle(x, y, radius - 2), 200, 310, fill=shade(42), width=2)
    draw.ellipse(circle(x, y, radius // 3), outline=shade(13), width=1)
    draw.line((x - 3, y + 3, x + 3, y - 4), fill=shade(19), width=2)


def render(rng, palette, angle, surface, labels):
    image = Image.new("RGB", SIZE, palette)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((10, 9, 289, 198), radius=17, outline=tuple(c - 20 for c in palette), width=2)
    for (x, y), filled in zip(CENTERS, labels):
        draw.ellipse(circle(x, y, 35), fill=tuple(c - 8 for c in palette), outline=tuple(c - 28 for c in palette), width=2)
        draw.arc(circle(x, y, 33), 10, 160, fill=tuple(c + 14 for c in palette), width=1)
        if not filled and surface in {"marks", "wash"} and rng.random() < 0.65:
            # Wear from earlier use resembles an incomplete coin-sized rim.
            radius, start = int(rng.integers(13, 25)), int(rng.integers(360))
            draw.arc(circle(x + 2, y - 1, radius), start, start + 247,
                     fill=tuple(c - 26 for c in palette), width=2)
            draw.arc(circle(x + 2, y - 1, radius - 2), start + 80, start + 255,
                     fill=tuple(c + 11 for c in palette), width=1)
        if filled:
            paint_token(draw, rng, x, y, palette, surface == "wash")

    direction = angle + rng.uniform(-0.22, 0.22)
    ramp = (X / SIZE[0] - 0.5) * np.cos(direction) + (Y / SIZE[1] - 0.5) * np.sin(direction)
    lighting = rng.uniform(-21, 16) + ramp * rng.uniform(21, 74)
    lighting += rng.normal(0, 3, size=X.shape).astype(np.float32)
    if surface in {"lines", "wash"}:
        lighting += 4 * np.sin((Y + X / 5) / 2.5)
    if surface == "wash":
        glare_x = rng.uniform(65, 240)
        lighting += 37 * np.exp(-((X - glare_x - 0.64 * Y + 60) / 30) ** 2)
    pixels = np.clip(np.asarray(image) + lighting[..., None], 0, 255).astype(np.uint8)
    blur = rng.uniform(0.30, 1.20) if surface != "wash" else rng.uniform(1.25, 2.30)
    return Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(blur))


def generate(split):
    directory = DATA / split
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for index, (seed, palette, angle, surface) in enumerate(SOURCES[split], 1):
            rng = np.random.default_rng(seed)
            source = f"{split}-{index:02}"
            counts = np.resize(rng.permutation(7), SOURCE_COUNTS[split])
            for number, count in enumerate(counts, 1):
                labels = np.zeros(len(CENTERS), dtype=int)
                labels[rng.choice(len(CENTERS), count, replace=False)] = 1
                name = f"{source}-{number:03}.png"
                render(rng, palette, angle, surface, labels).save(directory / name)
                writer.writerow((name, source, *labels))
    print(f"{split}: {len(SOURCES[split]) * SOURCE_COUNTS[split]} images -> {directory}")


def read_labels(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            (row["image"], row["source"], tuple(int(row[slot]) for slot in SLOTS))
            for row in csv.DictReader(handle)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=tuple(SOURCES))
    for split in parser.parse_args().splits:
        generate(split)


if __name__ == "__main__":
    main()
