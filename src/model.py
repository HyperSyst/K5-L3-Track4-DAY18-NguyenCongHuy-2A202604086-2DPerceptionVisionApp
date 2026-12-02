"""Shared image preprocessing, CNN and checkpoint loading."""

import json

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from src.data import CENTERS, ROOT, SIZE

WEIGHTS = ROOT / "models" / "final.pt"
CONFIG = ROOT / "models" / "config.json"
PATCH_SIZE = 40
CROP_HALF = 32


class OccupancyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(256, 1),
        )

    def forward(self, patches):
        return self.layers(patches).squeeze(1)


def open_tray(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        # The source needs to be a straight-on crop of the six-slot tray.
        ratio = (image.width / image.height) / (SIZE[0] / SIZE[1])
        if abs(ratio - 1) > 0.10:
            raise ValueError("Ảnh cần có tỉ lệ gần 300:208 và được cắt sát mép khay.")
        return image.resize(SIZE, Image.Resampling.BILINEAR)


def patches(image):
    gray = image.convert("L")
    slots = []
    for x, y in CENTERS:
        crop = gray.crop((x - CROP_HALF, y - CROP_HALF, x + CROP_HALF, y + CROP_HALF))
        slots.append(np.asarray(crop.resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BILINEAR)))
    pixels = np.array(slots, dtype=np.float32) / 255.0
    # Remove the per-slot mean while retaining contrast as a feature.
    pixels -= pixels.mean(axis=(1, 2), keepdims=True)
    return torch.from_numpy(pixels[:, None])


def load_model():
    model = OccupancyCNN()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    return model.eval(), config
