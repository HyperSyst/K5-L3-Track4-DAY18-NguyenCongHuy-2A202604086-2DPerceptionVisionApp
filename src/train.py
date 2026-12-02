"""Train on synthetic train sources and select epoch and threshold on val only."""

import csv
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import DATA, ROOT, read_labels
from src.metrics import summarize
from src.model import CONFIG, WEIGHTS, OccupancyCNN, open_tray, patches

SEED = 1842
EPOCHS = 8
BATCH = 96
LEARNING_RATE = 0.003
THRESHOLDS = [number / 100 for number in range(20, 81, 5)]


def load_split(split):
    directory = DATA / split
    rows = read_labels(directory / "labels.csv")
    inputs = torch.cat([patches(open_tray(directory / name)) for name, _, _ in rows])
    labels = np.array([label for _, _, label in rows])
    return inputs, labels


def select_threshold(labels, scores, thresholds, default):
    candidates = [(threshold, summarize(labels, scores >= threshold)) for threshold in thresholds]
    return min(candidates, key=lambda pair: (
        pair[1]["mae"], pair[1]["refill_fn"], abs(pair[0] - default), pair[0]
    ))


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    train_x, train_y = load_split("train")
    val_x, val_y = load_split("val")
    train_set = TensorDataset(train_x, torch.tensor(train_y.ravel(), dtype=torch.float32))
    loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model = OccupancyCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    best = None
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with (ROOT / "docs" / "train-log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("epoch", "train_bce", "threshold", "val_mae", "val_exact_count", "val_refill_fn"))
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for images, labels in loader:
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(labels)
            model.eval()
            with torch.inference_mode():
                scores = torch.cat([model(batch).sigmoid() for batch in val_x.split(BATCH)])
            threshold, metrics = select_threshold(val_y, scores.numpy().reshape(val_y.shape), THRESHOLDS, 0.5)
            key = (metrics["mae"], metrics["refill_fn"], epoch)
            if best is None or key < best[0]:
                best = (key, threshold, metrics)
                torch.save(model.state_dict(), WEIGHTS)
            row = (epoch, round(total_loss / len(train_set), 7), threshold,
                   metrics["mae"], metrics["exact_count"], metrics["refill_fn"])
            writer.writerow(row)
            print(f"Epoch {epoch}: train BCE {row[1]:.4f}, val MAE {row[3]:.4f}, threshold {threshold:.2f}")

    (_, _, epoch), threshold, metrics = best
    config = {
        "epoch": epoch, "threshold": threshold, "seed": SEED,
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
    }
    CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # A non-learned contrast rule, calibrated on the same validation images.
    contrast = val_x.numpy().std(axis=(1, 2, 3)).reshape(val_y.shape)
    baseline_threshold, baseline_metrics = select_threshold(
        val_y, contrast, [number / 1000 for number in range(5, 201, 5)], 0.05
    )
    summary = {
        "device": "CPU", "torch": str(torch.__version__), "seconds": round(time.perf_counter() - started, 2),
        "train_images": len(train_y), "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": EPOCHS, "learning_rate": LEARNING_RATE, "batch_size": BATCH,
        "selected": {**config, **metrics},
        "contrast_baseline_val": {"threshold": baseline_threshold, **baseline_metrics},
    }
    (ROOT / "docs" / "val-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Selected epoch {epoch}, threshold {threshold:.2f}; saved {WEIGHTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
