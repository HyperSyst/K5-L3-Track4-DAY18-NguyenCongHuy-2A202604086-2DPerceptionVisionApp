"""Evaluate the frozen model on hand-checked test labels and save evidence."""

import csv
import hashlib
import json

import numpy as np
import torch

from src.app import predict
from src.data import DATA, ROOT, SLOTS, read_labels
from src.metrics import summarize
from src.model import WEIGHTS, load_model, open_tray

DOCS = ROOT / "docs"


def main():
    torch.set_num_threads(2)
    model, config = load_model()
    weights_hash = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if weights_hash != config["weights_sha256"]:
        raise ValueError("The test config does not match the checkpoint SHA-256.")

    # Use the independently transcribed labels, and verify that all rendered
    # images are covered and the generator labels pass the visual audit.
    audit_path = DOCS / "test-labels.csv"
    audited = read_labels(audit_path)
    generated = read_labels(DATA / "test" / "labels.csv")
    if audited != generated or len({name for name, _, _ in audited}) != len(audited):
        raise ValueError("The rendered test labels and the visually checked labels disagree.")

    sources = np.array([source for _, source, _ in audited])
    labels = np.array([row for _, _, row in audited])
    scores = np.stack([predict(model, open_tray(DATA / "test" / name)) for name, _, _ in audited])
    flags = scores >= config["threshold"]
    summary = {
        "epoch": config["epoch"], "threshold": config["threshold"], "weights_sha256": weights_hash,
        "audited_labels_sha256": hashlib.sha256(audit_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
        "overall": summarize(labels, flags),
        "by_source": {
            name: summarize(labels[sources == name], flags[sources == name]) for name in sorted(set(sources))
        },
    }
    output = json.dumps(summary, indent=2) + "\n"
    (DOCS / "test-metrics.txt").write_text(output, encoding="utf-8")
    with (DOCS / "test-predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image", "source", "actual", "predicted", "abs_error",
                         *[f"true_{slot}" for slot in SLOTS], *[f"pred_{slot}" for slot in SLOTS],
                         *[f"score_{slot}" for slot in SLOTS]))
        for index, (name, source, _) in enumerate(audited):
            actual, predicted = int(labels[index].sum()), int(flags[index].sum())
            writer.writerow((name, source, actual, predicted, abs(actual - predicted), *labels[index],
                             *flags[index].astype(int), *map(float, scores[index])))
    print(output, end="")


if __name__ == "__main__":
    main()
