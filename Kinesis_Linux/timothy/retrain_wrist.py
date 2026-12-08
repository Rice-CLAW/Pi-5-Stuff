#!/usr/bin/env python3
"""Train a new wrist classifier from a saved recording run."""

import argparse
import tempfile
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Folder containing the original .npz trials")
    parser.add_argument("--model", required=True, choices=("rf", "lda", "cnn", "svm"))
    parser.add_argument("--features", required=True, choices=("base", "hudgins", "tdar"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run = args.run.expanduser().resolve()
    files = sorted(run.glob("*.npz"))
    if not files:
        parser.error(f"No .npz trial recordings found in {run}")

    recordings = []
    required = {"label", "repetition", "split", "samples", "sequences", "sample_rate"}
    for path in files:
        with np.load(path, allow_pickle=False) as trial:
            missing = required.difference(trial.files)
            if missing:
                parser.error(f"{path.name} is missing {', '.join(sorted(missing))}")

            label = str(trial["label"].item())
            repetition = int(trial["repetition"].item())
            split = str(trial["split"].item())
            if split not in ("train", "test"):
                parser.error(f"{path.name} has an invalid split: {split!r}")

            recordings.append(
                (path, label, repetition, split, int(trial["sample_rate"].item()))
            )

    labels = {label for _, label, _, _, _ in recordings}
    if labels == {"rest_1", "rest_2", "wrist_extension", "wrist_flexion"}:
        import train_wrist_timothy as trainer
    elif labels == {"rest", "wrist_extension", "wrist_flexion"}:
        import train_wrist_rf as trainer
    else:
        parser.error(f"Unrecognized set of wrist labels: {sorted(labels)}")

    repetitions = []
    seen = set()
    for path, label, repetition, split, rate in recordings:
        key = (label, repetition)
        if key in seen:
            parser.error(f"Duplicate trial for {label}, repetition {repetition}")
        seen.add(key)

        if rate != trainer.SAMPLE_RATE:
            parser.error(f"{path.name} has sample rate {rate}, expected {trainer.SAMPLE_RATE}")

        with np.load(path, allow_pickle=False) as trial:
            rows = trainer.feature_matrix(trial["samples"], trial["sequences"], args.features)

        if not len(rows):
            parser.error(f"{path.name} produced no usable windows for {args.features}")
        repetitions.append((label, repetition, split, rows))

    for split in ("train", "test"):
        present = {label for label, _, part, _ in repetitions if part == split}
        if present != labels:
            parser.error(f"The {split} split is missing: {', '.join(sorted(labels - present))}")

    output = Path(
        tempfile.mkdtemp(
            prefix=f"{run.name}-retrain-{args.model}-{args.features}-",
            dir=run.parent,
        )
    )
    print(f"Source recordings: {run}", flush=True)
    print(f"Saving model and report to: {output}", flush=True)
    trainer.fit(repetitions, output, args.seed, args.model, args.features)


if __name__ == "__main__":
    main()
