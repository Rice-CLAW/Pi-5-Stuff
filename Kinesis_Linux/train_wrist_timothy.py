#!/usr/bin/env python3
"""Record four consecutive trials per Timothy posture and train a wrist classifier."""
import argparse
import json
from pathlib import Path
import re
import tempfile
import time
import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from timothy_models import MODELS, FEATURES, fit_model, extract_window
from train_wrist_rf import Stream, capture, BATCH_SIZE, CHANNELS, WINDOW, HOP, MIN_BATCHES, SAMPLE_RATE

LABELS = ("rest_1", "rest_2", "wrist_extension", "wrist_flexion")
PROMPTS = {
    "rest_1": "Hold your forearm and hand up against gravity. Keep your wrist neutral and fingers relaxed.",
    "rest_2": "Rest your arm at your side. Keep your hand relaxed.",
    "wrist_extension": "Bend your wrist toward the back of your hand and hold gently.",
    "wrist_flexion": "Bend your wrist toward your palm and hold gently.",
}
TOTAL_REPS = 4
TRAIN_REPS = 3

def window_features(window, sequences, features="base"):
    adjacent = np.ones(len(window) - 1, dtype=bool)
    adjacent[BATCH_SIZE - 1::BATCH_SIZE] = np.diff(sequences) == 1
    return extract_window(window, features, 1.0, adjacent, WINDOW)


def feature_matrix(samples, sequences, features="base"):
    if not len(sequences):
        return np.empty((0, CHANNELS * len(FEATURES[features])))
    window_batches = WINDOW // BATCH_SIZE
    hop_batches = HOP // BATCH_SIZE
    rows = []
    # Anchor each window to a range of device sequence numbers, not host arrival
    # time or the count of received batches. Missing batches stay missing.
    first = sequences[0]
    for bucket in np.unique((sequences - first) // hop_batches):
        start = first + bucket * hop_batches
        end = start + window_batches
        if end - 1 > sequences[-1]:
            break
        left, right = np.searchsorted(sequences, (start, end))
        if right - left >= MIN_BATCHES:
            rows.append(window_features(
                samples[left * BATCH_SIZE:right * BATCH_SIZE], sequences[left:right], features,
            ))
    return np.asarray(rows).reshape(-1, CHANNELS * len(FEATURES[features]))


def collect(args, directory):
    repetitions = []
    command = [str(args.kinesis.resolve()), "listen", "--address", args.address, "--raw-emg"]
    print(f"Saving to {directory}")
    print("Keep the band in the same position. Return to neutral between repetitions.")
    with Stream(command) as stream:
        print("Waiting for the first decoded EMG batch...", flush=True)
        if stream.next_batch(time.monotonic() + 75) is None:
            raise RuntimeError("No decoded EMG arrived in 75 seconds. Check the band connection.")
        for label in LABELS:
            for repetition in range(1, TOTAL_REPS + 1):
                split = "train" if repetition <= TRAIN_REPS else "test"
                while True:
                    print(f"\n{label.replace('_', ' ').upper()} — repetition {repetition}/{TOTAL_REPS} ({split})")
                    print(PROMPTS[label])
                    input("Start in neutral. Press Enter when ready... ")
                    print("Get into position now.", flush=True)
                    time.sleep(args.settle)
                    samples, sequences, times = capture(stream, args.seconds)
                    features = feature_matrix(samples, sequences, args.features)
                    received = len(sequences)
                    missing = int(sequences[-1] - sequences[0] + 1 - received) if received else 0
                    print(f"Received {received} batches, {missing} missing within the capture, "
                          f"{len(features)} usable windows.")
                    if len(features):
                        break
                    print("No 250 ms window had at least 24 of its 32 batches. "
                          "This repetition will be retried.")
                path = directory / f"{label}_{repetition:02d}_{split}.npz"
                np.savez_compressed(
                    path, samples=samples, sequences=sequences, received_seconds=times,
                    label=label, repetition=repetition, split=split, sample_rate=SAMPLE_RATE,
                )
                print(f"Saved {len(samples)} samples per channel and {len(features)} usable windows.")
                if len(samples) < args.seconds * SAMPLE_RATE * 0.8:
                    print("Fewer samples arrived than expected. Check the Bluetooth link if this repeats.")
                repetitions.append((label, repetition, split, features))
    return repetitions


def fit(repetitions, directory, seed, model_name="rf", features="base"):
    train = [(label, rows) for label, _, split, rows in repetitions if split == "train"]
    test = [(label, rep, rows) for label, rep, split, rows in repetitions if split == "test"]
    model = fit_model(train, model_name, seed, jobs=2)

    true_windows, predicted_windows, trials = [], [], []
    print("\nHeld-out repetitions")
    for label, repetition, rows in test:
        probabilities = model.predict_proba(rows)
        window_predictions = model.classes_[probabilities.argmax(axis=1)]
        prediction = str(model.classes_[probabilities.mean(axis=0).argmax()])
        true_windows.extend([label] * len(rows))
        predicted_windows.extend(window_predictions.tolist())
        trials.append(dict(label=label, repetition=repetition, predicted=prediction, windows=len(rows)))
        print(f"  {label} #{repetition} → {prediction}")

    trial_true = [trial["label"] for trial in trials]
    trial_predicted = [trial["predicted"] for trial in trials]
    report = {
        "labels": LABELS, "model_name": model_name, "feature_set": features,
        "train_repetitions": len(train),
        "test_repetitions": len(test),
        "train_windows": sum(len(rows) for _, rows in train),
        "test_windows": len(true_windows),
        "window_accuracy": accuracy_score(true_windows, predicted_windows),
        "window_balanced_accuracy": balanced_accuracy_score(true_windows, predicted_windows),
        "repetition_accuracy": accuracy_score(trial_true, trial_predicted),
        "window_confusion_matrix": confusion_matrix(true_windows, predicted_windows, labels=LABELS).tolist(),
        "repetition_confusion_matrix": confusion_matrix(trial_true, trial_predicted, labels=LABELS).tolist(),
        "held_out_repetitions": trials,
    }
    joblib.dump({
        "model_name": model_name, "feature_set": features, "model": model, "labels": LABELS, "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS, "window_samples": WINDOW, "hop_samples": HOP,
        "min_batches_per_window": MIN_BATCHES, "batch_samples": BATCH_SIZE,
        "feature_names_per_channel": FEATURES[features],
        "preprocessing": "subtract per-channel observed mean; waveform length uses adjacent sample pairs only",
        "scikit_learn_version": sklearn.__version__,
    }, directory / ("wrist_rf.joblib" if model_name == "rf" else "wrist_model.joblib"))
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    correct = sum(t["label"] == t["predicted"] for t in trials)
    print(f"\nHeld-out repetition accuracy: {correct}/{len(trials)}")
    print(f"Held-out window accuracy: {report['window_accuracy']:.1%}")
    print(f"Model and report saved in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True, help="band's bonded Bluetooth MAC")
    parser.add_argument("--kinesis", type=Path, default=Path(".venv/bin/kinesis-linux"))
    parser.add_argument("--output", type=Path, default=Path.home() / "timothy_emg_data",
                        help="directory in which to create a new private recording folder")
    parser.add_argument("--seconds", type=float, default=3, help="seconds recorded per repetition")
    parser.add_argument("--settle", type=float, default=1.5, help="seconds to get into position")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=MODELS, default="rf")
    parser.add_argument("--features", choices=FEATURES, default="base")
    args = parser.parse_args()
    if not re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", args.address):
        parser.error("--address must be a Bluetooth MAC such as AA:BB:CC:DD:EE:FF")
    if not np.isfinite(args.seconds) or args.seconds < 1:
        parser.error("--seconds must be at least 1")
    if not np.isfinite(args.settle) or args.settle < 0:
        parser.error("--settle must be nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if not args.kinesis.is_file():
        parser.error(f"Kinesis executable not found: {args.kinesis}")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"wrist-{args.model}-timothy-{args.features}-", dir=args.output))
    try:
        fit(collect(args, directory), directory, args.seed, args.model, args.features)
    except (KeyboardInterrupt, EOFError):
        print(f"\nStopped. Completed recordings are in {directory}.")
        raise SystemExit(130) from None
    except (OSError, RuntimeError) as error:
        raise SystemExit(f"{error}\nCompleted recordings are in {directory}.") from None


if __name__ == "__main__":
    main()
