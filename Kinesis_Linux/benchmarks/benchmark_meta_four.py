"""Four-posture live Meta Neural Band benchmark on Raspberry Pi 5."""

import argparse
import csv
import json
from pathlib import Path
import random
import platform
import sys
import sklearn
import tempfile
from time import perf_counter, sleep, monotonic

import numpy as np
from sklearn.metrics import confusion_matrix

KINESIS_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(KINESIS_DIR))
from meta_benchmark_models import MODELS, FEATURES, fit_model, extract_window

from train_wrist_rf import Stream, capture, SAMPLE_RATE, WINDOW, HOP, CHANNELS, BATCH_SIZE, MIN_BATCHES
PROMPTS = {
    "rest_1": "Hold your forearm and hand up against gravity with your wrist neutral and fingers relaxed.",
    "rest_2": "Let your arm hang at your side with your hand relaxed and wrist neutral.",
    "wrist_extension": "Bend your wrist toward the back of your hand and hold.",
    "wrist_flexion": "Bend your wrist toward your palm and hold.",
}
LABELS = tuple(PROMPTS)
CAPTURE = 1.0
SEED = 42


def fit(trials, model_name="rf"):
    return fit_model(trials, model_name, SEED)


def score_trial(model, label, rows, capture_s, started, unit, *, feature_s=None):
    if feature_s is None:
        feature_s = perf_counter() - started
    started = perf_counter()
    prediction = ""
    if len(rows):
        prediction = str(model.classes_[model.predict_proba(rows).mean(axis=0).argmax()])
    prediction_s = perf_counter() - started if len(rows) else 0.0
    processing_s = feature_s + prediction_s
    return dict(unit=unit, actual=label, predicted=prediction or "no_decision",
                correct=int(prediction == label), windows=len(rows), capture_s=capture_s,
                test_feature_s=feature_s, prediction_s=prediction_s, classification_s=capture_s + processing_s)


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


def live(args, out, timing, results):
    generator = random.Random(args.seed)
    capture_log = []
    if not args.kinesis.is_file():
        raise FileNotFoundError(args.kinesis)
    command = [str(args.kinesis.resolve()), "listen", "--address", args.address, "--raw-emg"]

    def acquire(stream, label, phase, index, model=None):
        print(f"\n{phase} {index}: {PROMPTS[label]}", flush=True)
        input("Start in neutral. Press Enter when ready... ")
        print("Get into position now.", flush=True)
        sleep(args.settle)
        start = perf_counter()
        samples, sequences, received = capture(stream, CAPTURE)
        capture_s = perf_counter() - start
        start = perf_counter()
        rows = feature_matrix(samples, sequences)
        feature_s = perf_counter() - start
        filename = f"{phase.lower()}_{index:02}.npz"
        if model is not None:
            row = score_trial(model, label, rows, capture_s, None, "live", feature_s=feature_s)
            row.update(trial=index, raw_file=filename)
            results.append(row)
            write_csv(out / "test_trials.csv", results)
        np.savez_compressed(out / filename, label=label, samples=samples,
                            sequences=sequences, received_seconds=received, sample_rate=SAMPLE_RATE)
        missing = int(sequences[-1] - sequences[0] + 1 - len(sequences)) if len(sequences) else 0
        capture_log.append(dict(phase=phase, index=index, label=label, capture_s=capture_s,
                                feature_s=feature_s, samples=len(samples), batches=len(sequences),
                                missing_batches_inside_capture=missing, windows=len(rows), file=filename))
        write_csv(out / "live_captures.csv", capture_log)
        return rows, capture_s, feature_s

    with Stream(command) as stream:
        input("Wear the band and press Enter when ready. Use this test with the motor disconnected. ")
        if stream.next_batch(monotonic() + 75) is None:
            raise RuntimeError("No decoded EMG from the band.")
        train_order = list(LABELS) * 4
        generator.shuffle(train_order)
        train, capture_total, feature_total = [], 0.0, 0.0
        calibration_start = perf_counter()
        for index, label in enumerate(train_order, 1):
            rows, elapsed, feature_s = acquire(stream, label, "Train", index)
            feature_total += feature_s
            capture_total += elapsed
            if len(rows):
                train.append((label, rows))
        if len(train) != len(train_order):
            raise RuntimeError("One or more calibration trials had no usable windows. Raw trials were saved.")
        start = perf_counter()
        model = fit(train)
        fit_s = perf_counter() - start
        timing.append(dict(unit="live", training_trials=len(train), capture_s=capture_total,
                           feature_s=feature_total, fit_s=fit_s, training_s=capture_total + feature_total,
                           ready_s=perf_counter() - calibration_start))

        write_csv(out / "training_times.csv", timing)
        test_order = list(LABELS) * args.test_reps
        generator.shuffle(test_order)
        input("Training complete. Press Enter to start the separate test trials. ")
        for index, label in enumerate(test_order, 1):
            acquire(stream, label, "Test", index, model=model)
            row = results[-1]
            print(f"Predicted {row['predicted']} in {row['classification_s']:.3f} s", flush=True)


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(out, timing, results, skipped, mode, labels=LABELS):
    write_csv(out / "training_times.csv", timing)
    write_csv(out / "test_trials.csv", results)
    if not results:
        return
    units = sorted({r["unit"] for r in results})
    by_unit = []
    for unit in units:
        trials = [r for r in results if r["unit"] == unit]
        correct = sum(r["correct"] for r in trials)
        by_unit.append(dict(unit=unit, correct=correct, trials=len(trials), accuracy=correct / len(trials)))
    write_csv(out / "accuracy_by_session.csv", by_unit)
    grouped = []
    for unit in [*units, "pooled"]:
        selected = results if unit == "pooled" else [r for r in results if r["unit"] == unit]
        for label in (*labels, "overall"):
            trials = selected if label == "overall" else [r for r in selected if r["actual"] == label]
            if trials:
                correct = sum(r["correct"] for r in trials)
                grouped.append(dict(unit=unit, gesture=label, correct=correct,
                                    trials=len(trials), accuracy=correct / len(trials)))
    write_csv(out / "accuracy_by_gesture.csv", grouped)
    classes = (*labels, "no_decision")
    matrix = confusion_matrix([r["actual"] for r in results], [r["predicted"] for r in results], labels=classes)
    write_csv(out / "confusion_matrix.csv", [
        {"actual": label, **dict(zip(classes, row.tolist()))}
        for label, row in zip(labels, matrix)
    ])
    accuracy = sum(r["correct"] for r in results) / len(results)
    latencies = [r["classification_s"] for r in results]
    max_training = max(r["training_s"] for r in timing)
    report = dict(mode=mode, sessions=len(units), trials=len(results),
                  correct=sum(r["correct"] for r in results), accuracy=accuracy,
                  mean_session_accuracy=float(np.mean([r["accuracy"] for r in by_unit])),
                  sessions_over_80pct=sum(r["accuracy"] > .8 for r in by_unit),
                  max_training_s=max_training, max_ready_s=max(r["ready_s"] for r in timing),
                  classification_median_s=float(np.median(latencies)),
                  classification_p95_s=float(np.percentile(latencies, 95)),
                  classification_max_s=max(latencies), labels=classes,
                  confusion_matrix=matrix[:len(labels)].tolist(), skipped_sessions=skipped,
                  thresholds_met=dict(accuracy=accuracy > .8, training=max_training < 30,
                                      classification=max(latencies) < 2))
    stage_rows = []
    for name, values in (
        ("training_collection", [r["capture_s"] for r in timing]),
        ("training_feature_extraction", [r["feature_s"] for r in timing]),
        ("model_fit", [r["fit_s"] for r in timing]),
        ("training_collection_plus_features", [r["training_s"] for r in timing]),
        ("calibration_ready", [r["ready_s"] for r in timing]),
        ("test_collection", [r["capture_s"] for r in results]),
        ("test_feature_extraction", [r["test_feature_s"] for r in results]),
        ("prediction", [r["prediction_s"] for r in results if r["predicted"] != "no_decision"]),
        ("capture_to_prediction", latencies),
    ):
        if values:
            stage_rows.append(dict(stage=name, count=len(values), median_s=float(np.median(values)),
                                   p95_s=float(np.percentile(values, 95)), max_s=max(values)))
    write_csv(out / "timing_summary.csv", stage_rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def replay(folder, timing, results, model_name, feature_set):
    with (folder / "live_captures.csv").open() as handle:
        captures = list(csv.DictReader(handle))
    train = []
    collection = extraction = 0.0
    model = None
    for capture in captures:
        with np.load(folder / capture["file"]) as data:
            samples, sequences = data["samples"], data["sequences"]
        elapsed = float(capture["capture_s"])
        start = perf_counter()
        rows = feature_matrix(samples, sequences, feature_set)
        feature_s = perf_counter() - start
        if capture["phase"] == "Train":
            if model is not None or not len(rows):
                raise ValueError("Invalid training capture in replay")
            train.append((capture["label"], rows))
            collection += elapsed
            extraction += feature_s
            continue
        if capture["phase"] != "Test":
            raise ValueError("Unknown capture phase")
        if model is None:
            if {label for label, _ in train} != set(LABELS):
                raise ValueError("Missing training gesture")
            start = perf_counter()
            model = fit(train, model_name)
            fit_s = perf_counter() - start
            timing.append(dict(unit="live", training_trials=len(train), capture_s=collection,
                               feature_s=extraction, fit_s=fit_s, training_s=collection + extraction,
                               ready_s=collection + extraction + fit_s))
        row = score_trial(model, capture["label"], rows, elapsed, None, "live", feature_s=feature_s)
        row.update(trial=int(capture["index"]), raw_file=capture["file"])
        results.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--kinesis", type=Path, default=KINESIS_DIR / ".venv/bin/kinesis-linux")
    parser.add_argument("--out", type=Path, default=Path.home() / "wrist_emg_runs")
    parser.add_argument("--settle", type=float, default=1)
    parser.add_argument("--test-reps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.test_reps < 1 or not np.isfinite(args.settle) or args.settle < 0:
        parser.error("Choose positive test repetitions and finite nonnegative settle time.")
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="objective-meta-four-", dir=args.out))
    print(f"Writing results to {out}", flush=True)
    metadata = dict(labels=LABELS, prompts=PROMPTS, order_seed=args.seed, train_reps_per_class=4,
                    test_reps_per_class=args.test_reps, settle_s=args.settle, capture_s=CAPTURE,
                    models=MODELS, features=list(FEATURES), status="started", platform=platform.platform(),
                    sklearn=sklearn.__version__, numpy=np.__version__)
    path = out / "run_metadata.json"
    path.write_text(json.dumps(metadata, indent=2))
    timing, results = [], []
    live(args, out, timing, results)
    summarize(out, timing, results, [], "live")
    comparison = []
    for model in MODELS:
        for features in FEATURES:
            folder = out / f"{model}_{features}"
            folder.mkdir()
            timing, results = [], []
            replay(out, timing, results, model, features)
            summarize(folder, timing, results, [], "replay")
            report = json.loads((folder / "summary.json").read_text())
            row = dict(model=model, features=features, split="replay")
            for key in ("correct", "trials", "accuracy", "max_training_s", "classification_max_s"):
                row[key] = report[key]
            with (folder / "timing_summary.csv").open() as handle:
                for stage in csv.DictReader(handle):
                    row[stage["stage"] + "_median_s"] = stage["median_s"]
            comparison.append(row)
            write_csv(out / "model_feature_comparison.csv", comparison)
    metadata["status"] = "complete"
    path.write_text(json.dumps(metadata, indent=2))
    print(f"Results: {out}")

if __name__ == "__main__":
    main()
