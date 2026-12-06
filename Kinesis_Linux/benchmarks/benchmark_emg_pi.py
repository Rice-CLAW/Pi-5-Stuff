"""Measure three-class EMG accuracy and timing on UCI Myo or live Meta data."""

import argparse
import csv
import io
import json
from pathlib import Path
import random
import platform
import sys
import sklearn
import tempfile
from time import perf_counter, sleep, monotonic
from zipfile import ZipFile

import numpy as np
from functools import partial
from shutil import copyfile
from sklearn.metrics import confusion_matrix

KINESIS_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(KINESIS_DIR))
from wrist_models import MODELS, FEATURES, fit_model, extract_window

LABELS = ("rest", "wrist_flexion", "wrist_extension")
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


def uci_trials(archive, name):
    with archive.open(name) as handle:
        lines = io.TextIOWrapper(handle)
        next(lines)
        # Preserve a boundary when a damaged row interrupts a labeled bout.
        data = np.loadtxt(
            line if len(line.split()) == 10 else "0 0 0 0 0 0 0 0 0 0"
            for line in lines
        )
    changes = np.flatnonzero(np.diff(data[:, -1])) + 1
    for segment in np.split(data, changes):
        code = int(segment[0, -1])
        if code in (1, 3, 4):
            yield {1: LABELS[0], 3: LABELS[1], 4: LABELS[2]}[code], segment


def uci_features(segment, feature_set="base"):
    # Use timestamps to delimit one second from the labeled bout onset.
    timestamps = segment[:, 0] - segment[0, 0]
    rows = []
    if timestamps[-1] < 990:
        return rows
    for start in range(0, 751, 125):
        left, right = np.searchsorted(timestamps, [start, start + 250])
        values = segment[left:right, 1:9]
        if len(values) < (2 if feature_set == "base" else 5):
            continue
        rows.append(extract_window(values, feature_set, 1e-5))
    return rows


def offline(path, timing, results, model_name="rf", feature_set="base"):
    with ZipFile(path) as archive:
        groups = {}
        for name in sorted(archive.namelist()):
            entry = Path(name)
            parts = entry.stem.split("_")
            if entry.suffix == ".txt" and entry.parent.name.isdigit() and "_raw_data_" in name:
                groups.setdefault((entry.parent.name, parts[-1]), []).append(name)
        if not groups:
            raise ValueError("Expected original UCI subject folders and raw_data text files.")
        skipped = []
        for (subject, date), files in sorted(groups.items()):
            unit = f"{subject}/{date}"
            if len(files) != 2:
                skipped.append(unit)
                continue
            train_raw = list(uci_trials(archive, files[0]))
            test_raw = list(uci_trials(archive, files[1]))
            start = perf_counter()
            train = [(label, rows) for label, segment in train_raw if (rows := uci_features(segment, feature_set))]
            feature_s = perf_counter() - start
            if {label for label, _ in train} != set(LABELS) or {label for label, _ in test_raw} != set(LABELS):
                skipped.append(unit)
                continue
            start = perf_counter()
            model = fit(train, model_name)
            fit_s = perf_counter() - start
            capture_s = len(train_raw) * CAPTURE
            timing.append(dict(unit=unit, training_trials=len(train_raw),
                               capture_s=capture_s, feature_s=feature_s, fit_s=fit_s,
                               training_s=capture_s + feature_s,
                               ready_s=capture_s + feature_s + fit_s))
            for trial, (label, segment) in enumerate(test_raw, 1):
                start = perf_counter()
                rows = uci_features(segment, feature_set)
                row = score_trial(model, label, rows, CAPTURE, start, unit)
                row["trial"] = trial
                results.append(row)
        return skipped


def live(args, out, timing, results):
    sys.path.insert(0, str(KINESIS_DIR))
    from train_wrist_rf import LABELS as live_labels, PROMPTS, Stream, capture, feature_matrix, SAMPLE_RATE

    if tuple(live_labels) != LABELS:
        raise ValueError("The existing trainer must use the same three gesture labels.")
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
                  confusion_matrix=matrix[:3].tolist(), skipped_sessions=skipped,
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
    from train_wrist_rf import feature_matrix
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


def matrix(args, out):
    comparison = []
    for model_name in MODELS:
        for feature_set in FEATURES:
            folder = out / f"{model_name}_{feature_set}"
            folder.mkdir()
            timing, results = [], []
            if args.mode == "mused":
                from benchmark_mused_pi import run
                run(args.mused_zip, folder, partial(fit, model_name=model_name),
                    score_trial, summarize, feature_set)
            else:
                skipped = []
                if args.mode == "offline":
                    skipped = offline(args.uci_zip, timing, results, model_name, feature_set)
                else:
                    source = args.recording if args.mode == "replay" else out
                    replay(source, timing, results, model_name, feature_set)
                if not results:
                    raise ValueError("No eligible test trials")
                summarize(folder, timing, results, skipped, args.mode)
            for path in sorted(folder.rglob("summary.json")):
                if args.mode in ("offline", "mused") and (model_name, feature_set) == ("rf", "base"):
                    legacy = out / path.parent.relative_to(folder)
                    legacy.mkdir(exist_ok=True)
                    for report in [path, *path.parent.glob("*.csv")]:
                        copyfile(report, legacy / report.name)
                summary = json.loads(path.read_text())
                row = dict(model=model_name, features=feature_set, split=summary["mode"])
                for key in ("correct", "trials", "accuracy", "max_training_s", "classification_max_s"):
                    row[key] = summary[key]
                with (path.parent / "timing_summary.csv").open() as handle:
                    for stage in csv.DictReader(handle):
                        row[stage["stage"] + "_median_s"] = stage["median_s"]
                comparison.append(row)
            write_csv(out / "model_feature_comparison.csv", comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path.home() / "wrist_emg_runs")
    sub = parser.add_subparsers(dest="mode", required=True)
    local = sub.add_parser("offline")
    local.add_argument("uci_zip", type=Path)
    mused = sub.add_parser("mused")
    mused.add_argument("mused_zip", type=Path)
    band = sub.add_parser("live")
    band.add_argument("--address", required=True)
    band.add_argument("--kinesis", type=Path, default=KINESIS_DIR / ".venv/bin/kinesis-linux")
    band.add_argument("--settle", type=float, default=1)
    band.add_argument("--seed", type=int, default=SEED)
    band.add_argument("--test-reps", type=int, default=10)
    saved = sub.add_parser("replay")
    saved.add_argument("recording", type=Path)
    args = parser.parse_args()
    if args.mode == "live" and (args.test_reps <= 0 or not np.isfinite(args.settle) or args.settle < 0):
        parser.error("Use positive test repetitions and a finite, nonnegative settle time.")
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"objective-{args.mode}-", dir=args.out))
    print(f"Writing results to {out}", flush=True)
    pi_model = Path("/proc/device-tree/model")
    metadata = dict(mode=args.mode, python=sys.version.split()[0], sklearn=sklearn.__version__,
                    platform=platform.platform(), board=pi_model.read_bytes().rstrip(b"\0").decode()
                    if pi_model.is_file() else None,
                    capture_basis="measured wall time" if args.mode == "live" else "reconstructed offline",
                    status="started", numpy=np.__version__, labels=LABELS, rf_seed=SEED,
                    capture_seconds_per_trial=CAPTURE)
    if args.mode == "live":
        metadata.update(train_reps_per_gesture=4, test_reps_per_gesture=args.test_reps,
                        order_seed=args.seed, settling_s=args.settle)
    elif args.mode == "mused":
        from benchmark_mused_pi import CODES
        metadata.update(labels=list(CODES), label_basis="numeric workbook IDs",
                        assumed_sample_rate_hz=200)
    if args.mode == "replay":
        metadata["capture_basis"] = "recorded collection and newly measured processing"
    metadata["models"] = MODELS
    metadata["feature_sets"] = list(FEATURES)
    metadata_path = out / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    if args.mode == "live":
        timing, results = [], []
        live(args, out, timing, results)
        summarize(out, timing, results, [], "live")
    matrix(args, out)
    metadata["status"] = "complete"
    metadata_path.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
