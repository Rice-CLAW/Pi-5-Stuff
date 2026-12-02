"""Replay the same three MUSED-I splits used in the slide benchmarks."""
from io import BytesIO
from itertools import groupby
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

GESTURES = {0: "wrist_flexion", 1: "wrist_extension", 5: "rest"}
RATE = 200  # Nominal assumption. No timestamps in these workbooks.


def load_blocks(archive, suffix):
    name = next(name for name in archive.namelist() if name.endswith(suffix))
    workbook = load_workbook(BytesIO(archive.read(name)), read_only=True, data_only=True)
    try:
        rows = iter(workbook.active.values)
        names, headers = next(rows), next(rows)
        data = list(rows)
    finally:
        workbook.close()
    units = {}
    for end, header in enumerate(headers):
        if header != "Labels":
            continue
        blocks = {}
        for code, group in groupby(data, key=lambda row: row[end]):
            if code in GESTURES:
                if code in blocks:
                    raise ValueError(f"Multiple contiguous blocks for {names[end - 8]} code {code}")
                blocks[code] = np.array([row[end - 8:end] for row in group], dtype=float)
        if set(blocks) != set(GESTURES) or any(
            len(block) < 10 * RATE or not np.isfinite(block[:10 * RATE]).all()
            for block in blocks.values()
        ):
            raise ValueError(f"Incomplete three-class recording: {names[end - 8]}")
        units[str(names[end - 8])] = blocks
    return units


def features(values):
    rows = []
    for start in range(0, RATE - 50 + 1, 25):
        window = values[start:start + 50]
        center = window - window.mean(axis=0)
        rows.append(np.column_stack((
            np.abs(center).mean(axis=0),
            np.sqrt(np.square(center).mean(axis=0)),
            np.abs(np.diff(center, axis=0)).sum(axis=0),
        )).ravel())
    return rows


def segments(blocks, first, stop):
    return [(GESTURES[code], values[i * RATE:(i + 1) * RATE])
            for code, values in blocks.items() for i in range(first, stop)]


def run(path, out, fit, score_trial, summarize):
    with ZipFile(path) as archive:
        healthy = load_blocks(archive, "Healthy Subjects Data/6_DOF.xlsx")
        stroke = load_blocks(archive, "patient_1/6_DOF.xlsx")
    if len(healthy) != 10 or len(stroke) != 5:
        raise ValueError("Expected ten healthy participants and five Participant 1 days.")

    for name, units in (
        ("healthy_within_recording", healthy),
        ("post_stroke_same_day", stroke),
        ("post_stroke_cross_day", stroke),
    ):
        report_dir = out / name
        report_dir.mkdir()
        timing, results = [], []
        for unit, blocks in units.items():
            if name == "post_stroke_cross_day":
                training = [segment for day, other in units.items() if day != unit
                            for segment in segments(other, 0, 1)]
            else:
                training = segments(blocks, 0, 4)
            start = perf_counter()
            rows = [(label, features(values)) for label, values in training]
            feature_s = perf_counter() - start
            start = perf_counter()
            model = fit(rows)
            fit_s = perf_counter() - start
            capture_s = float(len(training))
            timing.append(dict(unit=unit, training_trials=len(training), capture_s=capture_s,
                               feature_s=feature_s, fit_s=fit_s, training_s=capture_s + feature_s,
                               ready_s=capture_s + feature_s + fit_s))
            for trial, (label, values) in enumerate(segments(blocks, 6, 10), 1):
                start = perf_counter()
                row = score_trial(model, label, features(values), 1.0, start, unit)
                row["trial"] = trial
                results.append(row)
        summarize(report_dir, timing, results, [], name)
