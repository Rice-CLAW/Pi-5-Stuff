#!/usr/bin/env python3
"""Show live wrist predictions from a model saved by train_wrist_rf.py."""
import argparse
from collections import deque
from pathlib import Path
import re
import sys
import time

from timothy_models import FEATURES, MODELS
import joblib
import numpy as np

from train_wrist_timothy import (
    BATCH_SIZE, CHANNELS, HOP, LABELS, MIN_BATCHES,
    SAMPLE_RATE, WINDOW, Stream, window_features,
)

MAX_SAMPLE_AGE = 0.5
WINDOW_BATCHES = WINDOW // BATCH_SIZE
HOP_BATCHES = HOP // BATCH_SIZE


def load_model(path):
    if path.is_dir():
        candidates = [path / n for n in ("wrist_rf.joblib", "wrist_model.joblib") if (path / n).is_file()]
        if len(candidates) != 1:
            raise ValueError(f"Expected one wrist model in {path}")
        path = candidates[0]
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("Invalid wrist model bundle")
    features = artifact.get("feature_set", "base")
    name = artifact.get("model_name", "rf")
    if features not in FEATURES or name not in MODELS:
        raise ValueError("Unknown wrist model or feature set")
    expected = {
        "sample_rate": SAMPLE_RATE, "channels": CHANNELS,
        "window_samples": WINDOW, "hop_samples": HOP,
        "min_batches_per_window": MIN_BATCHES, "batch_samples": BATCH_SIZE,
        "feature_names_per_channel": FEATURES[features],
    }
    if not isinstance(artifact, dict) or any(artifact.get(k) != v for k, v in expected.items()):
        raise ValueError("Model metadata does not match this version of train_wrist_rf.py.")
    model = artifact["model"]
    if set(model.classes_) != set(LABELS) or model.n_features_in_ != CHANNELS * len(FEATURES[features]):
        raise ValueError("Expected an eight-channel model for both rests, wrist extension, and wrist flexion.")
    # Single-window inference does not benefit from dispatching a second job.
    if name == "rf":
        model.n_jobs = 1
    model.wrist_features = features
    print(f"Using {name} with {features} features")
    return model, path


class RollingWindows:
    def __init__(self, features="base"):
        self.features = features
        self.batches = deque()
        self.next_end = None

    def reset(self):
        self.batches.clear()
        self.next_end = None

    def push(self, sequence, samples):
        if self.batches and sequence <= self.batches[-1][0]:
            return None
        if self.next_end is None:
            self.next_end = sequence + WINDOW_BATCHES - 1
        self.batches.append((sequence, samples))
        if sequence < self.next_end:
            return None

        # If packets went missing, advance to the newest window that has ended.
        end = self.next_end + (sequence - self.next_end) // HOP_BATCHES * HOP_BATCHES
        self.next_end = end + HOP_BATCHES
        start = end - WINDOW_BATCHES + 1
        while self.batches[0][0] < start:
            self.batches.popleft()
        observed = [(seq, block) for seq, block in self.batches if seq <= end]
        if len(observed) < MIN_BATCHES:
            return None, len(observed)

        sequences = np.asarray([seq for seq, _ in observed])
        samples = np.concatenate([block for _, block in observed], axis=0)
        return window_features(samples, sequences, self.features), len(observed)



def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--address", required=True)
    parser.add_argument("--model", type=Path, required=True, help="saved run directory or joblib file")
    parser.add_argument("--kinesis", type=Path, default=Path(".venv/bin/kinesis-linux"))
    return parser

def inputs(parser, args):
    if not re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", args.address):
        parser.error("Invalid band Bluetooth address")
    if not args.kinesis.is_file():
        parser.error(f"Executable missing: {args.kinesis}")
    return load_model(args.model.expanduser())[0], [str(args.kinesis.resolve()), "listen",
                                                  "--address", args.address, "--raw-emg"]

def predictions(model, command, stopped):
    windows = RollingWindows(model.wrist_features)
    last = 0.
    with Stream(command) as stream:
        while not stopped():
            now = time.monotonic()
            batch = stream.next_batch(now + 0.1)
            if batch is None:
                if time.monotonic() - last >= MAX_SAMPLE_AGE:
                    windows.reset()
                    yield "waiting", 0., now
                continue
            if not 0 <= time.monotonic() - batch.received_at < MAX_SAMPLE_AGE:
                windows.reset()
                yield "waiting", 0., now
                continue
            data = np.asarray(batch.samples)
            if data.shape != (BATCH_SIZE, CHANNELS) or not np.issubdtype(data.dtype, np.number) or not np.isfinite(data).all():
                windows.reset()
                yield "waiting", 0., now
                continue
            if last and time.monotonic() - last >= MAX_SAMPLE_AGE:
                yield "waiting", 0., now
                last = 0.
            result = windows.push(batch.sequence, data)
            if result is None:
                continue
            row, count = result
            if row is None:
                yield "waiting", 0., now
                continue
            scores = model.predict_proba(row.reshape(1,-1))[0]
            idx = scores.argmax()
            last = batch.received_at
            yield str(model.classes_[idx]), float(scores[idx]), last
