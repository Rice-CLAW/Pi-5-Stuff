#!/usr/bin/env python3
"""Run in the Kinesis environment. Emit fresh predictions as JSON lines."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import signal
import sys
import threading
import time

import joblib
import numpy as np
from predict_wrist_live import RollingWindows, load_model
from train_wrist_rf import BATCH_SIZE, CHANNELS, Stream
from predict_wrist_live import MAX_SAMPLE_AGE


def emit(event, **values):
    print(json.dumps({'event': event, **values}, allow_nan=False), flush=True)


def open_model(path):
    if path.is_dir():
        files = [path / name for name in ('wrist_rf.joblib', 'wrist_model.joblib') if (path / name).is_file()]
        if len(files) != 1:
            raise ValueError('Pass a run folder containing exactly one wrist model, or its joblib file.')
        path = files[0]
    artifact = joblib.load(path)
    labels = set(artifact.get('labels', []))
    if not labels:
        labels = set(artifact['model'].classes_)
    with redirect_stdout(sys.stderr):
        if labels == {'rest_1', 'rest_2', 'wrist_extension', 'wrist_flexion'}:
            from timothy_inference import load_model as load_timothy
            model, _ = load_timothy(path)
        else:
            model, _ = load_model(path)
    return model


def run(args):
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    model = open_model(args.model.expanduser())
    windows = RollingWindows(model.wrist_features)
    command = [str(args.kinesis.resolve()), 'listen', '--address', args.address, '--raw-emg']
    emit('waiting')
    last_sequence = None
    last_batch_at = 0.0
    last_prediction_at = 0.0
    stale_reported = True
    with Stream(command) as stream:
        while not stopped.is_set():
            batch = stream.next_batch(time.monotonic() + .1)
            now = time.monotonic()
            if batch is None or not 0 <= now - batch.received_at < MAX_SAMPLE_AGE:
                if now - last_prediction_at >= MAX_SAMPLE_AGE:
                    windows.reset()
                    if not stale_reported:
                        emit('waiting')
                        stale_reported = True
                continue
            samples = np.asarray(batch.samples)
            if (samples.shape != (BATCH_SIZE, CHANNELS)
                    or not np.issubdtype(samples.dtype, np.number)
                    or not np.isfinite(samples).all()
                    or np.any(samples < 0) or np.any(samples > 65535)):
                windows.reset()
                emit('waiting')
                stale_reported = True
                continue
            # Start a new contiguous history after a long gap or a sequence reset.
            if now - last_batch_at >= MAX_SAMPLE_AGE or (last_sequence is not None and batch.sequence < last_sequence):
                windows.reset()
                last_prediction_at = 0.0
                emit('waiting')
                stale_reported = True
            if batch.sequence == last_sequence:
                continue
            last_sequence, last_batch_at = batch.sequence, batch.received_at
            result = windows.push(batch.sequence, samples)
            if result is None:
                if now - last_prediction_at >= MAX_SAMPLE_AGE and not stale_reported:
                    emit('waiting')
                    stale_reported = True
                continue
            row, count = result
            if row is None or not np.isfinite(row).all():
                emit('waiting')
                stale_reported = True
                continue
            started = time.monotonic()
            scores = np.asarray(model.predict_proba(row.reshape(1, -1))[0], dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite classifier scores')
            best = int(scores.argmax())
            if time.monotonic() - batch.received_at >= MAX_SAMPLE_AGE:
                emit('waiting')
                stale_reported = True
                continue
            raw_window = np.concatenate([block for _, block in windows.batches], axis=0).astype(float)
            centered = raw_window - raw_window.mean(axis=0)
            rms = np.sqrt(np.mean(centered * centered, axis=0))
            emit('prediction', label=str(model.classes_[best]), score=float(scores[best]),
                 rms=rms.tolist(), batches=count, received_at=batch.received_at,
                 inference_ms=(time.monotonic() - started) * 1000)
            last_prediction_at = batch.received_at
            stale_reported = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--kinesis', type=Path, default=Path(__file__).parent / '.venv/bin/kinesis-linux')
    args = parser.parse_args()
    if not args.kinesis.is_file():
        parser.error(f'Kinesis executable missing: {args.kinesis}')
    try:
        run(args)
    except Exception as error:
        emit('error', message=str(error))
        raise SystemExit(str(error)) from error


if __name__ == '__main__':
    main()
