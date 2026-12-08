#!/usr/bin/env python3
"""Phone-guided live Meta recording, training, then prediction in Kinesis's venv."""
import argparse
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import numpy as np
from meta_calibration import Calibration
from predict_wrist_live import RollingWindows, MAX_SAMPLE_AGE
from train_wrist_rf import Stream
from wrist_models import FEATURES, MODELS


def emit(event, **values):
    print(json.dumps({'event': event, **values}, allow_nan=False), flush=True)


def receive_commands(commands):
    for line in sys.stdin:
        try:
            command = json.loads(line)
            if isinstance(command, dict):
                commands.put(command, timeout=.1)
        except (ValueError, queue.Full):
            print('Ignoring invalid/full command input', file=sys.stderr)


def run(args):
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    commands = queue.Queue(maxsize=32)
    threading.Thread(target=receive_commands, args=(commands,), daemon=True).start()
    calibration = Calibration(args)
    windows = RollingWindows(args.features)
    command = [str(args.kinesis.resolve()), 'listen', '--address', args.address, '--raw-emg']
    last_sequence = None
    last_batch_at = 0.0
    last_state_at = 0.0
    last_preview_at = 0.0
    previous_phase = 0
    try:
        with Stream(command) as stream:
            while not stopped.is_set():
                now = time.monotonic()
                try:
                    requested = commands.get_nowait()
                except queue.Empty:
                    requested = None
                if requested:
                    calibration.command(requested, now)
                    emit(**calibration.state(now))
                calibration.tick(now)
                if calibration.phase != previous_phase:
                    windows.reset()
                    previous_phase = calibration.phase
                    emit(**calibration.state(now))
                if now - last_state_at >= .1:
                    emit(**calibration.state(now))
                    last_state_at = now
                batch = stream.next_batch(time.monotonic() + .05)
                now = time.monotonic()
                if batch is None:
                    if now - last_batch_at >= MAX_SAMPLE_AGE:
                        windows.reset()
                    continue
                if not calibration.batch(batch, now):
                    windows.reset()
                    continue
                if now - last_batch_at >= MAX_SAMPLE_AGE or (last_sequence is not None and batch.sequence < last_sequence):
                    windows.reset()
                if batch.sequence == last_sequence:
                    continue
                last_sequence, last_batch_at = batch.sequence, batch.received_at
                result = windows.push(batch.sequence, np.asarray(batch.samples))
                if windows.batches and now - last_preview_at >= .20:
                    raw = np.concatenate([block for _, block in windows.batches]).astype(float)
                    rms = np.sqrt(np.mean((raw - raw.mean(axis=0)) ** 2, axis=0))
                    emit('preview', rms=rms.tolist(), received_at=batch.received_at)
                    last_preview_at = now
                if calibration.phase != 4 or result is None:
                    continue
                row, count = result
                if row is None or not np.isfinite(row).all():
                    continue
                started = time.monotonic()
                scores = np.asarray(calibration.model.predict_proba(row.reshape(1, -1))[0], dtype=float)
                if not np.isfinite(scores).all():
                    raise ValueError('Nonfinite model scores')
                if time.monotonic() - batch.received_at >= MAX_SAMPLE_AGE:
                    continue
                best = int(scores.argmax())
                emit('prediction', label=str(calibration.model.classes_[best]), score=float(scores[best]),
                     batches=count, received_at=batch.received_at,
                     inference_ms=(time.monotonic() - started) * 1000)
    finally:
        calibration.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True)
    parser.add_argument('--output-dir', type=Path, default=Path.home() / 'wrist_emg_runs')
    parser.add_argument('--classifier', choices=MODELS, default='rf')
    parser.add_argument('--features', choices=FEATURES, default='base')
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--settle', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--four-class', action='store_true')
    parser.add_argument('--kinesis', type=Path, default=Path(__file__).parent / '.venv/bin/kinesis-linux')
    args = parser.parse_args()
    if not .5 <= args.seconds <= 30 or not 0 <= args.settle <= 10:
        parser.error('seconds must be .5–30 and settle 0–10')
    if not args.kinesis.is_file():
        parser.error(f'Kinesis executable missing: {args.kinesis}')
    try:
        run(args)
    except Exception as error:
        emit('error', message=str(error))
        raise SystemExit(str(error)) from error


if __name__ == '__main__':
    main()
