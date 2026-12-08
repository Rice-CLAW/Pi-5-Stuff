#!/usr/bin/env python3
"""Plot and continuously save eight live Meta EMG channels to CSV until Ctrl+C."""
import argparse
import csv
from collections import deque
from datetime import datetime
import json
import math
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import threading


def decoded_batch(line):
    try:
        event = json.loads(line)
        if not isinstance(event, dict):
            return None
        if event.get('event') == 'raw_emg_payload':
            raise RuntimeError('Kinesis received an EMG format it cannot decode.')
        if event.get('event') != 'emg_batch':
            return None
        received_at = float(event['received_at'])
        sequence = int(event['sequence'])
        samples = event['samples']
        valid = (
            math.isfinite(received_at)
            and isinstance(samples, list) and len(samples) == 16
            and all(isinstance(row, list) and len(row) == 8 for row in samples)
            and all(isinstance(value, (int, float)) and math.isfinite(value)
                    and value == int(value) and 0 <= value <= 65535
                    for row in samples for value in row)
        )
        if valid:
            return received_at, sequence, samples
    except (ValueError, KeyError, TypeError, OverflowError):
        pass
    return None


class RecordingControl:
    def __init__(self, seconds):
        self.stopped = threading.Event()
        self.process = None
        self.lock = threading.Lock()
        self.preview = deque(maxlen=math.ceil(seconds * 2048 / 16) + 2)
        self.last_received = None
        self.total_samples = 0

    def stop(self):
        self.stopped.set()
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass


def record(args, control=None):
    output = args.output.expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(args.kinesis.expanduser().absolute()), 'listen',
               '--address', args.address, '--raw-emg']
    total_samples = 0
    process = None
    last_report = time.monotonic()
    exit_code = 0
    # Exclusive creation protects previous recordings from accidental overwrite.
    with output.open('x', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['received_at_monotonic', 'batch_sequence', 'sample_in_batch',
                         *[f'Channel_{i}' for i in range(1, 9)]])
        file.flush()
        print(f'Saving to {output}\nWaiting for EMG. Press Ctrl+C to stop.', flush=True)
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, text=True, encoding='utf-8',
                                       start_new_session=True)
            if control is not None:
                control.process = process
                if control.stopped.is_set():
                    control.stop()
            for line in process.stdout:
                if control is not None and control.stopped.is_set():
                    break
                batch = decoded_batch(line)
                if batch is None:
                    continue
                received_at, sequence, samples = batch
                writer.writerows([received_at, sequence, index, *row]
                                 for index, row in enumerate(samples))
                total_samples += len(samples)
                if control is not None:
                    with control.lock:
                        if control.preview and sequence < control.preview[-1][0]:
                            control.preview.clear()
                        control.preview.append((sequence, samples))
                        control.last_received = time.monotonic()
                        control.total_samples = total_samples
                if time.monotonic() - last_report >= 1:
                    file.flush()
                    print(f'Saved {total_samples:,} samples per channel', flush=True)
                    last_report = time.monotonic()
            if control is None or not control.stopped.is_set():
                exit_code = 1
                print('Kinesis stream ended. Check its messages above.', file=sys.stderr)
        except KeyboardInterrupt:
            print('\nRecording stopped.', flush=True)
        except (OSError, RuntimeError) as error:
            exit_code = 1
            print(str(error), file=sys.stderr)
        finally:
            file.flush()
            if process is not None:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                process.stdout.close()
            print(f'Saved {total_samples:,} samples per channel to {output}', flush=True)
    return exit_code


def plot_recording(args):
    # CSV writing runs independently, so a slow plot never discards saved samples.
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np
    backend = matplotlib.get_backend().lower()
    if backend in ('agg', 'pdf', 'svg', 'ps', 'pgf', 'cairo', 'template') or 'inline' in backend:
        raise RuntimeError('An interactive display is required. Use the Pi desktop or X11 forwarding, or pass --no-plot.')
    control = RecordingControl(args.window)
    figure, axes = plt.subplots(8, 1, sharex=True, figsize=(11, 10), layout='constrained')
    lines = []
    for channel, axis in enumerate(axes):
        line, = axis.plot([], [], linewidth=.8, color=f'C{channel}')
        lines.append(line)
        axis.set_ylabel(f'CH {channel + 1} (%)', rotation=0, labelpad=32)
        axis.set_ylim(45, 55)
        axis.grid(alpha=.2)
        axis.set_xlim(-args.window, 0)
    axes[-1].set_xlabel('Seconds relative to newest sample')
    title = figure.suptitle('Meta EMG · Waiting for samples · % of full ADC range')
    figure.canvas.mpl_connect('close_event', lambda event: control.stop())
    result = [1]

    def save():
        try:
            result[0] = record(args, control)
        except Exception as error:
            print(f'Recording failed: {error}', file=sys.stderr, flush=True)
        finally:
            control.stopped.set()

    # Check that the plot window can open before starting band acquisition.
    plt.show(block=False)
    plt.pause(.05)
    worker = threading.Thread(target=save, name='emg-csv-writer')
    worker.start()
    try:
        while worker.is_alive() and plt.fignum_exists(figure.number):
            with control.lock:
                batches = list(control.preview)
                last_received = control.last_received
                total = control.total_samples
            if batches:
                newest = batches[-1][0] * 16 + 15
                x, values = [], []
                previous = None
                for sequence, samples in batches:
                    # A missing or reset sequence breaks the line rather than
                    # drawing a contraction across an unobserved interval.
                    if previous is not None and sequence != previous + 1:
                        x.append(float('nan'))
                        values.append([float('nan')] * 8)
                    for index, row in enumerate(samples):
                        x.append((sequence * 16 + index - newest) / 2048)
                        values.append(row)
                    previous = sequence
                x = np.asarray(x)
                values = np.asarray(values, dtype=float) * (100.0 / 65535.0)
                keep = (x >= -args.window) | np.isnan(x)
                x, values = x[keep], values[keep]
                for channel, line in enumerate(lines):
                    line.set_data(x, values[:, channel])
            fresh = last_received is not None and time.monotonic() - last_received < .5
            status = 'Live' if fresh else 'Waiting for EMG / stream stale'
            title.set_text(f'Meta EMG · {status} · {total:,} samples/channel · % of full ADC range')
            figure.canvas.draw_idle()
            plt.pause(.05)
    except KeyboardInterrupt:
        print('Stopping recording…', flush=True)
    finally:
        control.stop()
        worker.join(timeout=6)
        if worker.is_alive() and control.process is not None and control.process.poll() is None:
            control.process.kill()
        worker.join()
        plt.close(figure)
    return result[0]

def main():
    default_name = datetime.now().strftime('meta_emg_%Y%m%d_%H%M%S_%f.csv')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True, help='Enrolled Meta band Bluetooth MAC')
    parser.add_argument('--output', type=Path,
                        default=Path.home() / 'meta_emg_recordings' / default_name)
    parser.add_argument('--kinesis', type=Path,
                        default=Path(__file__).resolve().parent / '.venv/bin/kinesis-linux')
    parser.add_argument('--no-plot', action='store_true', help='Save CSV only, for headless use')
    parser.add_argument('--window', type=float, default=5, help='Visible plot duration in seconds (default 5)')
    args = parser.parse_args()
    if not math.isfinite(args.window) or not .5 <= args.window <= 60:
        parser.error('--window must be between 0.5 and 60 seconds')
    if not re.fullmatch(r'(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}', args.address):
        parser.error('Use the Meta band MAC address, such as AA:BB:CC:DD:EE:FF.')
    if not args.kinesis.expanduser().is_file():
        parser.error(f'Kinesis executable missing: {args.kinesis}')
    try:
        return record(args) if args.no_plot else plot_recording(args)
    except (OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
