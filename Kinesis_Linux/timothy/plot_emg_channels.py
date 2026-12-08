"""Record and compare raw wrist EMG from the Meta band. Run from Kinesis_Linux."""

import argparse
from collections import deque
import math
from pathlib import Path
import re
import time

import numpy as np

from train_wrist_rf import BATCH_SIZE, CHANNELS, SAMPLE_RATE, Stream


class ChannelPlot:
    def __init__(self, pyplot, stream, seconds):
        self.pyplot = pyplot
        self.stream = stream
        self.seconds = seconds
        self.batches = deque(maxlen=math.ceil(seconds * SAMPLE_RATE / BATCH_SIZE) + 1)
        self.last_sequence = None
        self.last_data = None
        self.started = time.monotonic()
        self.error = None

        self.figure, axes = pyplot.subplots(
            CHANNELS, 1, sharex=True, figsize=(11, 8), layout="constrained",
        )
        self.figure.suptitle("Meta band EMG · Waiting for decoded samples")
        self.figure.supylabel("Raw sample value")
        self.lines = []
        for channel, axis in enumerate(axes, start=1):
            line, = axis.plot([], [], color=f"C{channel - 1}", linewidth=0.8)
            axis.set_ylabel(f"Ch {channel}")
            axis.grid(alpha=0.25)
            self.lines.append(line)
        axes[-1].set_xlim(-seconds, 0)
        axes[-1].set_xlabel("Time relative to newest sample (s)")
        self.timer = self.figure.canvas.new_timer(interval=50)
        self.timer.add_callback(self.update)
        self.figure.canvas.mpl_connect("close_event", lambda _: self.timer.stop())

    def update(self):
        changed = False
        try:
            # Poll the queue without blocking the GUI thread.
            for _ in range(512):
                batch = self.stream.next_batch(time.monotonic())
                if batch is None:
                    break
                values = np.asarray(batch.samples, dtype=float)
                if values.shape != (BATCH_SIZE, CHANNELS) or not np.isfinite(values).all():
                    continue
                if self.last_sequence is not None and batch.sequence <= self.last_sequence:
                    continue
                if self.last_sequence is not None and batch.sequence > self.last_sequence + 1:
                    # Insert a break so the plot never connects across lost batches.
                    missing = self.last_sequence + 1
                    self.batches.append((missing, np.full((BATCH_SIZE, CHANNELS), np.nan)))
                self.batches.append((batch.sequence, values))
                self.last_sequence = batch.sequence
                self.last_data = time.monotonic()
                changed = True
            if self.last_data is None and time.monotonic() - self.started > 75:
                raise RuntimeError("No decoded EMG arrived in 75 seconds")
            if self.last_data is not None and time.monotonic() - self.last_data > 5:
                raise RuntimeError("No decoded EMG arrived in the last 5 seconds")
        except (RuntimeError, ValueError) as exc:
            self.error = str(exc)
            self.timer.stop()
            self.pyplot.close(self.figure)
            return
        if not changed:
            return

        newest = (self.last_sequence + 1) * BATCH_SIZE - 1
        sequences, values = zip(*self.batches)
        indices = np.asarray(sequences)[:, None] * BATCH_SIZE + np.arange(BATCH_SIZE)
        times = (indices.ravel() - newest) / SAMPLE_RATE
        visible = times >= -self.seconds
        samples = np.concatenate(values, axis=0)[visible]
        for channel, line in enumerate(self.lines):
            line.set_data(times[visible], samples[:, channel])
            line.axes.relim()
            line.axes.autoscale_view(scalex=False)
        self.figure.suptitle("Meta band EMG")
        self.figure.canvas.draw_idle()


GESTURES = (
    ("Wrist flexion", "Bend your wrist forward and hold"),
    ("Rest", "Relax your wrist and keep it still"),
    ("Wrist extension", "Bend your wrist backward and hold"),
)


def next_valid_batch(stream, deadline):
    while time.monotonic() < deadline:
        batch = stream.next_batch(deadline)
        if batch is None:
            break
        values = np.asarray(batch.samples, dtype=float)
        if values.shape == (BATCH_SIZE, CHANNELS) and np.isfinite(values).all():
            return batch.sequence, values
    return None


def record_gestures(stream, seconds):
    print("Waiting for decoded EMG...", flush=True)
    if next_valid_batch(stream, time.monotonic() + 75) is None:
        raise RuntimeError("No decoded EMG arrived in 75 seconds")

    sample_count = round(seconds * SAMPLE_RATE)
    recordings = []
    for title, instruction in GESTURES:
        print(f"\nPrepare for {title.lower()}. {instruction} when you see GO.", flush=True)
        for remaining in (5, 4, 3, 2, 1):
            print(remaining, flush=True)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if next_valid_batch(stream, deadline) is None:
                    time.sleep(max(0, deadline - time.monotonic()))

        print(f"GO — {instruction}.", flush=True)
        samples = np.full((sample_count, CHANNELS), np.nan)
        first_sequence = None
        last_sequence = None
        deadline = time.monotonic() + seconds + 5
        while True:
            result = next_valid_batch(stream, deadline)
            if result is None:
                raise RuntimeError(f"{title}: EMG stream timed out during recording")
            sequence, values = result
            if sequence <= (last_sequence if last_sequence is not None else -1):
                continue
            if first_sequence is None:
                first_sequence = sequence
            last_sequence = sequence
            start = (sequence - first_sequence) * BATCH_SIZE
            end = min(start + BATCH_SIZE, sample_count)
            if start < sample_count:
                samples[start:end] = values[:end - start]
            if end == sample_count:
                break

        valid_count = np.count_nonzero(np.isfinite(samples[:, 0]))
        if valid_count < sample_count:
            print(f"{title}: {sample_count - valid_count} missing samples will appear as gaps.")
        print("Done. Relax your wrist.", flush=True)
        recordings.append(samples)
    return np.stack(recordings)


RMS_WINDOW_SECONDS = 0.25


def rolling_rms(centered_samples, window):
    """Use observed samples in windows with at least 50% coverage."""
    valid = np.isfinite(centered_samples)
    squared = np.square(np.where(valid, centered_samples, 0))
    padding = ((0, 0), (1, 0), (0, 0))
    power_prefix = np.pad(np.cumsum(squared, axis=1), padding)
    count_prefix = np.pad(np.cumsum(valid, axis=1), padding)
    power = power_prefix[:, window:] - power_prefix[:, :-window]
    count = count_prefix[:, window:] - count_prefix[:, :-window]
    rms = np.sqrt(np.divide(
        np.maximum(power, 0), count, out=np.full_like(power, np.nan),
        where=count >= (window + 1) // 2,
    ))
    centers = np.arange(rms.shape[1]) + (window - 1) / 2
    return centers, rms


def compare_gestures(plt, recordings):
    from matplotlib.patches import Rectangle
    from matplotlib.widgets import Button

    recordings = np.asarray(recordings, dtype=float)
    gesture_count, sample_count, channel_count = recordings.shape
    times = np.arange(sample_count) / SAMPLE_RATE
    window = min(sample_count, max(1, round(RMS_WINDOW_SECONDS * SAMPLE_RATE)))
    valid = np.isfinite(recordings)
    counts = valid.sum(axis=1)
    coverage = counts / sample_count
    samples = np.ma.array(recordings, mask=~valid)
    baseline = np.ma.median(samples, axis=1, keepdims=True)
    centered = (samples - baseline).filled(np.nan)
    centers, envelope = rolling_rms(centered, window)
    window_ms = 1000 * window / SAMPLE_RATE

    figure = plt.figure(figsize=(12, 8))
    grid = figure.add_gridspec(
        3, gesture_count, left=0.10, right=0.93, bottom=0.15, top=0.86,
        height_ratios=(1, 1, 1.5), hspace=0.55, wspace=0.12,
    )
    title = figure.suptitle("")
    rms_lines = []
    raw_lines = []
    for index, (label, _) in enumerate(GESTURES):
        rms_axis = figure.add_subplot(
            grid[0, index], sharex=rms_lines[0].axes if index else None,
            sharey=rms_lines[0].axes if index else None,
        )
        raw_axis = figure.add_subplot(
            grid[1, index], sharex=rms_axis,
            sharey=raw_lines[0].axes if index else None,
        )
        rms_axis.set_title(label)
        for axis in (rms_axis, raw_axis):
            axis.grid(alpha=0.25)
            axis.tick_params(labelleft=index == 0)
        rms_axis.tick_params(labelbottom=False)
        raw_axis.set_xlabel("Time (s)")
        rms_line, = rms_axis.plot(centers / SAMPLE_RATE, envelope[index, :, 0], color=f"C{index}")
        raw_line, = raw_axis.plot(times, recordings[index, :, 0], color=f"C{index}", linewidth=0.75)
        rms_lines.append(rms_line)
        raw_lines.append(raw_line)
    rms_lines[0].axes.set_ylabel(f"{window_ms:g} ms AC RMS")
    raw_lines[0].axes.set_ylabel("Raw sample value")
    rms_lines[0].axes.set_xlim(0, sample_count / SAMPLE_RATE)

    # Pool valid samples over each full trial for the all-channel comparison.
    squared_sum = np.nansum(np.square(centered), axis=1)
    trial_rms = np.sqrt(np.divide(
        squared_sum, counts, out=np.full_like(squared_sum, np.nan), where=coverage >= 0.5,
    ))
    heat_axis = figure.add_subplot(grid[2, :])
    heatmap = heat_axis.imshow(trial_rms.T, aspect="auto", cmap="viridis", vmin=0)
    heat_axis.set_title("Full-trial AC RMS by channel")
    heat_axis.set_xticks(range(gesture_count), [label for label, _ in GESTURES])
    heat_axis.set_yticks(range(channel_count), range(1, channel_count + 1))
    heat_axis.set_ylabel("Channel")
    figure.colorbar(heatmap, ax=heat_axis, label="RMS (raw sample units)")
    selected_row = Rectangle(
        (-0.5, -0.5), gesture_count, 1, fill=False, edgecolor="white", linewidth=2,
    )
    heat_axis.add_patch(selected_row)

    channel = 0

    def switch_channel(step):
        nonlocal channel
        channel = (channel + step) % channel_count
        title.set_text(f"Meta band EMG · Channel {channel + 1} of {channel_count}")
        for index, (rms_line, raw_line) in enumerate(zip(rms_lines, raw_lines)):
            rms_line.set_ydata(envelope[index, :, channel])
            raw_line.set_ydata(recordings[index, :, channel])
            rms_line.axes.set_title(f"{GESTURES[index][0]} · {coverage[index, channel]:.0%} captured")
        rms_peak = np.max(envelope[:, :, channel], where=np.isfinite(envelope[:, :, channel]), initial=0)
        rms_lines[0].axes.set_ylim(0, max(1, 1.05 * rms_peak))
        raw_samples = recordings[:, :, channel][valid[:, :, channel]]
        if raw_samples.size:
            low = raw_samples.min()
            high = raw_samples.max()
            margin = max(1, 0.05 * (high - low))
            raw_lines[0].axes.set_ylim(low - margin, high + margin)
        else:
            raw_lines[0].axes.set_ylim(-1, 1)
        selected_row.set_y(channel - 0.5)
        figure.canvas.draw_idle()

    previous = Button(figure.add_axes([0.36, 0.025, 0.13, 0.05]), "← Previous")
    following = Button(figure.add_axes([0.51, 0.025, 0.13, 0.05]), "Next →")
    previous.on_clicked(lambda _: switch_channel(-1))
    following.on_clicked(lambda _: switch_channel(1))

    def on_key(event):
        if event.key in ("left", "right"):
            switch_channel(-1 if event.key == "left" else 1)

    figure.canvas.mpl_connect("key_press_event", on_key)
    switch_channel(0)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", help="Bonded band Bluetooth MAC")
    parser.add_argument("--kinesis", type=Path, default=Path(".venv/bin/kinesis-linux"))
    parser.add_argument("--seconds", type=float, default=2.0, help="Seconds per gesture, or visible window in live mode")
    parser.add_argument("--live", action="store_true", help="Show the original live channel plot")
    parser.add_argument("--output", type=Path, help="Recording path (default: ~/wrist_emg_runs/wrist_emg_<timestamp>.npz)")
    parser.add_argument("--replay", type=Path, help="Open a saved recording without connecting")
    args = parser.parse_args()
    if args.replay and (args.live or args.output):
        parser.error("--replay cannot be combined with --live or --output")
    if args.live and args.output:
        parser.error("--output is available in guided recording mode")
    if not args.replay and (not args.address or not re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", args.address)):
        parser.error("--address must be a Bluetooth MAC such as AA:BB:CC:DD:EE:FF")
    if not math.isfinite(args.seconds) or not 0.1 <= args.seconds <= 30:
        parser.error("--seconds must be between 0.1 and 30")
    if not args.replay and not args.kinesis.is_file():
        parser.error(f"Kinesis executable not found: {args.kinesis}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        parser.exit(1, "Install matplotlib in the Kinesis virtual environment first.\n")

    if plt.get_backend().lower() == "agg":
        parser.exit(1, "A graphical display is required. Run from the Pi desktop or with X11 forwarding.\n")

    try:
        if args.replay:
            with np.load(args.replay, allow_pickle=False) as archive:
                recordings = archive["samples"]
                sample_rate = int(archive["sample_rate"])
            if (recordings.ndim != 3 or recordings.shape[0] != len(GESTURES)
                or recordings.shape[1] == 0 or recordings.shape[2] != CHANNELS
                or sample_rate != SAMPLE_RATE):
                raise ValueError("Recording does not match the expected Meta band format")
            compare_gestures(plt, recordings)
            return

        command = [str(args.kinesis.resolve()), "listen", "--address", args.address, "--raw-emg"]
        with Stream(command) as stream:
            if args.live:
                plot = ChannelPlot(plt, stream, args.seconds)
                plot.timer.start()
                plt.show()
                if plot.error:
                    raise RuntimeError(plot.error)
                return
            recordings = record_gestures(stream, args.seconds)

        output = args.output
        if output is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            output = Path.home() / "wrist_emg_runs" / f"wrist_emg_{stamp}.npz"
            output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() != ".npz":
            output = output.with_suffix(".npz")
        with output.open("xb") as handle:
            np.savez_compressed(
                handle, samples=recordings, sample_rate=SAMPLE_RATE,
                gestures=[label for label, _ in GESTURES],
            )
        print(f"Saved all channels to {output}", flush=True)
        compare_gestures(plt, recordings)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
