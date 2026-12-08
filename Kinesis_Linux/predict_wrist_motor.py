#!/usr/bin/env python3
"""Show live wrist predictions and optionally drive two bench motors together."""
import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
from pathlib import Path
import re
import signal
import sys
import time

from predict_wrist_live import RollingWindows, load_model
import numpy as np

from train_wrist_rf import (
    BATCH_SIZE, CHANNELS, FEATURE_NAMES, HOP, LABELS, MIN_BATCHES,
    SAMPLE_RATE, WINDOW, Stream, window_features,
)

MAX_SAMPLE_AGE = 0.5
WINDOW_BATCHES = WINDOW // BATCH_SIZE
HOP_BATCHES = HOP // BATCH_SIZE
MOTOR_DIRECTION = {"wrist_flexion": "forward", "wrist_extension": "backward"}
MOTOR_DUTY_CYCLE = 0.5
MIN_MOTOR_CONFIDENCE = 0.6
REVERSAL_DELAY = 0


class WristMotor:
    def __init__(self, standby_pin, ain1, ain2, pwm, bin1=None, bin2=None, pwm_b=None):
        self.standby_pin = standby_pin
        self.ain1 = ain1
        self.ain2 = ain2
        self.pwm = pwm
        self.bin1 = bin1
        self.bin2 = bin2
        self.pwm_b = pwm_b
        self.active = None
        self.last_direction = None
        self.stopped_at = 0
        self.candidate = None

    @property
    def state(self):
        return self.active or "standby"

    def standby(self):
        self.standby_pin.off()
        self.pwm.value = 0
        if self.pwm_b is not None:
            self.pwm_b.value = 0
        if self.active is not None:
            self.stopped_at = time.monotonic()
            self.active = None
        self.candidate = None

    def update(self, label, received_at):
        direction = MOTOR_DIRECTION.get(label)
        deadline = received_at + MAX_SAMPLE_AGE
        if direction is None or not time.monotonic() < deadline:
            self.standby()
            return

        if self.active is not None and direction != self.active:
            self.standby()
        if direction == self.active:
            return

        # Require two consecutive predictions before starting motion.
        if self.candidate != direction:
            self.candidate = direction
            return
        if (self.last_direction is not None and direction != self.last_direction
                and time.monotonic() - self.stopped_at < REVERSAL_DELAY):
            return

        self.ain1.value = direction == "forward"
        self.ain2.value = direction == "backward"
        if self.pwm_b is not None:
            self.bin1.value = direction == "forward"
            self.bin2.value = direction == "backward"
            self.pwm_b.value = MOTOR_DUTY_CYCLE
        self.pwm.value = MOTOR_DUTY_CYCLE
        if time.monotonic() >= deadline:
            self.standby()
            return
        self.standby_pin.on()
        self.active = self.last_direction = direction


@contextmanager
def open_motor():
    try:
        from gpiozero import DigitalOutputDevice, PWMOutputDevice
    except ImportError:
        raise RuntimeError("Motor mode needs python3-gpiozero and python3-lgpio. See README.") from None

    with (
        DigitalOutputDevice(25, initial_value=False) as standby_pin,
        DigitalOutputDevice(23, initial_value=False) as ain1,
        DigitalOutputDevice(24, initial_value=False) as ain2,
        PWMOutputDevice(18, initial_value=0, frequency=500) as pwm,
        DigitalOutputDevice(16, initial_value=False) as bin1,
        DigitalOutputDevice(20, initial_value=False) as bin2,
        PWMOutputDevice(12, initial_value=0, frequency=500) as pwm_b,
    ):
        motor = WristMotor(standby_pin, ain1, ain2, pwm, bin1, bin2, pwm_b)
        try:
            yield motor
        finally:
            motor.standby()


def stop_on_sigterm(_signum, _frame):
    raise KeyboardInterrupt


def display(message, terminal):
    if terminal:
        print("\r" + message.ljust(96), end="", flush=True)
    else:
        print(message, flush=True)


def predict(model, command, drive_motor=False):
    terminal = sys.stdout.isatty()
    windows = RollingWindows(model.wrist_features)
    stale = False
    print("Waiting for raw EMG. Press Ctrl+C to stop.", flush=True)
    try:
        motor_context = open_motor() if drive_motor else nullcontext()
        with Stream(command) as stream, motor_context as motor:
            if motor is not None:
                print("Both motors enabled for this session. Initial state: standby.", flush=True)
            batch = stream.next_batch(time.monotonic() + 75)
            if batch is None:
                raise RuntimeError("No decoded EMG arrived in 75 seconds. Check the band connection.")
            while True:
                if batch is None or time.monotonic() - batch.received_at > MAX_SAMPLE_AGE:
                    windows.reset()
                    if motor is not None:
                        motor.candidate = None
                    if not stale:
                        motor_status = f"  Holding motor state: {motor.state}" if motor is not None else ""
                        display(f"Waiting for fresh EMG…{motor_status}", terminal)
                        stale = True
                else:
                    stale = False
                    try:
                        samples = np.asarray(batch.samples, dtype=np.uint16)
                    except (TypeError, ValueError, OverflowError):
                        samples = None
                    if samples is not None and samples.shape == (BATCH_SIZE, CHANNELS):
                        result = windows.push(batch.sequence, samples)
                        if result is not None:
                            features, count = result
                            if features is None:
                                motor_status = ""
                                if motor is not None:
                                    motor.candidate = None
                                    motor_status = f"  Motor: {motor.state}"
                                display(f"Waiting for EMG: {count}/{WINDOW_BATCHES} batches in window"
                                        f"{motor_status}", terminal)
                            else:
                                scores = model.predict_proba(features.reshape(1, -1))[0]
                                best = scores.argmax()
                                label = str(model.classes_[best])
                                motor_status = ""
                                if motor is not None:
                                    if scores[best] > MIN_MOTOR_CONFIDENCE:
                                        motor.update(label, batch.received_at)
                                    else:
                                        motor.standby()
                                    motor_status = f"  Motor: {motor.state}"
                                display(f"{label.replace('_', ' '):<18}  RF score {scores[best]:.0%}  "
                                        f"({count}/{WINDOW_BATCHES} batches){motor_status}", terminal)
                    elif motor is not None:
                        windows.reset()
                        motor.standby()
                deadline = time.monotonic() + MAX_SAMPLE_AGE
                batch = stream.next_batch(deadline)
    finally:
        if terminal:
            print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True, help="band's bonded Bluetooth MAC")
    parser.add_argument("--model", type=Path, required=True, help="recording folder or wrist_rf.joblib")
    parser.add_argument("--kinesis", type=Path, default=Path(".venv/bin/kinesis-linux"))
    parser.add_argument("--motor", action="store_true", help="drive TB6612FNG channels A and B together on the bench")
    args = parser.parse_args()
    if not re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", args.address):
        parser.error("--address must be a Bluetooth MAC such as AA:BB:CC:DD:EE:FF")
    if not args.kinesis.is_file():
        parser.error(f"Kinesis executable not found: {args.kinesis}")
    previous_sigterm = signal.signal(signal.SIGTERM, stop_on_sigterm) if args.motor else None
    try:
        model, path = load_model(args.model.expanduser())
        print(f"Using {path}", flush=True)
        predict(model, [str(args.kinesis.resolve()), "listen", "--address", args.address, "--raw-emg"],
                drive_motor=args.motor)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
