"""Twenty-byte BLE snapshots for live Meta predictions (protocol version 2)."""
import math
import struct
import time

LABELS = {'rest': 1, 'wrist_flexion': 2, 'wrist_extension': 3, 'rest_1': 4, 'rest_2': 5}


class Snapshot:
    def __init__(self, threshold=.8, clock=time.monotonic):
        self.threshold = threshold
        self.clock = clock
        self.sequence = 0
        self.event = None
        self.error = False

    def accept(self, event):
        kind = event.get('event')
        if kind == 'prediction':
            rms = event.get('rms', [])
            age = self.clock() - float(event['received_at'])
            score = float(event['score'])
            duration = float(event['inference_ms'])
            count = int(event['batches'])
            if (event['label'] not in LABELS or len(rms) != 8
                    or not all(math.isfinite(float(x)) and 0 <= x <= 65535 for x in rms)
                    or not math.isfinite(score) or not 0 <= score <= 1
                    or not math.isfinite(duration) or duration < 0
                    or not 0 <= age < .5 or not 24 <= count <= 32):
                self.event = None
                return
            self.event = event
            self.error = False
            self.sequence = self.sequence % 0xffffffff + 1
        elif kind in ('waiting', 'error'):
            self.event = None
            self.error = kind == 'error'

    def fresh(self):
        return self.event is not None and 0 <= self.clock() - self.event['received_at'] < .5

    def status(self):
        event = self.event if self.fresh() else None
        age = min(65535, max(0, round((self.clock() - self.event['received_at']) * 1000))) if self.event else 65535
        # version, phase, label, score %, channels, accepted; sample ID, age ms,
        # observed batches, inference microseconds, reserved.
        return struct.pack('<6BIHHIH', 2, 2 if self.error else (1 if event else 0),
                           LABELS[event['label']] if event else 0,
                           round(event['score'] * 100) if event else 0, 8,
                           int(event is not None and event['score'] >= self.threshold),
                           self.sequence, age, event['batches'] if event else 0,
                           min(0xffffffff, round(event['inference_ms'] * 1000)) if event else 0, 0)

    def telemetry(self):
        if not self.fresh():
            return bytes(20)
        return struct.pack('<I8H', self.sequence, *[round(x) for x in self.event['rms']])
