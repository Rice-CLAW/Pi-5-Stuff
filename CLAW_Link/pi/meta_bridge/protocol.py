"""Version 3 BLE state, live preview, and idempotent phone command envelopes."""
import math
import secrets
import struct
import time

LABELS = {'rest': 1, 'wrist_flexion': 2, 'wrist_extension': 3, 'rest_1': 4, 'rest_2': 5}


class Snapshot:
    def __init__(self, threshold=.8, clock=time.monotonic):
        self.threshold, self.clock = threshold, clock
        self.boot = secrets.randbits(32)
        self.online = False
        self.sequence = 0
        self.prediction = self.preview = None
        self.state = dict(phase=0, ack=0, error=0, completed=0, total=0, label=0, progress=0, fresh=False, four_class=False)
        self.state_at = 0.

    def reset(self):
        self.boot = secrets.randbits(32)
        self.prediction = self.preview = None
        self.state.update(phase=0, ack=0, error=0, completed=0, total=0, label=0, progress=0, fresh=False)
        self.state_at = self.clock()

    def accept(self, event):
        kind = event.get('event')
        now = self.clock()
        if kind == 'state':
            self.state = event
            self.state_at = now
            if event['phase'] != 4:
                self.prediction = None
        elif kind == 'prediction':
            if (event['label'] in LABELS and 0 <= event['score'] <= 1
                    and math.isfinite(event['inference_ms']) and event['inference_ms'] >= 0
                    and 24 <= event['batches'] <= 32 and 0 <= now - event['received_at'] < .5):
                self.prediction = event
        elif kind == 'preview':
            rms = event['rms']
            if len(rms) == 8 and all(math.isfinite(x) and 0 <= x <= 65535 for x in rms) and 0 <= now - event['received_at'] < .5:
                self.preview = event
                self.sequence = self.sequence % 0xffffffff + 1
        elif kind == 'error':
            self.prediction = self.preview = None
            self.state.update(phase=5, error=7, fresh=False)

    def fresh(self, event):
        return event is not None and 0 <= self.clock() - event['received_at'] < .5

    def status(self):
        s = self.state
        prediction = self.prediction if s['phase'] == 4 and self.fresh(self.prediction) else None
        fresh = s['fresh'] and self.clock() - self.state_at < .5
        flags = int(fresh) | (int(s['four_class']) << 1) | (int(prediction is not None and prediction['score'] >= self.threshold) << 2)
        aux = s['progress'] if s['phase'] == 2 else (min(65535, round(prediction['inference_ms'] * 10)) if prediction else 0)
        return struct.pack('<6BIIH4B', 3, s['phase'], LABELS[prediction['label']] if prediction else s['label'],
                           round(prediction['score'] * 100) if prediction else 0, s['completed'], s['total'],
                           self.boot, s['ack'], aux, s['error'], flags,
                           prediction['batches'] if prediction else 0, 0)

    def telemetry(self):
        if not self.fresh(self.preview):
            return bytes(20)
        return struct.pack('<I8H', self.sequence, *[round(x) for x in self.preview['rms']])

    def command(self, raw):
        if len(raw) != 12:
            return None
        version, op, boot, request, label, repetitions = struct.unpack('<BBIIBB', raw)
        if version != 3 or boot != self.boot or not request or op not in (1, 2, 3):
            return None
        return dict(op=op, request=request, label=label, repetitions=repetitions)
