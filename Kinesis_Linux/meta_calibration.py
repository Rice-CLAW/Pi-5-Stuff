"""Live trial collection and classifier training controlled by phone commands."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import sys
import time

import joblib
import numpy as np
import sklearn
from train_wrist_rf import (BATCH_SIZE, CHANNELS, HOP, MIN_BATCHES, SAMPLE_RATE,
                            WINDOW, feature_matrix)
from wrist_models import FEATURES, fit_model

LABEL_IDS = {'rest': 1, 'wrist_flexion': 2, 'wrist_extension': 3, 'rest_1': 4, 'rest_2': 5}


class Calibration:
    def __init__(self, args):
        self.args = args
        self.labels = ('rest_1', 'rest_2', 'wrist_extension', 'wrist_flexion') if args.four_class else ('rest', 'wrist_extension', 'wrist_flexion')
        self.phase = 0  # idle, ready, capture, training, inference, error
        self.ack = self.error = self.completed = self.progress = 0
        self.repetitions = 3
        self.plan = []
        self.trials = []
        self.model = None
        self.last_sample = 0.0
        self.receipts = OrderedDict()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.directory = None

    def state(self, now):
        label = LABEL_IDS[self.plan[self.completed][0]] if self.phase in (1, 2) else 0
        return dict(event='state', phase=self.phase, ack=self.ack, error=self.error,
                    completed=self.completed, total=len(self.plan), label=label,
                    progress=self.progress, fresh=0 <= now - self.last_sample < .5,
                    four_class=self.args.four_class)

    def command(self, command, now):
        request = command['request']
        payload = (command['op'], command.get('label', 0), command.get('repetitions', 3))
        if request in self.receipts:
            old_payload, old_error = self.receipts[request]
            self.ack, self.error = request, old_error if old_payload == payload else 1
            return
        self.ack, self.error = request, 0
        op, label, repetitions = payload
        if op == 1 and self.phase in (0, 4, 5) and (self.future is None or self.future.done()) and 3 <= repetitions <= 10:
            self.repetitions = repetitions
            self.plan = [(name, rep) for name in self.labels for rep in range(1, repetitions + 1)]
            self.completed = self.progress = 0
            self.trials = []
            self.model = None
            prefix = 'timothy-meta-' if self.args.four_class else 'meta-'
            self.directory = Path(self.args.output_dir) / (prefix + time.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(3))
            self.directory.mkdir(parents=True)
            self.phase = 1
        elif op == 2 and self.phase == 1 and label == LABEL_IDS[self.plan[self.completed][0]]:
            if not 0 <= now - self.last_sample < .5:
                self.error = 4
            else:
                self.capture_start = now + self.args.settle
                self.capture_end = self.capture_start + self.args.seconds
                self.blocks, self.sequences, self.times = [], [], []
                self.phase, self.progress = 2, 0
        elif op == 3 and self.phase in (1, 2, 4, 5):
            self.phase = 0
            self.model = None
            self.plan = []
            self.completed = self.progress = 0
        else:
            self.error = 2
        self.receipts[request] = (payload, self.error)
        if len(self.receipts) > 128:
            self.receipts.popitem(last=False)

    def batch(self, batch, now):
        samples = np.asarray(batch.samples)
        valid = (samples.shape == (BATCH_SIZE, CHANNELS) and np.issubdtype(samples.dtype, np.number)
                 and np.isfinite(samples).all() and np.all(samples >= 0) and np.all(samples <= 65535)
                 and 0 <= now - batch.received_at < .5)
        if not valid:
            return False
        self.last_sample = batch.received_at
        if (self.phase == 2 and self.capture_start <= batch.received_at < self.capture_end
                and (not self.sequences or batch.sequence > self.sequences[-1])):
            self.blocks.append(samples.astype(np.uint16))
            self.sequences.append(batch.sequence)
            self.times.append(batch.received_at - self.capture_start)
        return True

    def tick(self, now):
        if self.phase == 2:
            self.progress = max(0, min(100, round((now - self.capture_start) / self.args.seconds * 100)))
            if now >= self.capture_end:
                self.finish_capture()
        if self.phase == 3 and self.future.done():
            try:
                self.model = self.future.result()
                self.model.wrist_features = self.args.features
                self.phase = 4
                self.error = 0
            except Exception as error:
                print('Training failed: ' + str(error), file=sys.stderr, flush=True)
                self.phase, self.error = 5, 6

    def finish_capture(self):
        name, rep = self.plan[self.completed]
        samples = np.concatenate(self.blocks) if self.blocks else np.empty((0, CHANNELS), dtype=np.uint16)
        sequences = np.asarray(self.sequences, dtype=np.int64)
        rows = feature_matrix(samples, sequences, self.args.features)
        if not len(rows) or not np.isfinite(rows).all():
            self.phase, self.error, self.progress = 1, 5, 0
            return
        split = 'test' if rep == self.repetitions else 'train'
        np.savez_compressed(self.directory / f'{name}_{rep:02d}_{split}.npz',
                            samples=samples, sequences=sequences,
                            times=np.asarray(self.times), label=name, split=split)
        self.trials.append((name, rep, rows))
        self.completed += 1
        self.progress = 100
        self.error = 0
        if self.completed == len(self.plan):
            self.phase = 3
            self.future = self.executor.submit(self.fit)
        else:
            self.phase = 1

    def fit(self):
        training = [(name, rows) for name, rep, rows in self.trials if rep < self.repetitions]
        if self.args.four_class:
            from timothy_models import fit_model as fit_four
            model = fit_four(training, self.args.classifier, self.args.seed, jobs=2)
        else:
            model = fit_model(training, self.args.classifier, self.args.seed, jobs=2)
        test = [(name, rows) for name, rep, rows in self.trials if rep == self.repetitions]
        correct = total = 0
        for name, rows in test:
            scores = model.predict_proba(rows)
            predictions = model.classes_[scores.argmax(axis=1)]
            correct += int(np.sum(predictions == name))
            total += len(rows)
        if self.args.classifier == 'rf':
            model.n_jobs = 1
        artifact = dict(model_name=self.args.classifier, feature_set=self.args.features, model=model,
                        labels=self.labels, sample_rate=SAMPLE_RATE, channels=CHANNELS,
                        window_samples=WINDOW, hop_samples=HOP, min_batches_per_window=MIN_BATCHES,
                        batch_samples=BATCH_SIZE, feature_names_per_channel=FEATURES[self.args.features],
                        scikit_learn_version=sklearn.__version__,
                        preprocessing='subtract per-channel observed mean; waveform length uses adjacent sample pairs only')
        name = 'wrist_rf.joblib' if self.args.classifier == 'rf' else 'wrist_model.joblib'
        # Atomic rename prevents exposing a partially written model file.
        temporary = self.directory / (name + '.tmp')
        joblib.dump(artifact, temporary)
        temporary.replace(self.directory / name)
        report = dict(labels=self.labels, repetitions=self.repetitions,
                      train_repetitions=list(range(1, self.repetitions)), test_repetition=self.repetitions,
                      held_out_window_accuracy=correct / total, test_windows=total,
                      classifier=self.args.classifier, features=self.args.features,
                      collection_seconds=self.args.seconds)
        (self.directory / 'report.json').write_text(json.dumps(report, indent=2))
        print('Training finished. Model saved to ' + str(self.directory), file=sys.stderr, flush=True)
        return model

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
