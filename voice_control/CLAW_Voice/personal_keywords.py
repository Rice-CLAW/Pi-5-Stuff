#!/usr/bin/env python3
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import librosa
import numpy as np
import torch
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from voice import capture, embedding

ROOT = Path(__file__).resolve().parent
WORDS = ("jarvis", "open", "close", "rest")
COMMANDS = set(WORDS[1:])
RATE = 16000


def log(message):
    print(message, file=sys.stderr, flush=True)


def features(audio, allow_quiet=False):
    """Describe the sound and how it changes across the word."""
    speech = preprocess_wav(audio, source_sr=RATE)

    if len(speech) < RATE * 0.15:
        if not allow_quiet:
            raise ValueError("Too little speech")
        speech = audio

    mfcc = librosa.feature.mfcc(
        y=speech, sr=RATE, n_mfcc=13, n_fft=400, hop_length=160
    )
    # Preserve the order of sounds while allowing different speaking speeds.
    source = np.linspace(0, 1, mfcc.shape[1])
    target = np.linspace(0, 1, 24)
    return np.concatenate([np.interp(target, source, row) for row in mfcc])


def train(args):
    if args.model.exists():
        raise ValueError("Model exists. Choose a new path with --model.")

    samples = []
    labels = []
    for label in (*WORDS, "unknown"):
        count = args.clips if label != "unknown" else 2 * args.clips
        for index in range(count):
            while True:
                prompt = f"Say '{label}' once."
                if label == "unknown":
                    prompt = (
                        "Let the mic record room noise."
                        if index % 2 == 0
                        else "Say a different word, such as 'start' or 'clothes'."
                    )

                log(f"\n[{index + 1}/{count}] {prompt}")
                input("Press Enter when ready...")
                log("Recording now")
                try:
                    audio = capture(args, seconds=2)
                    sample = features(audio, allow_quiet=(label == "unknown"))
                except (ValueError, RuntimeError) as exc:
                    log(f"Retry this clip: {exc}")
                    continue

                samples.append(sample)
                labels.append(label)
                break

    model = make_pipeline(
        StandardScaler(),
        SVC(probability=True, class_weight="balanced", random_state=42),
    )
    model.fit(np.stack(samples), labels)
    joblib.dump(model, args.model)
    log(f"Saved keyword model to {args.model}")


def predict(model, audio):
    scores = model.predict_proba(features(audio).reshape(1, -1))[0]
    index = int(np.argmax(scores))
    return str(model.classes_[index]), float(scores[index])


def listen(args):
    # Load only a model file you generated and trust.
    model = joblib.load(args.model)
    profile = np.load(args.profile, allow_pickle=False)
    norm = np.linalg.norm(profile)
    if profile.shape != (256,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid speaker profile. Run voice.py enroll first.")
    profile = profile / norm

    torch.set_num_threads(2)
    from contextlib import redirect_stdout

    with redirect_stdout(sys.stderr):
        encoder = VoiceEncoder(device="cpu")

    log("Ready. Say 'Jarvis' and wait for the command prompt.")
    while True:
        try:
            wake_audio = capture(args)
            wake, wake_score = predict(model, wake_audio)
            log(f"Wake prediction: {wake} ({wake_score:.3f})")
            if wake != "jarvis" or wake_score < args.keyword_threshold:
                continue

            log("Say command now: open, close, or rest.")
            command_audio = capture(args, seconds=2.5)
            command, command_score = predict(model, command_audio)
            log(f"Command prediction: {command} ({command_score:.3f})")
            if command not in COMMANDS or command_score < args.keyword_threshold:
                continue

            full_audio = np.concatenate((wake_audio, command_audio))
            voice_score = float(np.dot(embedding(full_audio, encoder), profile))
            passed = np.isfinite(voice_score) and voice_score >= args.threshold
            log(f"Speaker score: {voice_score:.3f}, accepted={passed}")

            if args.mode == "run" and passed:
                print(json.dumps({
                    "type": "voice_command",
                    "command": command,
                    "speaker_score": voice_score,
                    "timestamp": time.time(),
                }), flush=True)
        except (ValueError, RuntimeError) as exc:
            log(f"Rejected: {exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "test", "run"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rate", type=int, default=48000)
    parser.add_argument("--clips", type=int, default=20)
    parser.add_argument("--model", type=Path, default=ROOT / "keywords.joblib")
    parser.add_argument("--profile", type=Path, default=ROOT / "speaker.npy")
    parser.add_argument("--keyword-threshold", type=float, default=0.70)
    parser.add_argument("--threshold", type=float, default=0.80)
    args = parser.parse_args()

    if args.clips < 5:
        parser.error("--clips must be at least 5")
    if not 0 < args.keyword_threshold <= 1 or not 0 < args.threshold <= 1:
        parser.error("Thresholds must be in (0, 1].")

    if args.mode == "train":
        train(args)
    else:
        listen(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Stopped.")
