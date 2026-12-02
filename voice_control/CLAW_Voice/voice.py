#!/usr/bin/env python3
"""Offline, phrase-gated voice command prototype. stdout is JSONL events."""
import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def command_from_text(text):
    words = text.lower().strip().split()
    return words[1] if len(words) == 2 and words[0] == 'jarvis' and words[1] in {'rest', 'open', 'close'} else None


def accepted(command, score, threshold, confidence, minimum_confidence):
    return (command is not None and math.isfinite(score) and score >= threshold
            and confidence >= minimum_confidence)


def log(message):
    print(message, file=sys.stderr, flush=True)


def capture(args, seconds=None):
    """Native-rate capture; resample to 16 kHz, mono float32. Fail on overflow."""
    import numpy as np
    import sounddevice as sd
    from scipy.signal import resample_poly
    import webrtcvad
    rate = args.rate or int(sd.query_devices(args.device, 'input')['default_samplerate'])
    if rate % 100:
        raise ValueError('Choose a microphone rate divisible by 100, e.g. --rate 48000')
    sd.check_input_settings(device=args.device, channels=1, samplerate=rate, dtype='int16')
    n = rate * 30 // 1000
    divisor = math.gcd(rate, 16000)
    vad = webrtcvad.Vad(2)
    prefix = deque(maxlen=10)
    frames = []
    active = False
    quiet = 0
    voiced = deque(maxlen=5)
        # Warm up the resampler before opening the microphone.
    resample_poly(
        np.zeros(n, dtype=np.float32),
        16000 // divisor,
        rate // divisor,
    )
    with sd.InputStream(
        device=args.device,
        channels=1,
        samplerate=rate,
        dtype='int16',
        blocksize=0,
        latency='high',
    ) as stream:
        while True:
            block, overflow = stream.read(n)
            if overflow:
                raise RuntimeError('Audio overflow: discarding request; check CPU load/audio device')
            frame = resample_poly(block[:, 0].astype(np.float32) / 32768, 16000 // divisor, rate // divisor).astype(np.float32)
            if seconds is not None:
                frames.append(frame)
                if len(frames) * .03 >= seconds:
                    return np.concatenate(frames)
                continue
            pcm = (np.clip(frame, -1, 1) * 32767).astype('<i2').tobytes()
            speech = vad.is_speech(pcm, 16000)
            if not active:
                prefix.append(frame)
                voiced.append(speech)
                if sum(voiced) >= 3:
                    active = True
                    frames = list(prefix)
            else:
                frames.append(frame)
                quiet = 0 if speech else quiet + 1
                if quiet >= 30:  # 900 ms pause ends an utterance
                    return np.concatenate(frames)
                if len(frames) >= 267:  # reject, never act on a truncated utterance
                    raise RuntimeError('Utterance exceeded eight seconds; repeat one command')


def embedding(audio, encoder, minimum=.7):
    import numpy as np
    from resemblyzer import preprocess_wav
    if np.mean(np.abs(audio) >= .99) > .02:
        raise ValueError('Audio is clipping; lower microphone gain')
    clean = preprocess_wav(audio, source_sr=16000)
    if len(clean) < minimum * 16000:
        raise ValueError('Too little speech; speak clearly and a little more slowly')
    value = encoder.embed_utterance(clean)
    norm = np.linalg.norm(value)
    if not np.isfinite(value).all() or norm < 1e-8:
        raise ValueError('Invalid voice embedding')
    return value / norm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['devices', 'enroll', 'test', 'run'])
    p.add_argument('--device', help='sounddevice input ID or unique name substring')
    p.add_argument('--rate', type=int, help='native microphone sample rate; default from device')
    p.add_argument('--threshold', type=float, default=.80, help='provisional cosine threshold, NOT probability')
    p.add_argument('--confidence', type=float, default=.75)
    p.add_argument('--profile', type=Path, default=ROOT / 'speaker.npy')
    p.add_argument('--model', type=Path, default=ROOT / 'models/vosk-model-small-en-us-0.15')
    args = p.parse_args()
    if args.device and args.device.isdigit():
        args.device = int(args.device)
    if not 0 < args.threshold <= 1 or not 0 <= args.confidence <= 1:
        p.error('threshold must be in (0,1]; confidence must be in [0,1]')
    import sounddevice as sd
    if args.mode == 'devices':
        print(sd.query_devices())
        return
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from resemblyzer import VoiceEncoder
    # Redirect initialization chatter so stdout remains machine-readable JSONL.
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        encoder = VoiceEncoder(device='cpu')
    if args.mode == 'enroll':
        if args.profile.exists():
            raise SystemExit('Profile already exists. Choose a new --profile or explicitly delete the old one.')
        prompts = [
            'Jarvis open. Jarvis close. Jarvis rest.',
            'This is my voice. I am using the hand control system.',
            'Jarvis rest. Jarvis open. Jarvis close.',
            'Please recognize my voice while I speak at a normal volume.',
            'Jarvis close. Jarvis rest. Jarvis open.',
            'I am recording my voice in the room where I will use the system.',
        ]
        vectors = []
        for prompt in prompts:
            while True:
                log('\nSay during the next six seconds: ' + prompt)
                input('Press Enter when ready...')
                log('Recording NOW')
                try:
                    vectors.append(embedding(capture(args, 6), encoder, minimum=2))
                    break
                except (ValueError, RuntimeError) as exc:
                    log(str(exc) + '; retry this clip.')
        profile = np.mean(vectors, axis=0)
        profile /= np.linalg.norm(profile)
        args.profile.parent.mkdir(parents=True, exist_ok=True)
        with args.profile.open('xb') as output:
            np.save(output, profile)
        args.profile.chmod(0o600)
        log(f'Enrolled. Saved local voice embedding: {args.profile}. Raw audio was not saved.')
        return
    if not args.profile.exists():
        raise SystemExit('Enroll the authorized speaker first: python voice.py enroll --device YOUR_ID')
    profile = np.load(args.profile, allow_pickle=False)
    if profile.shape != (256,) or not np.isfinite(profile).all() or np.linalg.norm(profile) < 1e-8:
        raise SystemExit('Invalid speaker profile; enroll again.')
    profile = profile / np.linalg.norm(profile)
    from vosk import Model, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)
    if not args.model.is_dir():
        raise SystemExit('Speech model missing; run python download_model.py')
    model = Model(str(args.model))
    log('Ready. Say Jarvis open / Jarvis close / Jarvis rest; pause afterward. Ctrl+C exits.')
    while True:
        try:
            audio = capture(args)
            start = time.monotonic()
            rec = KaldiRecognizer(model, 16000)
            rec.SetWords(True)
            # Full vocabulary avoids forcing arbitrary speech into three commands.
            rec.AcceptWaveform((np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes())
            result = json.loads(rec.FinalResult())
            text = result.get('text', '')
            command = command_from_text(text)
            words = result.get('result', [])
            confidence = min((w['conf'] for w in words), default=0)
            if command is None:
                log(f'Ignored transcript: {text!r}')
                continue
            score = float(np.dot(embedding(audio, encoder), profile))
            ok = accepted(command, score, args.threshold, confidence, args.confidence)
            log(f'{text!r}: voice={score:.3f}, ASR={confidence:.3f}, accepted={ok}, processing={time.monotonic()-start:.2f}s')
            if args.mode == 'test':
                print(json.dumps({'type': 'test', 'candidate': command, 'accepted': ok, 'speaker_score': score, 'asr_confidence': confidence}), flush=True)
            elif ok:
                print(json.dumps({'type': 'voice_command', 'command': command, 'speaker_score': score, 'timestamp': time.time()}), flush=True)
            # Stream is closed during inference, so old buffered commands cannot execute later.
        except (ValueError, RuntimeError) as exc:
            log(f'Rejected: {exc}')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log('Stopped.')
