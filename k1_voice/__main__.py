"""Run Korean direct commands and local audio against the K1 simulator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import tempfile
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np

from .assets import ROOT, fetch_robot, fetch_model
from .audio import Endpoint, RATE, FRAME, FRAME_S, decoder, wav_frames


EXAMPLES = ROOT / 'examples'
CASES = ('f4-left', 'm4-right', 'f4-switch', 'm4-bow')


def output_path(path, mode):
    if path:
        result = path.expanduser().resolve()
        result.mkdir(parents=True, exist_ok=False)
        return result
    area = ROOT / 'artifacts'
    area.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f'{mode}-', dir=area))


def read_result(folder):
    path = folder / 'physics.json'
    result = json.loads(path.read_text())
    print(f'{result["state"]} · {result["samples"]} body samples · {folder}')
    if result['fall']:
        raise RuntimeError(f'The simulated body fell. See {path}.')


def utterance(index, text, onset, last_voiced, endpoint, decoded):
    return dict(kind='utterance', id=index, revision=1, transcript=text, asr_raw=text,
                onset_s=onset, last_voiced_s=last_voiced, endpoint_s=endpoint, decoded_s=decoded)


def decode_wav(path, out, transcribe):
    gate = Endpoint()
    events = []
    with (out / 'asr.jsonl').open('w') as log:
        for frame, duration in wav_frames(path):
            segment = gate.feed(frame, duration)
            if segment is None:
                continue
            start = time.monotonic()
            text = transcribe(np.frombuffer(segment.pcm, dtype='<i2').astype(np.float32) / 32768)
            elapsed = time.monotonic() - start
            log.write(json.dumps(dict(text=text, onset_s=segment.onset, last_voiced_s=segment.last_voiced,
                endpoint_s=segment.endpoint, inference_s=elapsed,
                pcm_sha256=hashlib.sha256(segment.pcm).hexdigest()), ensure_ascii=False) + '\n')
            print(f'{segment.endpoint:.2f}s · {text}', flush=True)
            if text:
                event = utterance(len(events) + 1, text, segment.onset, segment.last_voiced,
                                    segment.endpoint, segment.endpoint)
                events.append(dict(event, at_s=segment.endpoint))
    if not events:
        raise ValueError('No Korean utterances were decoded from this WAV.')
    # The WAV route uses the sample clock, and logs inference time separately.
    horizon = max(duration, events[-1]['at_s'] + 3.0)
    return horizon, events


def mic(args, out, transcribe):
    import sounddevice as sd

    pending = queue.Queue(maxsize=125)
    overrun = False
    gate = Endpoint()

    def received(data, frames, _timing, status):
        nonlocal overrun
        if status or frames != FRAME:
            overrun = True
            return
        try:
            pending.put_nowait(bytes(data))
        except queue.Full:
            overrun = True

    with (out / 'plant.log').open('w') as backend, (out / 'asr.jsonl').open('w') as log:
        proc = subprocess.Popen([sys.executable,'-m','k1_voice','_plant','--out',str(out),
                                '--seconds',str(args.seconds+4.0)],
                                stdin=subprocess.PIPE, stdout=backend, stderr=subprocess.STDOUT, text=True,
                                start_new_session=True)
        def send(payload):
            if proc.poll() is None:
                proc.stdin.write(json.dumps(payload,ensure_ascii=False)+'\n')
                proc.stdin.flush()
        started = False
        try:
            deadline = time.monotonic() + 45
            while not (out / 'ready.json').is_file():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'MuJoCo did not become ready. See {out / "plant.log"}.')
                time.sleep(.03)
            with sd.RawInputStream(samplerate=RATE,blocksize=FRAME,channels=1,dtype='int16',
                                   device=args.device,callback=received):
                origin = time.monotonic()
                send(dict(kind='start',monotonic=origin,semantic=False,semantic_profile='movement',
                          movement_distance=True,plant_after_pivot=True,plant_after_walk=True))
                started = True
                elapsed, serial = 0.0, 0
                print('READY · microphone input · Ctrl+C stops the session.', flush=True)
                while proc.poll() is None and time.monotonic() < origin + args.seconds:
                    if overrun:
                        raise RuntimeError('Microphone could not keep up. The simulated motion stopped.')
                    try:
                        frame = pending.get(timeout=.20)
                    except queue.Empty:
                        continue
                    elapsed += FRAME_S
                    segment = gate.feed(frame,elapsed)
                    if segment is None:
                        continue
                    serial += 1
                    text = transcribe(np.frombuffer(segment.pcm,dtype='<i2').astype(np.float32)/32768)
                    now = time.monotonic()-origin
                    timely = now - segment.endpoint < 1.0 and not overrun and now < args.seconds
                    log.write(json.dumps(dict(text=text,first=segment.onset,endpoint=segment.endpoint,
                        decoded=now,published=bool(text and timely)),ensure_ascii=False)+'\n')
                    log.flush()
                    if text and timely:
                        send(utterance(serial,text,segment.onset,segment.last_voiced,segment.endpoint,now))
                    if not timely:
                        send(dict(kind='abort',source='asr_timeout'))
                    print(text or '…',flush=True)
        except KeyboardInterrupt:
            print('Stopping MuJoCo.', flush=True)
        finally:
            if started:
                try:
                    send(dict(kind='disconnect',source='panel'))
                except BrokenPipeError:
                    pass
            elif proc.poll() is None:
                proc.terminate()
            proc.stdin.close()
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=6)
        if proc.returncode:
            raise RuntimeError(f'MuJoCo exited with code {proc.returncode}. See {out / "plant.log"}.')


def options():
    if sys.argv[1:2] == ['_plant']:
        worker = argparse.ArgumentParser(description='Run the live MuJoCo worker.')
        worker.add_argument('--seconds', type=float, required=True)
        worker.add_argument('--out', type=Path, required=True)
        return worker.parse_args(sys.argv[2:], namespace=argparse.Namespace(command='_plant'))
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('setup',help='Fetch and verify the ROBOTIS assets and an optional local ASR model')
    setup.add_argument('--asr',choices=('mlx','faster'))
    commands.add_parser('devices',help='List audio inputs without opening a microphone')
    judge = commands.add_parser('verify',help='Check an example run using measured body movement')
    judge.add_argument('case',choices=CASES)
    judge.add_argument('run',type=Path)
    demo = commands.add_parser('demo',help='Replay a published exact transcript through physical MuJoCo')
    demo.add_argument('case',choices=CASES)
    text = commands.add_parser('text',help='Try one direct Korean command in MuJoCo')
    text.add_argument('utterance')
    audio = commands.add_parser('wav',help='Decode a local PCM WAV and replay the resulting commands')
    audio.add_argument('input',type=Path)
    live = commands.add_parser('mic',help='Start microphone capture explicitly')
    live.add_argument('--seconds',type=float,default=60.0)
    live.add_argument('--device',type=int)
    for command in (audio,live):
        command.add_argument('--backend',choices=('mlx','faster'),
            default='mlx' if platform.system()=='Darwin' and platform.machine()=='arm64' else 'faster')
        command.add_argument('--model',type=Path)
        command.add_argument('--compute-device',choices=('cpu','cuda'),default='cpu')
    for command in (demo,text,audio,live):
        command.add_argument('--out',type=Path)
    return cli.parse_args()


def main():
    args = options()
    if args.command == 'setup':
        fetch_robot()
        if args.asr:
            fetch_model(args.asr)
        print('Local assets verified.')
        return
    if args.command == 'devices':
        import sounddevice
        print(sounddevice.query_devices())
        return
    if args.command == 'verify':
        from .checks import verify
        result = verify(args.run, args.case)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['complete'] else 1
    if args.command == '_plant':
        from .sim.runner import run
        run(args.out, args.seconds)
        return
    out = output_path(args.out, args.command)
    if args.command == 'mic':
        if not 2 <= args.seconds <= 900:
            raise ValueError('Microphone duration must be between 2 and 900 seconds.')
        mic(args, out, decoder(args.backend, args.model, args.compute_device))
        read_result(out)
        return

    if args.command == 'demo':
        prepared = json.loads((EXAMPLES / args.case / 'timeline.json').read_text())
        duration, events = prepared['duration_s'], prepared['events']
    elif args.command == 'text':
        event = utterance(1, args.utterance, .75, 1., 1.2, 1.2)
        duration, events = 11., [dict(event, at_s=1.2)]
    else:
        duration, events = decode_wav(args.input, out, decoder(args.backend, args.model, args.compute_device))
    from .sim.runner import run
    run(out, duration, events)
    read_result(out)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
