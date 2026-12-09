# K1 Voice Motion

Control a simulated ROBOTIS K1 Rev.2 with Korean commands. A new command can replace an active motion, and the run records what the robot actually did in MuJoCo.

[Demo](#demo) · [Architecture](#architecture) · [Quick start](#quick-start) · [Test with your own voice](#test-with-your-own-voice)

## Demo

**Left arm → right arm → standing.** Korean TTS asks K1 to lift its left arm, switches the request to the right arm while the first movement is active, and then returns it to the default pose. The subtitles show the input and the elapsed time of the recorded MuJoCo run.

https://github.com/user-attachments/assets/d5d9e611-5df2-4b73-b4ed-f4f1954452f2

[Download the MP4 with audio](https://raw.githubusercontent.com/woo4826/k1-voice-motion/main/examples/f4-switch/arm-switch-demo.mp4) · [Replay the exact-text command timeline](examples/f4-switch/timeline.json)

## Architecture

```mermaid
flowchart TD
    File["Recorded WAV<br/>human speech or TTS"]
    Mic["Live microphone"]
    Text["Exact-text command or timeline"]
    ASR["Local Whisper<br/>timestamped transcript"]
    Command["Korean command supervisor<br/>resolve targets and replace active motions"]
    Control["K1 motion controller<br/>posture and walk policy"]
    Sim["K1 Rev.2 in MuJoCo"]
    Check["Decision log and measured trajectory"]
    File --> ASR
    Mic --> ASR
    ASR --> Command
    Text --> Command
    Command --> Control
    Control --> Sim
    Sim -. body pose and contacts .-> Control
    Command --> Check
    Sim --> Check
```

- The [audio frontend](k1_voice/audio.py) transcribes audio locally. Exact-text input starts at the command supervisor and isolates motion execution from speech recognition.
- The [supervisor](k1_voice/commands/supervisor.py) handles correction and cancellation. The [simulator loop](k1_voice/sim/runner.py) uses measured state to advance or stop the motion.
- The run records ASR output, accepted or cancelled commands, and measured body and joint positions. [System details](docs/architecture.md) · [How to read run logs](docs/usage.md#출력-읽기)

## Quick start

Run from the project root with Git and Python 3.12. `setup` downloads and verifies pinned K1 simulation assets. The text demos run in MuJoCo without a microphone, camera, or physical robot. [K1 asset source](https://github.com/ROBOTIS-GIT/ai_sapiens/tree/0f1ca21e657c27aacd8a84d9ad3f1c7284c1aa03)

### Apple Silicon macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mac.txt
python -m k1_voice setup
python -m k1_voice demo f4-left --out artifacts/left-demo
python -m k1_voice verify f4-left artifacts/left-demo
```

### Ubuntu

`uv` can provision Python 3.12 and create the environment. [Install uv](https://docs.astral.sh/uv/getting-started/installation/) · [uv Python guide](https://docs.astral.sh/uv/guides/install-python/)

```bash
sudo apt install git
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
python -m pip install -r requirements-ubuntu.txt
python -m k1_voice setup
python -m k1_voice demo m4-bow --out artifacts/bow-demo
python -m k1_voice verify m4-bow artifacts/bow-demo
```

## Test with your own voice

After the quick start, install the speech model with `python -m k1_voice setup --asr mlx` on Apple Silicon or `python -m k1_voice setup --asr faster` on Ubuntu. Say a short Korean command, such as “왼팔 들어” or “멈춰”.

**Play back a recording.** Convert your own speech to 16 kHz mono PCM16 WAV.

```bash
ffmpeg -i my-recording.m4a -ar 16000 -ac 1 -c:a pcm_s16le command.wav
python -m k1_voice wav command.wav --out artifacts/recorded-voice
```

**Use a live microphone.** List inputs first, then replace `0` with the device number you want to use.

```bash
python -m k1_voice devices
python -m k1_voice mic --device 0 --seconds 30 --out artifacts/live-voice
```

Live mode applies results that arrive within one second of the end of an utterance. On a slower CPU, WAV replay is the easier way to check recognition. The video above uses TTS, and the live commands are for trying your own microphone. [Usage and timing details](docs/usage.md#wav와-마이크) · [Speech model sources](THIRD_PARTY.md#음성-모델)

## Text demos

| Scenario | Demo ID | Command timeline |
|---|---|---|
| Left half-turn → short step → stand | `f4-left` | [Timeline](examples/f4-left/timeline.json) |
| Right half-turn → small right-arm raise → stand | `m4-right` | [Timeline](examples/m4-right/timeline.json) |
| Left arm → right arm only → reset | `f4-switch` | [Timeline](examples/f4-switch/timeline.json) |
| Crouch → bow → stand | `m4-bow` | [Timeline](examples/m4-bow/timeline.json) |

## Verification

`verify` checks measured movement, joint angles, stability, and unexpected goals or falls. The four exact-text timelines exercise 12 motions. [Validation and failure cases](docs/validation.md)

## Developer notes

```text
k1_voice/audio.py     PCM input, speech endpointing, and local ASR
k1_voice/commands/    Korean command interpretation and preemption
k1_voice/sim/        K1 controller, MuJoCo execution, and body traces
examples/            Demo video and exact-text timelines
docs/               Architecture, usage, and evaluation
```

[Improvement guide](docs/improvement.md) · [Third-party notices](THIRD_PARTY.md)
