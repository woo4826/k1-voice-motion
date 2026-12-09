# K1 Voice Motion

Send Korean commands to a simulated ROBOTIS K1 Rev.2. The controller resolves each command against the current robot state and records the resulting MuJoCo trajectory. Local speech recognition is optional.

**Arm-switch demo.** “지금 왼팔만 위로 들어 줘” → “아니, 오른팔만 위로 올려 줘” → “기본 자세를 다시 잡아 줘.” [Korean command timeline](examples/f4-switch/timeline.json) · [System architecture](docs/architecture.md)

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

### Try your own command or audio

- Run `python -m k1_voice text "왼팔 상박 위로 살짝 올려"` for a single exact command.
- For your own audio, run `python -m k1_voice setup --asr faster` on Ubuntu or `python -m k1_voice setup --asr mlx` on Apple Silicon. These commands download the pinned speech model and verify its weights. `wav` accepts a local 16 kHz mono PCM16 file, and `mic` supports optional live input. [Usage and output guide](docs/usage.md) · [Model sources](THIRD_PARTY.md#음성-모델)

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
examples/           Exact-text demo timelines
docs/               Architecture, usage, and evaluation
```

[Architecture](docs/architecture.md) · [Improvement guide](docs/improvement.md) · [Third-party notices](THIRD_PARTY.md)
