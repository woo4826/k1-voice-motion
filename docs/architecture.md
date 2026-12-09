# System Architecture

![K1 Voice Motion pipeline from speech or exact text to the command supervisor, motion controller, MuJoCo feedback, and run evidence.](voice-to-motion.svg)

Local speech recognition supplies timestamped transcripts to the command supervisor. The supervisor resolves the motion target for the controller. MuJoCo pose, joint state, and foot contacts feed back into command execution. [Arm-switch timeline](../examples/f4-switch/timeline.json)

The [audio frontend](../k1_voice/audio.py) processes 16 kHz mono PCM in 20 ms frames and closes an utterance after 180 ms of silence. WAV replay uses the audio sample clock and logs inference duration separately. Live input sends timestamped events to a separate simulation process. Exact-text replay enters at the command supervisor and isolates motion execution from recognition errors. [Runtime entry point](../k1_voice/__main__.py)

The [command supervisor](../k1_voice/commands/supervisor.py) resolves the active target and handles replacement commands. The [simulation loop](../k1_voice/sim/runner.py) combines ROBOTIS's `walk_default` policy with posture control. Short translations and half-turns monitor measured displacement or yaw to trigger a stop. [Position and heading limits](../k1_voice/sim/movement_distance.py)

The runs log transcripts in `asr.jsonl`, command decisions in `decisions.jsonl`, and simulated body and joint measurements in `trajectory.csv` and `trajectory.npz`. [Usage](usage.md) · [Validation](validation.md)

## References in the design

The runtime uses the pinned K1 model and `walk_default` policy from ROBOTIS AI Sapiens. ROBOTIS's Sim2Sim documentation shows the joint-command and state-feedback boundary. [Pinned K1 source](https://github.com/ROBOTIS-GIT/ai_sapiens/tree/0f1ca21e657c27aacd8a84d9ad3f1c7284c1aa03) · [ROBOTIS Sim2Sim](https://docs.robotis.com/docs/systems/aisapiens/development_guide/sim2sim/#architecture)

The transcript handoff draws on offline speech-to-command examples. SayTap and Language to Rewards informed the use of an intermediate motion target. [TurtleBot voice command mapper](https://github.com/arynfs/Voice-Controlled-Bot-Using-ROS2/blob/356b839b9b812b5ab794defe8ed62c2207f0718c/src/voice_cmd_bot/voice_cmd_bot/command_mapper.py) · [fast_whisper_ROS2](https://github.com/hucebot/fast_whisper_ROS2/blob/b60c03d3000d940340048ad5132d00585ba8b50c/whisper_online_mic.py) · [EPFL PAWS](https://github.com/EPFL-AI-Team/PAWS-speech-to-ros) · [SayTap](https://proceedings.mlr.press/v229/tang23a.html) · [Language to Rewards](https://language-to-reward.github.io/)
