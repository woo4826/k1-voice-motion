"""Bounded PCM utterances and local-only Korean ASR adapters."""
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import wave

import numpy as np

from .assets import MODELS, model_path, require_model


RATE = 16000
FRAME = 320
FRAME_S = FRAME / RATE
FRAME_BYTES = FRAME * 2


@dataclass(frozen=True)
class Utterance:
    pcm: bytes
    onset: float
    last_voiced: float
    endpoint: float


class Endpoint:
    """The experimentally used 180 ms silence endpoint and 140 ms onset context."""

    def __init__(self):
        self.preroll = deque(maxlen=7)
        self.frames = []
        self.onset = self.last_voiced = 0.0
        self.voiced = self.quiet = 0
        self.discarding = False

    def feed(self, frame, end):
        assert len(frame) == FRAME_BYTES
        normalized = np.frombuffer(frame, dtype='<i2').astype(np.float32) / 32768
        speech = float(np.sqrt(np.mean(normalized * normalized))) >= .009
        self.quiet = 0 if speech else self.quiet + 1
        if self.discarding:
            if self.quiet >= 9:
                self.discarding = False
            return None
        if not self.frames and not speech:
            self.preroll.append(frame)
            return None
        if not self.frames:
            self.onset = max(0.0, end - FRAME_S)
            self.frames.extend(self.preroll)
            self.preroll.clear()
        self.frames.append(frame)
        if speech:
            self.last_voiced = end
            self.voiced += 1
        if self.quiet >= 9:
            segment = Utterance(b''.join(self.frames), self.onset, self.last_voiced, end) if self.voiced >= 6 else None
            self.frames.clear()
            self.voiced = 0
            return segment
        if len(self.frames) >= 350:
            self.frames.clear()
            self.voiced = 0
            self.discarding = True
        return None


def wav_frames(path):
    with wave.open(str(path), 'rb') as audio:
        if audio.getparams()[:3] != (1, 2, RATE) or audio.getcomptype() != 'NONE':
            raise ValueError('Use uncompressed mono PCM16 WAV at 16 kHz.')
        endpoint = 0.0
        while raw := audio.readframes(FRAME):
            endpoint += FRAME_S
            yield raw.ljust(FRAME_BYTES, b'\0'), endpoint
    for _ in range(9):
        endpoint += FRAME_S
        yield bytes(FRAME_BYTES), endpoint


def decoder(backend, directory=None, device='cpu'):
    if directory is None:
        path = model_path(backend)
        require_model(backend, path)
    else:
        path = Path(directory).expanduser().resolve()
        if not (path / MODELS[backend][2]).is_file():
            raise ValueError(f'The requested directory does not contain {backend} weights.')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    if backend == 'mlx':
        import mlx_whisper
        def transcribe(samples):
            return mlx_whisper.transcribe(samples, path_or_hf_repo=str(path), language='ko',
                task='transcribe', temperature=0.0, condition_on_previous_text=False, verbose=None)['text'].strip()
    else:
        from faster_whisper import WhisperModel
        engine = WhisperModel(str(path), device=device, compute_type='int8', local_files_only=True)
        def transcribe(samples):
            segments, _ = engine.transcribe(samples, language='ko', task='transcribe', beam_size=3,
                temperature=0.0, condition_on_previous_text=False, vad_filter=False)
            return ' '.join(piece.text.strip() for piece in segments).strip()
    transcribe(np.zeros(RATE, dtype=np.float32))
    return transcribe
