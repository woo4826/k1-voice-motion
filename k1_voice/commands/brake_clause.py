"""Bridge an explicit unfinished stop to a promptly spoken in-place turn."""
from dataclasses import dataclass
import re

from .conversational_motion import BRAKE, BRAKE_FIRST, INTRO, QUOTES
from .direct_motion import direct_motion
from .intent import Intent, compact

MAX_GAP_S = .60
MAX_DECODE_S = 3.00
TIME_EPSILON = 1e-7

LEAD = re.compile(
    rf"{BRAKE_FIRST}(?:{BRAKE}|(?:멈추고|정지하고|서고)(?:나서|난후에?)|멈춰서(?:나서)?)"
)
IN_PLACE = re.compile(rf"{INTRO}(?:제|그|이)자리(?:에서|서|로)?")


def explicit_lead(text):
    return (
        bool(text) and not set(text) & QUOTES and not text.rstrip().endswith(("?", "？"))
        and LEAD.fullmatch(compact(text)) is not None
    )


@dataclass(frozen=True)
class OpenBrakeClause:
    parent_id: int
    generation: int
    last_voiced_s: float
    opened_s: float
    voice_source: str | None
    revision: int

    @classmethod
    def from_message(cls, message, generation, wall_s):
        return cls(message["id"], generation, message["last_voiced_s"], wall_s,
                   message.get("voice_source"), message.get("revision",1))

    @property
    def onset_limit_s(self):
        return self.last_voiced_s + MAX_GAP_S

    def attach(self, message, generation, wall_s):
        if self.generation != generation:
            return None, "generation_changed"
        if self.voice_source != message.get("voice_source"):
            return None, "source_changed"
        if message["id"] != self.parent_id+1:
            return None, "not_next_utterance"
        onset = message["onset_s"]
        if onset < self.last_voiced_s-TIME_EPSILON or onset > self.onset_limit_s+TIME_EPSILON:
            return None, "onset_outside_window"
        if wall_s-onset > MAX_DECODE_S+TIME_EPSILON:
            return None, "decode_deadline"
        raw = message.get("asr_raw", message["transcript"])
        if raw.rstrip().endswith(("?", "？")) or set(raw) & QUOTES or not IN_PLACE.match(compact(raw)):
            return None, "independent_or_incomplete_clause"
        goal = direct_motion(raw)
        if (goal is None or goal.kind != "turn" or any(goal.velocity[:2])
                or (message["transcript"] != raw and message["transcript"] == "정지")):
            return None, "independent_or_incomplete_clause"
        return Intent("brake_then_turn", goal.velocity), "linked"


def expiry(opened, next_onset, pcm_end, wall_s):
    """Close after the onset deadline or after a detected follower overruns ASR."""
    limit = opened["last_voiced_s"] + MAX_GAP_S
    if next_onset is not None and next_onset <= limit + TIME_EPSILON:
        return "decode_deadline" if wall_s-next_onset > MAX_DECODE_S + TIME_EPSILON else None
    return "silence" if pcm_end > limit + TIME_EPSILON else None
