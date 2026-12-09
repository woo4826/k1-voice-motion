"""Identify an instruction to keep the current pivot; never pick a new direction."""
import math
import re

# The complete utterance must end with a turning request. Here an unqualified
# "더" prolongs the action. "더 빨리", counts or a different heading do not match.
OPENING = r"(?:(?:이제|지금|그냥|일단|응|그래))*"
TOPIC = r"(?:회전|도는)?방향(?:은|을)?"
SAME_DIRECTION = rf"(?:{TOPIC}(?:바꾸지말고|안바꿀게(?:요)?|그대로두고))"
TURNING = r"(?:돌던|도는|돌고있던|돌고있는|회전하던|회전하는)"
FORMER = rf"(?:(?:지금|방금)?{TURNING}(?:대로|(?:방향|쪽)(?:으로|은|을)?(?:그대로)?))"
REFERENCE = rf"(?:{FORMER}|지금처럼|이대로|그대로|그렇게|(?:그|같은)(?:방향|쪽)(?:으로|을|은)?(?:그대로)?)(?:만)?"
CONTINUE = r"(?:계속(?:해서)?|쭉|조금더|더)"
PREDICATE = r"(?:돌아|회전해)(?:봐요?|보세요|보자|주세요|줘요?|줄래요?|주시겠어요?|요)?"
COMMAND = re.compile(rf"{OPENING}(?:{SAME_DIRECTION})?(?:(?:{REFERENCE}|{CONTINUE}){{1,4}}){PREDICATE}")
TEXT = re.compile(r"[가-힣\s,，.。!?！？]+")
REQUEST_QUESTION = re.compile(r"(?:줄래요?|주시겠어요?)[?？]$")


def requests_current_pivot(text, requested, applied):
    if not text or len(text) > 120 or not TEXT.fullmatch(text):
        return False
    for velocities in (requested, applied):
        x, y, yaw = velocities
        if not all(math.isfinite(v) for v in velocities) or abs(x) > 1e-8 or abs(y) > 1e-8 or abs(yaw) < .12:
            return False
    if requested[2] * applied[2] <= 0:
        return False
    if text.rstrip().endswith(("?", "？")) and not REQUEST_QUESTION.search(text.rstrip()):
        return False
    words = re.sub(r"[\s,，.。!?！？]", "", text)
    return COMMAND.fullmatch(words) is not None
