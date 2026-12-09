"""Development-only raw scope guard: a terminal statement about trying a movement."""
import re
ATTEMPT_ABILITY_END = re.compile(
    r"(?:걸어가|걸어|가|이동해|움직여|옮겨|비켜|돌아|틀어|꺾어)볼수"
    r"(?:있|없)(?:어(?:요)?|습니다|나요|을까(?:요)?|죠|겠(?:어|어요)|습니까)$"
)
def terminal_attempt_capability(raw):
    words = re.sub(r"[^가-힣]", "", raw)
    return bool(ATTEMPT_ABILITY_END.search(words))
