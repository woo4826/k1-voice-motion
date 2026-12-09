"""Recover a missing action before accepting a direction-only answer."""
import re

from .direction_reply import direction_reply
from .intent import Intent, SIDE_QUESTION, TURN_QUESTION, compact, turn_rate
from .movement_language import DIRECTION_QUESTION, directional_velocity
from .semantic import GENERAL_QUESTION

UNKNOWN_ACTION = Intent("clarify", question="어느 방향으로 어떤 동작을 할까요?")
ALLOW_TEXT = re.compile(r"[가-힣\s,.!，。！?？]+")
REQUEST_END = (r"(?:줘요?|주세요|주실래요?|줄래요?|줄수있어(?:요)?|줄수있을까요|"
               r"봐요?|보세요|보자|볼래요?|봅시다|보렴|주렴|주면돼(?:요)?|주면좋겠어(?:요)?|"
               r"라|요|주십시오|주겠어(?:요)?)?")
TURN_VERB = r"(?:돌아|회전해|돌려|틀어|꺾어)"
CLEAR_TURN = re.compile(TURN_VERB + REQUEST_END + r"$|(?:돌자|돕시다|도세요|돌까요|돌죠|회전하자|회전하세요|회전하라고)$")
SHORT_TURN = re.compile(r"(?:그냥|이제|좀|다시|응|아니)?" + TURN_VERB + REQUEST_END)
SHORT_WALK = re.compile(r"(?:그냥|이제|좀|다시|응|아니)?(?:걸어|걸어가|이동해|가)" + REQUEST_END)
# With interrogative punctuation a bare verb can repeat the offered choice.
# A marked request ("걸어 줄래?") still uses the normal short-answer grammar.
ECHO_VERB = re.compile(r"(?:그냥|이제|좀|다시|응|아니)?(?:돌아|회전해|돌려|틀어|꺾어|걸어(?:가)?|이동해|가)(?:요)?")
ACTION_NOUN = r"(?:걷는|걸어가는|가는|도는|회전하는|이동하는)(?:거|것)"
ECHO_NOMINAL = re.compile(r"(?:그러니까|그럼|지금|다시|결국)?(?:" + ACTION_NOUN
                          + r"(?:야|예요|인가요|지|죠)?(?:아니면|혹은)?)?" + ACTION_NOUN
                          + r"(?:야|예요|인가요|지|죠|맞아(?:요)?)")
AXES = {"오른쪽":"오른쪽","오른편":"오른쪽","우측":"오른쪽","왼쪽":"왼쪽","왼편":"왼쪽","좌측":"왼쪽",
        "앞":"앞","앞쪽":"앞","뒤":"뒤","뒤쪽":"뒤"}
GENERIC_REQUEST = re.compile(r"(?:(?:이제|일단|그럼|그냥))?(?P<side>오른쪽|왼쪽|오른편|왼편|좌측|우측|앞쪽?|뒤쪽?)(?:으?로)(?:는)?(?:좀|한번|그냥)?(?:해" + REQUEST_END + r"|하자|해주세요|부탁해요?)")
SAVED = {side: Intent("clarify", target=side, question=f"{side}{'으로' if side in ('오른쪽','왼쪽','앞') else '로'} 걸을까요, 돌까요?")
         for side in set(AXES.values())}


def clarify_action(text, action, pending):
    if not text or not ALLOW_TEXT.fullmatch(text):
        return None
    words = compact(text)
    waiting = pending in (UNKNOWN_ACTION, GENERAL_QUESTION) or pending in SAVED.values()
    if (pending is None or waiting) and action.kind in ("ignore", "clarify"):
        requested = GENERIC_REQUEST.fullmatch(words)
        if requested and not text.rstrip().endswith(("?", "？")):
            return SAVED[AXES[requested["side"]]], "clarify_action_for_direction"
    answer = direction_reply(text)
    marked_question = text.rstrip().endswith(("?", "？"))
    echo = (answer == "" or ECHO_NOMINAL.fullmatch(words)
            or (marked_question and ECHO_VERB.fullmatch(words)))
    if echo and (waiting or pending is None or pending in (SIDE_QUESTION, DIRECTION_QUESTION, TURN_QUESTION)):
        # A question supplies no new slot. Preserve an established walk/turn or
        # ask for the action if none has been requested.
        return pending or UNKNOWN_ACTION, "clarify_action_echo"
    if waiting:
        choice = AXES.get(answer)
        if choice:
            return SAVED[choice], "clarify_action_for_direction"
        side = pending.target if pending in SAVED.values() else None
        if SHORT_WALK.fullmatch(words):
            return (Intent("move", directional_velocity(side)) if side else DIRECTION_QUESTION), "clarified_walk"
        if SHORT_TURN.fullmatch(words):
            if side in ("오른쪽","왼쪽"):
                return Intent("turn",(0.,0.,turn_rate(1 if side=="왼쪽" else -1))), "clarified_turn"
            return TURN_QUESTION, "clarified_turn"
    # Other explicit commands and the default turn in place already have a final
    # action. Only a tentative request for a missing turning direction is revised.
    if action == TURN_QUESTION and not CLEAR_TURN.search(words) and words not in ("회전","방향전환"):
        return UNKNOWN_ACTION, "clarify_unconfirmed_action"
    return None
