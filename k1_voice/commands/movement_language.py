"""Interpret everyday Korean movement requests before broader voice fallback."""
import re

from .bounded_movement import bounded_request
from .direction_reply import direction_reply
from .natural_stop import DEFERRED_LIMIT, ends_movement, requests_stand
from .straight_travel import straight_request
from .ordinary_request_endings import POLITE_CONDITION, conditional_ending, match_request, non_immediate_scope, patterns
from .intent import HOLD, IGNORE, SIDE_QUESTION, STOP, STOP_LOCATION, TURN_QUESTION, Intent, compact, is_direct_stop, movement_is_nonrequest, resolve, sidestep, turn_rate


SHORT_MOVE_S = 1.35
SHORT_DIRECTION_QUESTION = Intent("clarify", question="어느 방향으로 조금 움직일까요?")
DIRECTION_QUESTION = Intent("clarify", question="어느 방향으로 이동할까요?")
EXTENT_QUESTION = Intent("clarify", question="얼마나 움직일지 추정하기 어려워요. 짧게 움직일까요?")
REPORTED = re.compile(r"(?:라고|이라고|라는|이라는|라던|하던데|하더라|하래|했다|했대|적혀|인용|자막|단어|들었|말했|봤어|거같아)")
KEEP_GOING = re.compile(r"(?:(?:아직은?|지금은?)?(?:정지하지|멈추지)(?:마(?:요|세요)?|말고)(?:그냥|그대로|지금처럼)?"
                        r"(?:계속(?:해서)?)?(?:가|걸어|움직여)?|(?:그대로|이대로|지금처럼|그속도로|가던대로|하던대로|계속)"
                        r"(?:가|걸어|가던길가|움직여|유지해|갑시다)?)(?:줘|주세요|요|세요|죠)?")
AXIS = r"앞(?:쪽)?|뒤(?:쪽)?|왼(?:쪽|편)?|오른(?:쪽|편)?|우측|좌측"
GO = (r"(?:(?:가|걸어가|걸어|이동해|움직여|옮겨|비켜)(?:줄래|주실래)(?:요)?|가라니까(?:요)?|"
      r"(?:가|가봐|가볼래|가보자|가보세요|가주세요|가세요|가줘|가자|가요|가죠|갑시다|걸어|걸어가|이동해|움직여|옮겨|비켜|와))")
TURN = r"(?:돌아|돌아봐|돌려|틀어|꺾어|돌아주세요|틀어주세요)"
SOFT = r"(?:아주조금만|조금만|조금|살짝만|살짝|좀만|짧게|잠깐만|잠깐)"
PREFACE = r"(?:(?:그럼|이제|지금|다시|우선|일단|그냥|지금부터))*"
AXIS_REQUEST = re.compile(rf"{PREFACE}(?P<short>{SOFT})?(?P<axis>{AXIS})(?:으?로|쪽으로)?"
                          rf"(?P<after_short>{SOFT})?(?:좀|(?:쭉|계속)(?={GO}))?(?P<go>{GO}|{TURN})?(?:봐|줘|주세요|이요|요|세요)?")
ORDINARY_REQUEST, ORDINARY_GUIDE = patterns(AXIS, SOFT)
# An explicit travel verb distinguishes an axis request from a bare place name.
TRAVEL_SIDE = re.compile(
    rf"(앞|뒤|뒷)편(?=\s*으로\s*(?:(?:{SOFT}|좀|쭉|계속)\s*)?(?:가|갔|걸|걷|비켜|옮겨|움직|이동))"
)
EXTENT = r"(?:\d+(?:발짝|걸음|초|센티|미터)|(?:한|두|세|네)(?:발짝|걸음|칸)|(?:끝|벽|저기|표시)까지)"
EXTENT_REQUEST = re.compile(rf"{PREFACE}(?:(?:{AXIS})(?:으?로)?)?{EXTENT}(?:만|쯤)?(?:{GO})?(?:봐|줘|요|세요)?")

TRAVEL_BAN = re.compile(
    rf"(?:(?:이제|지금은?|일단|아직은?|그냥|제발|더는))*"
    rf"(?:(?P<axis>{AXIS})(?:으?로)(?:는)?)?"
    r"(?:더는|더|계속|그냥)?(?:걸어가|가|걷|움직이|이동하|옮기|물러서)지(?:는)?"
    r"(?:(?P<replacement>말고.+)|(?P<permission>않아도(?:돼|되어|됩니다|괜찮[아다]))|마(?:세요|요)?|말아(?:줘|주세요|요)?)"
    r"(?:요)?"
)
NEGATED_STOP = re.compile(rf"(?:(?:걸음을|{STOP_LOCATION}|이제|지금은?|아직|좀))*"
                          r"(?:멈추지|정지하지)(?:는)?마(?:요|세요)?")


def resolve_movement_ban(text, applied, pending):
    """A negative request can cancel an existing translation in the named direction."""
    words = compact(text)
    if NEGATED_STOP.fullmatch(words) or (("멈추지" in words or "정지하지" in words) and KEEP_GOING.fullmatch(words)):
        return HOLD
    ban = TRAVEL_BAN.fullmatch(words)
    if not ban:
        return None
    if ban["replacement"]:
        if bounded_request(text):
            return resolve_movement(text, applied, pending)
        replacement = ban["replacement"].removeprefix("말고")
        return resolve_movement(replacement, applied, pending) or resolve(replacement, applied, pending)
    if ban["permission"]:
        return IGNORE
    x, y, _ = applied
    if ban["axis"]:
        axis_x, axis_y, _ = directional_velocity(ban["axis"])
        moving_toward = x * axis_x + y * axis_y > 0.
    else:
        moving_toward = bool(x or y)
    return STOP if moving_toward else IGNORE


def directional_velocity(axis):
    if axis.startswith("앞"):
        return (.40, 0., 0.)
    if axis.startswith("뒤"):
        return (-.28, 0., 0.)
    return sidestep(1 if axis.startswith(("왼", "좌")) else -1).velocity


def resolve_direction_answer(text, applied, pending):
    """Resolve a reply using the motion type and distance selected by the original question."""
    if pending not in (SIDE_QUESTION, TURN_QUESTION, SHORT_DIRECTION_QUESTION, DIRECTION_QUESTION):
        return None
    answer = direction_reply(text)
    if answer is None:
        return None
    if answer == "취소":
        return STOP
    if not answer or (pending in (SIDE_QUESTION, TURN_QUESTION) and answer in {"앞", "앞쪽", "뒤", "뒤쪽"}):
        return pending
    return resolve_movement(answer, applied, pending)


# A robot without a destination or event observation cannot execute these now.
# Only intercept an explicitly stop-shaped consequent to preserve existing route rules.
CONDITIONAL_PREFIX = re.compile(r"^([가-힣\s]{2,55}?(?:면|거든))[\s,，]+(.+)$")


def deferred_stop(text):
    match = CONDITIONAL_PREFIX.match(text.strip())
    if match:
        condition = compact(match[1])
        if condition not in POLITE_CONDITION and conditional_ending(condition):
            return requests_stand(match[2]) or is_direct_stop(compact(match[2]))
    words = compact(text)
    limit = DEFERRED_LIMIT.match(words)
    return bool(limit and (requests_stand(words[limit.end():]) or is_direct_stop(words[limit.end():])))


def resolve_movement(text, applied, pending):
    """Return a typed request only when the literal clause grounds the motion."""
    text = TRAVEL_SIDE.sub(lambda m: "앞쪽" if m[1] == "앞" else "뒤쪽", text)
    words = compact(text)
    if movement_is_nonrequest(text) or non_immediate_scope(text) or deferred_stop(text):
        return IGNORE
    if not words or REPORTED.search(words):
        return None
    straight = straight_request(text)
    if straight is not None:
        axis, continuing = straight
        target = directional_velocity(axis)
        if continuing:
            # Preserve the active timer and magnitude when the requested straight
            # heading already owns the body. A curve still needs a new zero-yaw target.
            vx, vy, yaw = applied
            if abs(yaw) < .001 and ((target[0] * vx > 0 and abs(vy) < .001)
                                    or (target[1] * vy > 0 and abs(vx) < .001)):
                return HOLD
        return Intent("move", target)
    bounded = bounded_request(text)
    if bounded:
        if bounded.requires_extent:
            return EXTENT_QUESTION
        # Reuse the existing short translation and keep an elliptical reply in its current context.
        words = "조금만" + bounded.direction + ("가" if bounded.has_verb else "")
    if KEEP_GOING.fullmatch(words):
        return HOLD
    if is_direct_stop(words) or requests_stand(text) or ends_movement(text, applied):
        return STOP
    if words in {"아니", "아냐", "아니야", "그게아니라"}:
        return IGNORE
    words = re.split(r"(?:가지|걷지|돌지|움직이지)?말고|대신|^아니(?:고)?|^아냐|^그게아니라", words)[-1]
    if is_direct_stop(words):
        return STOP
    if EXTENT_REQUEST.fullmatch(words):
        return EXTENT_QUESTION
    if re.fullmatch(rf"{PREFACE}(?:옆(?:쪽)?으로|옆걸음으로|어느쪽으로|아무쪽으로|한쪽으로)(?:{GO})?(?:줘|요|봐)?", words):
        return SIDE_QUESTION
    if re.fullmatch(rf"{PREFACE}(?:좀|조금|살짝)?(?:몸을)?{TURN}(?:봐|줘|요|세요)?", words):
        return TURN_QUESTION

    # A coordinated clause can request a brief move followed by an automatic stop.
    travel_link = r"(?:갔다가|가다가|가고나서|가고|걷다가)"
    stop_clause = r"(?:잠깐)?(?:(?:발|걸음)을)?(?:멈춰|정지해)(?:줘|주세요|요|세요|(?:줄래|주실래)요?)?"
    continuing = rf"{PREFACE}(?:그대로|이대로|지금처럼|가던대로)(?:하다가|{travel_link})"
    if re.fullmatch(continuing + stop_clause, words):
        if not any(applied[:2]):
            return SHORT_DIRECTION_QUESTION
        return Intent("sequence", tuple(applied), after_s=SHORT_MOVE_S)
    if re.fullmatch(rf"{PREFACE}반대(?:쪽|편|방향)?(?:으?로)(?:좀)?{GO}(?:줘|주세요|요)?", words):
        vx, vy, yaw = applied
        if yaw or bool(vx) == bool(vy):
            return DIRECTION_QUESTION
        axis = ("뒤" if vx > 0 else "앞") if vx else ("오른쪽" if vy > 0 else "왼쪽")
        return Intent("move", directional_velocity(axis))
    then_stop = re.fullmatch(rf"(.+?){travel_link}{stop_clause}", words)
    request = AXIS_REQUEST.fullmatch(then_stop[1] if then_stop else words)
    if request is None and not bounded:
        request = match_request(text, ORDINARY_REQUEST, ORDINARY_GUIDE)
    steering = re.fullmatch(r"(?:좀더|조금더|더)(왼쪽|오른쪽)(?:으?로)?(?:틀어|돌려|꺾어)(?:봐|줘|요)?", words)
    if steering:
        sign = 1 if steering[1] == "왼쪽" else -1
        vx, vy, yaw = applied
        if vx <= 0. or vy:
            return Intent("sequence", (0., 0., .55 * sign), after_s=SHORT_MOVE_S)
        offset = .33 if abs(yaw) < .04 else .24
        return Intent("move", (vx, 0., max(-.65, min(.65, yaw + offset * sign))))
    if request is None:
        if re.search(SOFT, words) and re.search(rf"{AXIS}|옆|이쪽|저쪽|움직|이동|걸어|비켜", words):
            return SHORT_DIRECTION_QUESTION
        return None
    axis = request["axis"]
    verb = request["go"] or ""
    short = bool(request["short"] or request["after_short"] or then_stop
                 or pending == SHORT_DIRECTION_QUESTION and not verb)
    vx, vy, yaw = directional_velocity(axis)
    if (verb and re.fullmatch(TURN, verb)) or (pending == TURN_QUESTION and not verb):
        if not vy:
            return TURN_QUESTION
        velocity = (0., 0., turn_rate(1 if vy > 0. else -1))
        return Intent("sequence", velocity, after_s=SHORT_MOVE_S) if short else Intent("turn", velocity)
    if short and vy:
        # The short step needs a measurable direction before its auto-stop.
        vy = .32 if vy > 0. else -.29
    velocity = (vx, vy, yaw)
    return Intent("sequence", velocity, after_s=SHORT_MOVE_S) if short else Intent("move", velocity)
