"""Resolve an explicitly withdrawn direction separately from the replacement command."""
import re

from .bounded_movement import bounded_request
from .intent import HOLD, IGNORE, SIDE_QUESTION, STOP, TURN_QUESTION, compact, is_direct_stop, movement_is_nonrequest
from .natural_stop import requests_stand
from .ordinary_request_endings import non_immediate_scope
from .movement_language import DIRECTION_QUESTION, resolve_direction_answer, resolve_movement, resolve_movement_ban

AXIS = r"(?:앞쪽|앞편|앞|뒤쪽|뒤편|뒤|왼쪽|왼편|좌측|오른쪽|오른편|우측)"
OLD_REFERENCE = rf"(?:{AXIS}|이쪽|그쪽|저쪽|옆쪽|옆|거기|그거|그방향|(?:지금)?가던방향|지금방향|네가가던쪽|아까말한데|옆걸음|그대로|그렇게)"
INTRO = r"(?:(?:아니야|아니|아냐|야|자|아|잠깐만|잠깐|방금|아까|우선|일단|이제|지금은|지금|이번에는|이번엔|그럼))*"
OLD_AXIS = OLD_REFERENCE + r"(?:으로|로)?(?:는|은|이|가)?"
OLD_VERB = r"(?:걸어가|걸어|걷|가|돌|비키|옮기|이동하|움직이)"
NOMINAL = r"(?:(?:걸어가|가|걷|비키|돌|옮기|움직이|이동하)(?:던|는)|걸어오던|걷던|가라던)(?:건|것은|거|게|것|것이)?"
CANCEL = r"(?:됐고|됐어|여기까지하고|그만하고|그만가고|취소하고|취소야|취소할게)"
WITHDRAW = re.compile(
    rf"{INTRO}(?:{OLD_AXIS}(?:계속)?(?:{NOMINAL})?(?:이제)?{CANCEL}"
    rf"|{OLD_AXIS}(?:계속)?(?:{OLD_VERB}지(?:는)?말고|{OLD_VERB}지마(?:세요|요)?|말고|아니고|아니야|아니라)"
    rf"|{OLD_AXIS}가다가(?:이제부터|지금부터|이번엔|이제)"
    r"|돌면서가던거그만하고|돌면서가는거그만하고|(?:그|방금|아까|조금전)?(?:한말|말한건|하던말|말)(?:은|는|을)?(?:취소하고|취소야|취소할게|취소|잊고|바꿀게)"
    r"|(?:옆|앞|뒤|왼쪽|오른쪽)(?:으?로)갔잖아|(?:내가)?잘못말했(?:네|어)|방향(?:을)?(?:다시잡자|바꾸자)"
    rf"|{OLD_AXIS}(?:가라는|가라던)말(?:은|을)?(?:잊고|취소하고))")
# Used only when a cancellation could cause older broad matching to pick its withdrawn axis.
WITHDRAW_CUE = re.compile(r"(?:은|는|건|거|게)됐고|그만하고|여기까지하고|(?:말|건)(?:은)?취소(?:야|하고)")
QUOTES = re.compile("[\"'“”‘’「」『』]")
BEFORE = r"(?:(?:이번에는|이번엔|그럼|그냥|다시|우선|지금부터|지금은|이제는|지금|이제|일단|바로|좀))*"
EXTENT = r"(?:아주조금만|조금만|잠깐만|살짝만|조금|잠깐|짧게|살짝)"
ACTION = r"(?:걸어와|걸어가|걸어|가|와|비켜|옮겨|움직여|이동해|옆걸음해|돌아|틀어|꺾어)"
ENDING = (r"(?:봐|봐요|보자|보세요|볼래요?|줄래요?|주실래요?|줘요?|주세요|주라|줘봐|주면돼요?|"
          r"보면돼요?|면돼요?|야돼요?|달라니까요?|달라는거야|달라는말이야|달라고|라니까요?|볼까|볼까요|자|죠|요|세요)?")
REQUEST = re.compile(rf"{BEFORE}(?P<before>{EXTENT})?(?P<axis>{AXIS})(?:으?로|쪽으로)(?P<after>{EXTENT})?"
                     rf"(?P<manner>좀|쭉|계속)?(?P<verb>{ACTION})(?P<end>{ENDING})")
# The statement “뒤로 걷는 거야” can give a direct replacement after expressly negating the old option.
EXPLANATORY = re.compile(rf"{BEFORE}(?P<axis>{AXIS})(?:으?로)(?P<verb>가|걷|걸어가)는거야")
ELLIPTICAL = re.compile(rf"{BEFORE}(?P<axis>{AXIS})(?:으?로)(?:요)?")
UNSPECIFIED = re.compile(rf"{BEFORE}(?:옆쪽|옆|이쪽|저쪽|그쪽|한쪽|어느쪽|다른쪽|거기|아무쪽)(?:으?로)?(?:좀)?(?:{ACTION})?{ENDING}")
GUIDE = re.compile(rf"{BEFORE}(?P<axis>{AXIS})(?:으?로)(?:좀)?(?:가면|걸으면|걸어가면|옮기면|비키면|움직이면|이동하면)돼(?:요)?")

def canonical(axis, verb="가", extent=""):
    if axis.startswith("뒤"):
        direction = "뒤로"
    elif axis.startswith("앞"):
        direction = "앞으로"
    else:
        direction = axis+"으로"
    return direction+extent+verb

# A speaker can start one command, retract it, then replace it before an endpoint.
# "아니고" and "아니라" also form ordinary predicates. Leave those to WITHDRAW.
SPOKEN_REPAIR = re.compile(r"(?:아니그게아니라|아니야|아냐|아니(?!고|라))")
REPAIR_AXIS = re.compile(rf"{BEFORE}(?P<axis>{AXIS})(?:으?로)?(?:요)?")


def is_target_fragment(words):
    return bool(REPAIR_AXIS.fullmatch(words) or REQUEST.fullmatch(words)
                or requests_stand(words) or is_direct_stop(words))


def spoken_replacement(text, words, applied, pending):
    """A repair has a recognizable withdrawn action and a separately scoped replacement."""
    first = SPOKEN_REPAIR.search(words)
    if not first or not is_target_fragment(words[:first.start()]):
        return None
    start = first.end()
    for mark in SPOKEN_REPAIR.finditer(words, first.end()):
        if not is_target_fragment(words[start:mark.start()]):
            return IGNORE, words[start:]
        start = mark.end()
    tail = words[start:]
    if QUOTES.search(text):
        return IGNORE, ""
    if not tail:
        return pending or DIRECTION_QUESTION, ""
    prohibition = resolve_movement_ban(tail, applied, pending)
    if prohibition is not None:
        return prohibition, tail
    if requests_stand(tail) or is_direct_stop(tail):
        return STOP, tail
    if UNSPECIFIED.fullmatch(tail):
        return SIDE_QUESTION, tail
    axis = REPAIR_AXIS.fullmatch(tail)
    if axis:
        if text.rstrip().endswith(("?", "？")):
            return pending or DIRECTION_QUESTION, tail
        answer = resolve_direction_answer(axis["axis"], applied, pending)
        return answer or resolve_movement(canonical(axis["axis"]), applied, None) or DIRECTION_QUESTION, tail
    if text.rstrip().endswith(("?", "？")) and re.search(r"(?:면돼요?|야돼요?)$", tail):
        return IGNORE, tail
    if REQUEST.fullmatch(tail):
        action = resolve_movement(tail, applied, None)
        if action is not None and action.kind in ("move", "turn", "sequence"):
            return action, tail
    return IGNORE, tail



# An interjection can itself begin a fresh utterance. Require the complete remainder
# to express a present request before allowing it to enter the control path.
LEADING_REPAIR = re.compile(r"^(?:아니야|아냐|아니(?!고|라|면|지))+")
NAMED_AXIS = re.compile(AXIS)


def initial_replacement(text, words, applied, pending):
    head = LEADING_REPAIR.match(words)
    if not head:
        return None
    tail = words[head.end():]
    if not NAMED_AXIS.search(tail):
        return None
    if QUOTES.search(text) or movement_is_nonrequest(tail) or non_immediate_scope(tail):
        return IGNORE, tail
    # The existing path handles "X 말고 <request>". A lone uninflected alternative
    # can be unclear in ASR while the request after it remains complete.
    alternative, connector, request = tail.partition("말고")
    if connector and REQUEST.fullmatch(request):
        before = re.split(r"말고", text, maxsplit=1)[0]
        before = re.sub(r"^\s*(?:(?:아니야|아냐|아니)[\s,，.!?]*)+", "", before).strip()
        if (re.fullmatch(r"[가-힣]+", before) and compact(before) == alternative
                and not re.search(r"(?:이|가|은|는|께서|한테|보고|더러)$", before)):
            return None
    axis = REPAIR_AXIS.fullmatch(tail)
    if axis:
        if text.rstrip().endswith(("?", "？")):
            return pending or DIRECTION_QUESTION, tail
        name = axis["axis"]
        if pending is not None:
            return resolve_direction_answer(name, applied, pending) or pending, tail
        vx, vy, yaw = applied
        if yaw and not (vx or vy):
            return resolve_direction_answer(name, applied, TURN_QUESTION) or TURN_QUESTION, tail
        if not yaw and (bool(vx) != bool(vy)):
            return resolve_movement(canonical(name), applied, None) or DIRECTION_QUESTION, tail
        return DIRECTION_QUESTION, tail
    if REQUEST.fullmatch(tail):
        action = resolve_movement(tail, applied, None)
        if action is not None and action.kind in ("move", "turn", "sequence"):
            return action, tail
    # Let a separately understood prohibition continue through the existing ban path.
    if resolve_movement_ban(tail, applied, pending) is not None:
        return None
    return IGNORE, tail


# An interjection on its own does not order a stop. An explicit repair marker
# and a complete replacement predicate give its following clause a new scope.
HESITANT_REPAIR = re.compile(r"^(?:잠깐(?:만)?|잠시(?:만)?)[\s,，.。]+(?:아니(?:요)?|아냐|그게\s*아니라)[\s,，]+")


def hesitant_replacement(text, applied):
    opening = HESITANT_REPAIR.match(text.strip())
    if not opening:
        return None
    tail = text.strip()[opening.end():]
    if QUOTES.search(tail) or movement_is_nonrequest(tail) or non_immediate_scope(tail):
        return IGNORE, tail
    match = REQUEST.fullmatch(compact(tail))
    if not match:
        return None
    proposed = resolve_movement(tail, applied, None)
    if proposed is None or proposed.kind not in ("move", "turn", "sequence"):
        return None
    if match["manner"] == "계속" and proposed.kind == "move":
        vx, vy, yaw = applied
        tx, ty, _ = proposed.velocity
        if abs(yaw) < .001 and ((tx * vx > 0 and abs(vy) < .001) or (ty * vy > 0 and abs(vx) < .001)):
            return HOLD, tail
    return proposed, tail


def replacement(text, applied, pending=None):
    """None passes to normal dispatch. A recognized withdrawal cannot leak its old axis."""
    words=compact(text)
    explicit = hesitant_replacement(text, applied)
    if explicit is not None:
        return explicit
    repaired = spoken_replacement(text, words, applied, pending)
    if repaired is not None:
        return repaired
    # A distance correction can keep its named direction: “뒤로 계속 가지는 말고 살짝만 가.”
    if bounded_request(text) is not None:
        return None
    head=WITHDRAW.match(words)
    if not head:
        initial = initial_replacement(text, words, applied, pending)
        if initial is not None:
            return initial
        if WITHDRAW_CUE.search(words) and re.search(AXIS,words):
            return IGNORE, ""
        return None
    tail=words[head.end():]
    if QUOTES.search(text) or movement_is_nonrequest(text):
        return IGNORE, ""
    if not tail:
        if head[0].endswith(("지마","지마요","지마세요")):
            # A plain prohibition already stops only matching travel in the supervisor.
            return None
        return DIRECTION_QUESTION, ""
    if requests_stand(tail) or is_direct_stop(tail):
        return STOP,tail
    if UNSPECIFIED.fullmatch(tail):
        return SIDE_QUESTION,tail
    # Preserve terminal question punctuation in modal clauses. A quoted or hypothetical
    # proposal such as "가면 돼?" provides no present instruction to move.
    if text.rstrip().endswith(("?","？")) and re.search(r"(?:면돼요?|야돼요?)$",tail):
        return IGNORE,tail
    match=REQUEST.fullmatch(tail)
    if match:
        if non_immediate_scope(tail):
            return IGNORE,tail
        axis=match["axis"]
        short=match["before"] or match["after"] or ""
        verb=match["verb"]
        if verb in ("돌아","틀어","꺾어"):
            verb="돌아"
        else:
            verb="가"
        action=resolve_movement(canonical(axis,verb,short),applied,None)
        return action or DIRECTION_QUESTION,tail
    guide=GUIDE.fullmatch(tail)
    if not guide and head[0].endswith("아니라"):
        guide=EXPLANATORY.fullmatch(tail)
    elliptical=ELLIPTICAL.fullmatch(tail)
    if guide or elliptical:
        axis=(guide or elliptical)["axis"]
        return resolve_movement(canonical(axis),applied,None) or DIRECTION_QUESTION,tail
    facing=re.fullmatch(rf"{BEFORE}(?P<axis>{AXIS})(?:을|를)향해(?:몸을)?(?:돌아|돌려){ENDING}",tail)
    if facing:
        return resolve_movement(facing["axis"]+"으로돌아",applied,None) or DIRECTION_QUESTION,tail
    # The older signed steering route handles a literal ongoing motion plus a new turn.
    if re.fullmatch(rf"{AXIS}(?:으?로)(?:가던|걷던)중에{AXIS}(?:으?로)(?:돌아|틀어|꺾어){ENDING}",tail):
        return None
    if re.fullmatch(rf"(?:이번엔|이제|그)?(?:반대쪽|그옆)(?:으?로)(?:{EXTENT})?(?:{ACTION}){ENDING}",tail):
        return DIRECTION_QUESTION,tail
    if re.fullmatch(rf"{EXTENT}(?:{ACTION}){ENDING}",tail):
        return DIRECTION_QUESTION,tail
    # Reported speech, another object or actor, a conditional, and multiple target possibilities
    # do not establish a replacement. Keep the literal transcript for a future turn.
    return IGNORE,tail
