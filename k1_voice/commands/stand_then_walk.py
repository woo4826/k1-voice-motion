"""Ground an explicit return-to-standing followed by one body-frame translation."""
import re
from dataclasses import dataclass

from .intent import HOLD, IGNORE, STOP, Intent, compact, sidestep
from .direct_motion import direct_motion
from .posture_request import direct_pose

POSE = r"(?:기본|원래|원)(?:의)?자세(?:로|로는)?"
LEAD = r"(?:(?:이제|다시|먼저|우선|일단|좀))*"
RETURN = rf"(?:{POSE}(?:돌아|돌아오|복귀)|똑바로(?:다시)?서)"
CHAIN = re.compile(rf"{LEAD}(?:{POSE}(?:돌아와서|돌아오고(?:나서)?|돌아온뒤(?:에)?|복귀하고(?:나서)?|복귀한뒤(?:에)?)|똑바로(?:다시)?(?:서서|서고(?:나서)?|선뒤(?:에)?))")
STAND = re.compile(rf"{LEAD}(?:{POSE}(?:돌아와|돌아오세요|복귀해|복귀하세요)|똑바로(?:다시)?(?:서|서있어|서세요))(?:줘요?|주세요|봐|요)?")
DIRECTION = r"(?:(?:오른쪽|왼쪽|오른편|왼편|앞쪽?|뒤쪽?)(?:앞쪽?|뒤쪽?|왼쪽|오른쪽)?(?:대각선)?)(?:으로|로)"
VERB = r"(?:가|걸어|걸어가|이동해)(?:줘어?요?|주세요|봐요?|자|세요)?"
WALK = re.compile(rf"(?:그다음(?:엔|에)?|이제)?(?P<dir>{DIRECTION})(?:좀)?{VERB}")
# A finite restrictive instruction, e.g. "그 자리에서 똑바로 서 있기만 해 줘".
# The entire packet must request standing; protect quote, negation, and following clauses.
STAND_ONLY = re.compile(
    r"(?:이제|다시|우선|일단|잠깐|잠시|그냥|그대로|가만히|여기서|거기서|그자리에서|똑바로)*"
    r"서(?:있)?기만(?:해(?:요|줘요?|주세요)?|하자|하세요)"
)
KEEP = re.compile(r"(?:그대로|그자세로|그자리에서)(?:서있어|있어|기다려|유지해)(?:줘|주세요|요)?")
NEGATED_WALK = re.compile(rf"{DIRECTION}(?:가지|걷지|이동하지)(?:마|말아)(?:줘|세요|요)?")
CORRECTION = re.compile(rf"(?:아니야?|아냐)(?P<dir>(?:왼쪽|오른쪽|앞쪽?|뒤쪽?))(?:(?:으)?로)?(?:{VERB})?")
UNQUOTED = re.compile(r"[가-힣\s,，.。!！]+")

@dataclass(frozen=True)
class Reading:
    action: Intent
    following: Intent | None = None

def direction(text):
    if '대각선' in text:
        return direct_motion(text+'가')
    sin=1 if text.startswith(('왼쪽','왼편')) else -1 if text.startswith(('오른쪽','오른편')) else 0
    if sin and not any(v in text[2:] for v in ('왼쪽','오른쪽','앞','뒤')):
        return sidestep(sin)
    if re.fullmatch(r'(?:앞|앞쪽|뒤|뒤쪽)(?:으?로)?',text):
        return Intent('move',(.40 if text.startswith('앞') else -.28,0.,0.))
    return None

# The first predicate must finish as an ordering connective, never a condition.
PAUSE_ADVERB = r"(?:(?:일단|먼저|우선|잠깐|잠시|좀|지금|이제|거기서|여기서|(?:이|그)자리에서))*"
AFTER = r"(?:다음|뒤|후)(?:에는|엔|에)?"
PAUSE = re.compile(
    rf"{PAUSE_ADVERB}(?:(?:(?:걸음|발걸음|발)(?:을)?)?멈(?:췄다가|추었다가|추고(?:나서)?|춘{AFTER})"
    rf"|섰다가|서고(?:나서)?|선{AFTER}|정지(?:했다가|하고(?:나서)?|한{AFTER}))"
)
AXIS = r"(?:왼쪽|왼편|오른쪽|오른편|앞쪽|뒤쪽|앞|뒤)"
ONGOING_WALK = re.compile(
    rf"(?:그다음(?:에는|엔|에)?|이제)?(?P<first>{AXIS})(?P<second>{AXIS})?(?P<diagonal>대각선)?"
    rf"(?:으?로)(?:좀)?(?:걸어가|걸어|가|이동해)(?:줘요?|주세요|봐요?|보자|자|요)?"
)
WAIT_HERE = re.compile(r"(?:그냥|거기서|여기서|그자리에서|그대로|그자세로|잠깐|잠시)*(?:서있어|있어|기다려|머물러)(?:줘|주세요|요)?")
NO_TRAVEL = re.compile(rf"(?:{AXIS}(?:{AXIS})?(?:대각선)?(?:으?로))?(?:가지|걷지|이동하지)(?:마|말아)(?:줘|세요|요)?")


# The direction attached to the nominalized activity describes what is ending.
# Only the second predicate supplies the destination to ONGOING_WALK.
ACTIVITY = (
    rf"(?:{AXIS}(?:으?로)|그렇게)?(?:걸어가|가|걷)(?:는|던)"
    r"(?:것(?:을|은)?|거(?:를|는)?|건|걸)"
)
STOP_ACTIVITY = re.compile(
    rf"{PAUSE_ADVERB}{ACTIVITY}{PAUSE_ADVERB}"
    rf"(?:그만하고(?:나서)?|그만두고(?:나서)?|멈추고(?:나서)?|멈춘{AFTER})"
)


def after_braking(text, words):
    lead = PAUSE.match(words) or STOP_ACTIVITY.match(words)
    if not lead or not UNQUOTED.fullmatch(text):
        return None
    # Both spellings refer to the rear direction only inside the destination clause.
    tail = words[lead.end():].replace("뒷쪽", "뒤쪽")
    if WAIT_HERE.fullmatch(tail) or NO_TRAVEL.fullmatch(tail):
        return Reading(STOP)
    travel = ONGOING_WALK.fullmatch(tail)
    if not travel:
        # A rejected destination can precede a complete replacement. Its axis is not a goal.
        rejected = re.match(rf"(?:{AXIS}(?:으?로)?(?:가지|걷지)?말고)", tail)
        if rejected:
            travel = ONGOING_WALK.fullmatch(tail[rejected.end():])
    if not travel:
        return None
    # Interpret directions only in the destination of the complete second verb.
    axes = [v for v in (travel['first'], travel['second']) if v]
    side = [v for v in axes if v.startswith(('왼','오른'))]
    depth = [v for v in axes if v.startswith(('앞','뒤'))]
    if len(side)>1 or len(depth)>1 or (travel['diagonal'] and not side):
        return None
    if side and (travel['diagonal'] or depth):
        vx = -.19 if depth and depth[0].startswith('뒤') else .19
        vy = .19 if side[0].startswith('왼') else -.19
        walking = Intent('move',(vx,vy,0.))
    else:
        walking = direction(axes[0])
    return Reading(STOP, walking) if walking else None


def interpret(text, queued=False):
    words=compact(text)
    if UNQUOTED.fullmatch(text) and STAND_ONLY.fullmatch(words):
        return Reading(STOP)
    if queued and UNQUOTED.fullmatch(text):
        reply=CORRECTION.fullmatch(words)
        if reply:
            move=direction(reply['dir'])
            if move:return Reading(STOP,move)
        if NEGATED_WALK.fullmatch(words) or KEEP.fullmatch(words):
            return Reading(STOP)
        if words in ('아니','아니야','취소','이동취소','그만','가지마','지금말고','기다려','그대로있어','그대로서있어','그자세유지해'):
            return Reading(STOP)
    chain=CHAIN.match(words)
    if not chain and not re.search(RETURN,words) and '돌아와서' not in words:
        return after_braking(text, words)
    # A pre-existing complete posture request (including its polite endings) stays
    # with the original receiver. Scope protection is needed for connected clauses.
    if not chain and direct_pose(text, False) == STOP:
        return None
    if not UNQUOTED.fullmatch(text):
        return Reading(IGNORE)
    if chain:
        tail=words[chain.end():]
        walking=WALK.fullmatch(tail)
        if walking:
            move=direction(walking['dir'])
            if move:return Reading(STOP,move)
        if KEEP.fullmatch(tail) or NEGATED_WALK.fullmatch(tail):
            return Reading(STOP)
        return Reading(IGNORE)
    if STAND.fullmatch(words):return Reading(STOP)
    return Reading(IGNORE)
