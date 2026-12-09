"""Resolve complete immediate robot clauses and a stop-before-pivot transition."""
import re

from .direct_motion import PIVOT_YAW, direct_motion
from .intent import HOLD, STOP, Intent, compact, resolve
from .posture_request import direct_pose

INTRO = r"(?:(?:로봇아|자|그럼|이제|지금|다시|먼저|일단|바로|좀|조금|한번))*"
END = r"(?:줘|주세요|줄래(?:요)?|봐(?:요)?|보자|봐줘|볼래(?:요)?|요)?"
DIR = r"앞(?:쪽|편)?|뒤(?:쪽|편)?|뒷쪽|왼(?:쪽|편)|오른(?:쪽|편)|좌측|우측"
CUE = re.compile(r"아니야|아냐|아니(?!라)")
MOVE = re.compile(rf"{INTRO}(?P<axis>{DIR})(?:으?로)?(?:만)?(?:좀|계속|쭉)?(?P<verb>가|걸어|걸어가|움직여)(?:자|라|세요|{END})")
RESTATED = re.compile(rf"{INTRO}(?P<axis>{DIR})(?:으?로)?(?:만)?(?:계속|쭉|좀)?(?P<verb>가|걸어|걸어가|움직여)(?:달라는(?:말(?:이야|이에요|이지)|거(?:야|예요|지))|달라고(?:요)?|(?:는|가는)거(?:야|예요))")
RISE = re.compile(rf"{INTRO}(?:일어나|일어서|다시서)(?:자|세요|{END})")
BRAKE_FIRST = r"(?:(?:지금|먼저|일단|잠깐|여기서|거기서|걷던걸|걷던걸음(?:을)?|걷는걸|걸음(?:을)?|발(?:을)?|걷기를|보행을|걸음끝내고|걷다))*"
BRAKE = r"(?:멈춘|정지한|선|섰던)(?:다음(?:에)?|뒤(?:에)?|후(?:에)?)"
PIVOT_AFTER = re.compile(rf"{BRAKE_FIRST}{BRAKE}{INTRO}(?:(?:제|그|이)자리(?:에서|서|로)?)?(?:(?P<axis>왼쪽|왼편|오른쪽|오른편|좌측|우측)(?:으?로)?)?(?:몸을)?(?:빙|한번)?(?:돌아|돌려|회전해|틀어){END}")
POSE_CORRECTION = re.compile(r"(?:상체(?:를)?|허리(?:를)?|몸(?:을)?|무릎(?:을)?)?(?:숙이|굽히|웅크리|일어나|일어서|낮추)(?:는|기)(?:게|거|건|것|를|는)?말고")
CURRENT = re.compile(r"(?:아직(?:도)?|지금|이제)?(?:그대로)?(?:서있네|서있어|걷고있네|걷고있어|돌고있네|돌고있어|멈춰있네)")
END_HERE = re.compile(r"(?:그냥|이제|일단)?(?:여기|거기|이쯤|그쯤)(?:까지)(?:면|로)?(?:됐어|충분해|하자)")
STOP_RESTATED = re.compile(rf"{INTRO}(?:(?:걸음|보행|발|걷는거|걷는걸)(?:을)?)?(?:멈춰|서)(?:달라고(?:요)?|달라는(?:말|거)야|줘|주세요|봐)?")
QUOTES = set('"\'“”‘’「」')
SEQUENCING = re.compile(r"나중|말하면|라고하면|거든|할때|때까지|예정|않|지마|지말|하지마|하지말")
def is_current_action(words):
    if MOVE.fullmatch(words) or direct_pose(words) is not None or direct_motion(words) is not None:
        return True
    return bool(CURRENT.fullmatch(words) or END_HERE.fullmatch(words) or STOP_RESTATED.fullmatch(words))

def complete(words, velocity, pending, crouched, restated=False):
    pose = direct_pose(words, crouched)
    if pose is not None:
        return pose
    if RISE.fullmatch(words):
        # No lateral/torso context is discarded: STOP releases the previous goal and posture.
        return STOP
    ordered = PIVOT_AFTER.fullmatch(words)
    if ordered:
        side = ordered['axis']
        if side is None and not any(x in words for x in ('제자리','그자리','이자리')):
            return None
        yaw = -PIVOT_YAW if side and side.startswith(('오른','우')) else PIVOT_YAW
        return Intent('brake_then_turn',(0.,0.,yaw))
    if restated:
        move = MOVE.fullmatch(words) or RESTATED.fullmatch(words)
        if move:
            axis = move['axis']
            canonical = ('앞' if axis.startswith('앞') else '뒤' if axis[0] in '뒤뒷' else '왼쪽' if axis.startswith(('왼','좌')) else '오른쪽')
            return resolve(canonical+'으로가',velocity,pending)
        if STOP_RESTATED.fullmatch(words):
            return STOP
    return None

def grounded_clause(text,velocity,pending,crouched):
    if not text or set(text)&QUOTES:
        return None
    words=compact(text)
    # Only corrections between two actually identifiable directives may dispatch the latter.
    for mark in reversed(list(CUE.finditer(words))):
        first,final=words[:mark.start()],words[mark.end():]
        if final and ((first and not SEQUENCING.search(first) and is_current_action(first))
                      or (not first and (any(velocity) or crouched))):
            result=complete(final,velocity,pending,crouched,restated=True)
            if result is not None:return result,final
    # A self-referential request restatement may span VAD. The requested
    # verb and direction must still be present in this received clause.
    if any(velocity) and '달라' in words and RESTATED.fullmatch(words):
        result=complete(words,velocity,pending,crouched,restated=True)
        if result is not None:return result,words
    if SEQUENCING.search(words):
        return None
    pose_rejection=POSE_CORRECTION.match(words)
    if pose_rejection:
        final=words[pose_rejection.end():]
        pose=direct_pose(final,crouched)
        if pose is not None:return pose,final
    # The action of standing up, and an explicitly ordered pivot, can be complete by themselves.
    if RISE.fullmatch(words) or PIVOT_AFTER.fullmatch(words):
        result=complete(words,velocity,pending,crouched)
        if result is not None:return result,words
    # A complete movement-state report or decision to end the current step may precede a new request.
    for i in range(1,len(words)):
        prefix,tail=words[:i],words[i:]
        if CURRENT.fullmatch(prefix) or END_HERE.fullmatch(prefix):
            result=complete(tail,velocity,pending,crouched,restated=True)
            if result is not None:return result,tail
    return None
