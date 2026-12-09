"""A named, currently performed action is the object of an immediate cessation request."""
import re

from .composed_frame import analysis
from .intent import HOLD, IGNORE, STOP

# Match the complete clause, including its nominal ending and its main predicate.
# Korean ASR often joins words; work on Kiwi morphemes rather than tokenized spaces.
MOTION = re.compile(
    r"(?:(?:지금|이제)/(?:MAG|NNG) (?:(?:은|는|ᆫ)/JX )?)*"
    r"(?:(?P<axis>앞|뒤|오른쪽|왼쪽|앞쪽|뒤쪽|오른편|왼편)/(?:NNG|NNP) (?:으로|로)/JKB )?"
    r"(?P<verb>걸어가|걷|가|돌)/VV (?:고/EC 있/VX )?(?:는|던)/ETM"
)
CEASE = re.compile(
    r"(?:(?:거기|여기|이쯤|그쯤)/(?:NP|NNG) (?:에서|서)/JKB (?:(?:은|는|ᆫ)/JX )?|"
    r"(?:잠깐|일단|이제|이만|지금|좀|잠시|바로)/(?:MAG|NNG) (?:(?:은|는|ᆫ)/JX )?)*"
    r"(?:멈추/VV|(?:그만/MAG (?:하|두)/VV|그만/XR 하/(?:XSA|XSV))) "
    r"(?:어/EC (?:주|보)/VX )?(?:시/EP )?"
    r"(?:어|어요|세요|자|십시오|죠|ᆯ래|ᆯ래요)/EF"
)
# Match a complete prohibition or permission. A linked replacement such as
# "말고 오른쪽으로 돌아" stays with the existing contrast/correction parser.
TURN_LIMIT = re.compile(
    r"(?:(?:이제|지금|아직|일단|그냥)/(?:MAG|NNG) (?:(?:은|는|ᆫ)/JX )?|제자리/NNG 에서/JKB )*"
    r"(?P<axis>왼쪽|왼편|오른쪽|오른편)/(?:NNG|NNP) (?:으로|로)/JKB (?:(?:는|ᆫ)/JX )?"
    r"(?:돌|돌아서)/VV 지/EC (?:(?:는|도|ᆫ)/JX )?"
    r"(?:말/VX (?:어/EC 주/VX )?(?:시/EP )?(?:어|어요|세요|자|십시오|죠|ᆯ래|ᆯ래요)/EF"
    r"|(?P<permission>않/VX 어도/EC 되/VV (?:어|어요|ᆸ니다|죠)/EF))"
)


def stop_current(text, requested, walk_queue, turn_queue):
    if not re.fullmatch(r"[가-힣\s,，.。!?！？]+", text):
        return None
    tokens = [(form, tag) for form, tag, _, _ in analysis(text)]
    if tokens and tokens[-1][1] == "SF":
        question = tokens[-1][0] in ("?", "？")
        tokens = tokens[:-1]
    else:
        question = False
    def form(part):
        return " ".join(w+"/"+t for w,t in part)

    turn_limit = TURN_LIMIT.fullmatch(form(tokens))
    if turn_limit:
        if turn_limit["permission"]:
            return IGNORE, "permitted_to_skip_turn"
        if question and not (tokens[-1][0] in ("ᆯ래", "ᆯ래요") and ("주", "VX") in tokens):
            return IGNORE, "question_about_turn_limit"
        return stop_owned("돌", turn_limit["axis"], requested, walk_queue, turn_queue, IGNORE)
    if question and (len(tokens)<2 or tokens[-1][0] not in ("ᆯ래","ᆯ래요") or ("주","VX") not in tokens):
        return None
    subjects = [i for i,item in enumerate(tokens) if item in (("거","NNB"),("것","NNB"))]
    if len(subjects) != 1:
        return None
    i = subjects[0]
    before=MOTION.fullmatch(form(tokens[:i]))
    if not before:
        return None
    tail=tokens[i+1:]
    if tail and tail[0] in (("ᆫ","JX"),("는","JX"),("은","JX"),("ᆯ","JKO"),("을","JKO"),("를","JKO")):
        tail=tail[1:]
    if not CEASE.fullmatch(form(tail)):
        return None
    axis=before["axis"] or "";verb=before["verb"]
    if verb=="돌" and axis.startswith(("앞","뒤")):
        return None
    return stop_owned(verb, axis, requested, walk_queue, turn_queue, HOLD)


def stop_owned(verb, axis, requested, walk_queue, turn_queue, inactive):
    def coordinates(v):
        x,y,yaw=v
        if verb=="돌":
            if x or y:return False
            return yaw>0 if axis.startswith("왼") else yaw<0 if axis.startswith("오른") else bool(yaw)
        if yaw:return False
        if axis.startswith("앞"):return x>0
        if axis.startswith("뒤"):return x<0
        if axis.startswith("왼"):return y>0
        if axis.startswith("오른"):return y<0
        return bool(x or y)
    # The current generation owns its requested and reserved actions. The most
    # recently applied velocity may still belong to an older, cancelled goal.
    if coordinates(requested):
        return STOP, "active"
    if (walk_queue is not None and coordinates(walk_queue.velocity)) or (
            turn_queue is not None and coordinates(turn_queue)):
        return STOP, "reserved"
    # Existing HOLD also closes a reserved turn in the common supervisor. IGNORE
    # retains the queue when the user named a different activity.
    return (IGNORE if turn_queue is not None else inactive), "already_inactive"
