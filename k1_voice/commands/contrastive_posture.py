"""Interpret a complete bot-directed prohibition followed by one affirmative goal."""
import re

from .composed_frame import QUOTED, RISE, ROTATE, TRAVEL, analysis, command_form, direct_clause
from .intent import HOLD, IGNORE, STOP, compact
from .posture_request import direct_pose

POSE_NOUNS = {"자세", "상태", "모양"}
BODY_AND_AXIS = POSE_NOUNS | set("몸 몸통 상체 허리 무릎 발 발걸음 걸음 보행 앞 앞쪽 뒤 뒤쪽 왼쪽 왼편 오른쪽 오른편 좌측 우측 방향 리셋 초기화 정지 회전 이동 제자리 자리 기본 원래 지금 이번".split())
PREDICATES = TRAVEL | ROTATE | RISE | {"낮추","숙이","수그리","웅크리","굽히","펴","서","멈추","멎","돌아가","정지","리셋","초기화","회전","이동","보행"}
ADVERBS = {"그대로","계속","가만히","그냥","좀","조금","잠깐","지금","이제","아직","우선","일단","먼저","자","똑바로","바로","살짝","다시"}
UNSAFE = re.compile(r'다고|라고|자고|다는|라는|다던|라던|거나|아니면|는다면|을때|방법|어떻게|언제|왜|아직안|고싶')
DIRECT_VERBS = {"있","유지"}
REPORT_END = {"라고","다고","자고","면","거든","거나","어야","려면","는데"}

def hold_clause(text):
    tokens=analysis(text)
    if not tokens or not command_form(text,tokens):
        return False
    forms={w for w,_,_,_ in tokens}
    if not ({'그대로'} & forms or POSE_NOUNS & forms):
        return False
    if not DIRECT_VERBS & forms:
        return False
    if '유지' in forms and not POSE_NOUNS & forms:
        return False
    for w,tag,*_ in tokens:
        if tag in {'NNG','NNP','NP','MAG','MM','IC','VV','VA','VX','XSV','XSA','VCP','NNB'}:
            if w not in POSE_NOUNS|ADVERBS|{'더','오래','그','이','현재','있','유지','하','주','보','시'}:
                return False
        if tag in {'ETM','ETN','XR'} or w in REPORT_END|{'지','못','안','않','아니'}:
            return False
    return True

def prohibition(text,tokens):
    positions=[i for i in range(1,len(tokens)-1) if tokens[i][0:2]==('말','VX') and tokens[i+1][0:2]==('고','EC')]
    if len(positions)!=1:return None
    i=positions[0]
    start=i-1
    while start>=0 and tokens[start][1] in {'JX','Z_CODA'}:start-=1
    if start<1 or tokens[start][:2]!=('지','EC'):return None
    head=tokens[:start]
    for w,tag,*_ in head:
        if tag in {'NNG','NNP','NP','NNB'} and w not in BODY_AND_AXIS:return None
        if tag in {'MAG','MM','IC'} and w not in ADVERBS|{'그','이'}:return None
        if tag in {'EF','EC','EP','ETM','ETN','SF','VV','VA','VX'} and not(tag=='VV' and w in PREDICATES):return None
    roots=[w for w,tag,*_ in head if tag=='VV' or tag.startswith('NN') and w in PREDICATES]
    if len(roots)!=1:return None
    end=tokens[i+1][2]+tokens[i+1][3]
    tail=text[end:].lstrip(' ,，')
    if not tail:return None
    return roots[0],{w for w,_,_,_ in head},tail

def action_family(verb,forms):
    if verb in TRAVEL or verb in {'이동','보행'}:return 'move'
    if verb in ROTATE or verb=='회전':return 'turn'
    if verb in {'몸','웅크리','낮추'} or verb=='굽히' and '무릎' in forms:return 'crouch'
    if verb in {'숙이','수그리','굽히'}:return 'bend'
    if verb in {'멈추','멎','정지'}:return 'brake'
    return 'stand'

def resolve_contrast(text,current_velocity,crouched,pitch,pending):
    if not text or len(text)>180 or set(text)&QUOTED or UNSAFE.search(compact(text)):
        return None
    tokens=analysis(text)
    if not tokens or any(tag=='SF' for _,tag,*_ in tokens[:-1]):
        return None
    if hold_clause(text):
        return HOLD,text,'current_pose'
    halves=prohibition(text,tokens)
    if halves is None:return None
    denied,forms,tail=halves
    family=action_family(denied,forms)
    if hold_clause(tail):
        # A direct ban on continuing active travel/pivot also asks for zero velocity.
        vx,vy,yaw=current_velocity
        moving=(family=='move' and bool(vx or vy)) or (family=='turn' and bool(yaw))
        return (STOP if moving else HOLD),tail,'prohibition_then_hold'
    parsed=analysis(tail)
    if not parsed or not command_form(tail,parsed):return None
    if any(tag in {'ETM','ETN'} or w in REPORT_END|{'지','못','안','않','아니','말'} for w,tag,*_ in parsed):return None
    verbs={w for w,tag,*_ in parsed if tag=='VV'}
    if len(verbs)>1:return None
    action=direct_pose(tail,crouched)
    if action is None:
        item=direct_clause(tail,pending,crouched)
        if item is not None and item.intent.kind in {'torso','stop_and_stand','turn','move','sequence','hold'}:action=item.intent
    if action is None:return None
    same_crouch = action.kind == 'hold' or (action.kind == 'torso' and action.target == 'crouch')
    same_bend = action.kind == 'hold' or (action.kind == 'torso' and action.target == 'bend')
    would_rise = family == 'stand' and crouched and not same_crouch
    would_straighten = (denied == '펴' and forms & {'허리','상체','몸통','몸'}
                        and pitch != 0 and not same_bend)
    would_stop = (family == 'brake' and any(current_velocity) and not any(action.velocity)
                  and action.kind != 'hold')
    if would_rise or would_straighten or would_stop:
        # This controller cannot independently maintain a low pelvis or a bent trunk
        # while issuing every other goal. Retain the active target and expose the reason.
        return HOLD,tail,'incompatible_requested_goals'
    want=action.target if action.kind=='torso' else 'move' if action.kind=='sequence' else action.kind
    # A repeated direction in the same prohibition is not an affirmative replacement.
    if want==family:
        first={w for w in forms if w in {'앞','앞쪽','뒤','뒤쪽','왼쪽','왼편','오른쪽','오른편','좌측','우측'}}
        second={w for w,t,*_ in parsed if w in {'앞','앞쪽','뒤','뒤쪽','왼쪽','왼편','오른쪽','오른편','좌측','우측'}}
        from .composed_frame import AXIS_NAME
        if not first or not second or {AXIS_NAME[w[0]] for w in first}&{AXIS_NAME[w[0]] for w in second}:
            return IGNORE,tail,'conflicting_prohibition'
    if action==STOP and family=='stand' and (crouched or '멈추' not in verbs):
        return IGNORE,tail,'conflicting_prohibition'
    return action,tail,'affirmative_after_prohibition'
