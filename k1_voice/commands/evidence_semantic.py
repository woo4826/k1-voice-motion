"""Deterministic source-span evidence for the optional K1 command profile.

The matcher is derived from the reviewed Mac evidence prototype used for the
paired development replay. This module contains no model or actuator I/O.
"""
import re

from .intent import CURVE_QUESTION, HOLD, IGNORE, SIDE_QUESTION, TURN_QUESTION, resolve, turn_is_negated
from .semantic import GENERAL_QUESTION


PAT = {'verb': {'stop': '정지|멈춰|멈추|취소|그만|원래대로서',
          'hold': '계속|유지|그대로|바꾸지말',
          'raise': '올려|올리|들어(?!오|가)|드세|들자',
          'lower': '내려|내리|낮춰',
          'bend': '숙여|숙이|굽혀|기울여|낮춰',
          'upright': '펴|세워|일으켜',
          'turn': '돌아|돌려|회전(?:해|하)|바라봐|틀어|피벗',
          'move': '옮겨|물러서|걸어|걷|걸음쳐|걸음해|이동|움직|전진|후진|걸음|가(?:줘|봐|요|세요|보세요|십시오|라)?$',
          'change': '꺾|좁혀|넓혀|늘려|줄여|낮춰|키워|크게|작게|강하게|약하게|완만하게|급하게'},
 'object': {'arm': '두(?:쪽)?(?:팔|손)|양(?:쪽)?(?:팔|손)|둘다|팔|손',
            'torso': '몸통|상체|허리',
            'radius': '반경|반지름',
            'angle': '회전(?:하는)?정도|회전량|회전각|각도|곡률',
            'speed': '빠르기|속도|걸음속도'},
 'side': {'L': '왼쪽|왼편|왼팔|왼손|좌측|좌회전|좌로',
          'R': '오른쪽|오른편|오른팔|오른손|우측|우회전|우로',
          'BOTH': '양(?:쪽)?(?:팔|손)|두(?:쪽)?(?:팔|손)|둘다|양쪽모두'},
 'path': {'F': '앞쪽|앞으로|앞대각선|전방|전진|앞모서리|앞(?=왼|오른)|앞을',
          'B': '뒤쪽|뒤로|뒤대각선|후방|후진|뒷걸음|물러서|뒤(?=왼|오른)',
          'SIDE': '옆걸음|옆으로|측면|옆쪽|평행|옆이동',
          'CURVE': '곡선|회전반경|돌면서|가면서.{0,5}(?:돌아|회전)|휘면서',
          'DIAG': '대각선|대각|비스듬',
          'PIVOT': '제자리|그자리',
          'UNIT': '(?:[0-9]+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|몇)(?:발짝|걸음|미터|초)'},
 'delta': {'UP': '넓혀|넓게|늘려|크게|키워|굵게|강하게|더',
           'DOWN': '좁혀|좁게|줄여|작게|낮춰|약하게|덜',
           'SOFT': '완만|부드럽게',
           'HARD': '급하게|가파르게'},
 'neg': {'neg': '하지마|하지말|지말고|지않|는건나중|아니라|대신|그만하고|취소하고|아니(?=[가-힣])|아냐|말고|지마(?:세요|요)?'},
 'actor': {'robot': '로봇|너는|네가', 'other': '누가|누군가|친구가|그사람|선생님이|사람이'}}

REPORT = '(?:다|라|냐|자|는)(?:고|는)(?:하|했|들|전|말|해|대)|더라고|더라|라는|라고|했대|였대|란말|낱말|단어|글씨|쓰여|적혀|적어놓|인용|말했|토론|책에서|이라고|물어봤|보이네|보인다|있었어|한적|소리가|올라갔|보고있|나왔어'

OBS = '(?:있네|있어|봤어|보여|보이네|같아|그랬어|적혀|들었어|됐니|하니|나요|했어|더라|겠네|었네|오네|가네|네요|군요|중이야|있다|커졌어|해도돼|필요없어)$'

CUT = '(?:(?:하지|가지|들지|돌지|숙이지)?말고|대신|아니라|그만하고|취소하고|하지않은채|돌리지않은채|않은채|아니(?:다|고)?(?=[가-힣])|아냐)'

def normalized(s):
    pairs = [(i, c) for i, c in enumerate(s) if c.isalnum()]
    return (''.join((c for _, c in pairs)), [i for i, _ in pairs])


def hits(s, full, offset=0):
    result = {}
    for field, opts in PAT.items():
        use = full if field in ('neg', 'actor') else s
        compact, indices = normalized(use)
        spans = {}
        for val, pat in opts.items():
            for m in re.finditer(pat, compact):
                raw = use[indices[m.start()]:indices[m.end() - 1] + 1]
                spans.setdefault(raw, set()).add(val)
        result[field] = spans
    return result


def make(text):
    full, idx = normalized(text)
    cuts = list(re.finditer(CUT, full))
    pos = cuts[-1].end() if cuts else 0
    clause = text[idx[pos]:] if pos < len(idx) else ''
    return (full, clause, hits(clause, text))


def interpret(text, state, ev, clause, h):
    s, _ = normalized(text)
    c, _ = normalized(clause)
    values = {f: set((j for vv in opts.values() for j in vv)) for f, opts in h.items()}
    picked = {f: h[f].get(ev[f], set()) for f in h}
    v, o, i, p, d = [values[k] for k in ('verb', 'object', 'side', 'path', 'delta')]
    if re.search(REPORT, s) or re.search(OBS, s) or re.search('(?:팔|손)(?:으?로|에(?:다가|서)?)', s):
        return 'IGNORE'
    if ev['scope'] in ('ban', 'report') and (not re.fullmatch('(?:지금|아직)?(?:정지하지|멈추지)마(?:세요|요)?', s)):
        return 'IGNORE'
    if 'UNIT' in p:
        return 'ASK'
    if re.fullmatch('(?:지금은?|아직은?)?(?:정지하지|멈추지)마(?:세요|요)?', s):
        return 'HOLD'
    if re.search('(?:(?:정지|멈추|멈춰).{0,8}(?:말|마|않|나중)|(?:속도|빠르기).{0,8}바꾸지말)', s) and re.search('계속|걸어|유지|지금처럼|그대로|바꾸지말', s):
        return 'HOLD'
    if re.search('지마(?:세요|요)?$|지말아|아니었어|않아$|하지마$', c):
        return 'IGNORE'
    if re.fullmatch('(?:지금|여기서|당장|이제)?(?:정지|멈춰|그만|멈추세요|원래대로서)(?:해|줘|요|하세요)?', s):
        return 'STOP'
    if re.search('(?:앞|전진).{0,8}(?:다가|다음|뒤에).{0,3}(?:멈춰|정지)', s):
        return 'FWD_THEN_STOP'
    if re.fullmatch('(?:지금|이전|현재|그|같은|그대로|하던|걷고있는|가던|방금|걸음|속도|진행|을|를|으로|은|는|그대로|유지|계속|걸어|가|해|줘|요)+', c) and re.search('유지|계속|그대로', c):
        return 'HOLD'
    if not c:
        return 'IGNORE'
    vel = state.get('velocity', [0, 0, 0])
    side = 'L' if 'L' in i and 'R' not in i else 'R' if 'R' in i and 'L' not in i else ''
    if 'BOTH' in i:
        side = 'BOTH'
    if re.search('좌우중|어느쪽|^(?:아무)?한쪽으로', c) and ('move' in v or 'SIDE' in p):
        return 'ASK_SIDE'
    if re.fullmatch('(?:왼|오른)쪽(?:으로|이)?요?', c):
        q = state.get('pending') or ''
        if not q:
            return 'ASK_SIDE'
        return 'TURN_' + side if '돌' in str(q) or 'TURN' in str(q) else 'LEFT' if side == 'L' else 'RIGHT'
    verb_agree = bool(picked['verb'] or ev['scope'] == 'request')
    if re.search('(?:회전|곡선|꺾|도는|커브|반경|각도)', c) and ('change' in v or 'radius' in o or 'angle' in o):
        if '꺾' in c and re.search('더|덜', c) and (not re.search('반경|반지름|각도|회전량|회전정도|회전하는정도|곡률|넓|좁|크|작|줄|늘|완만|강|약', c)):
            return 'ASK'
        narrow = bool(re.search('좁|줄|작|낮|약|덜', c))
        wide = bool(re.search('넓|늘|크|키워|강|더', c))
        if re.search('좁|줄|작|낮|약|덜', c):
            wide = False
        if narrow != wide and (verb_agree or picked['delta'] or picked['object']):
            if abs(vel[2]) < 0.04:
                return 'ASK_TURN'
            return 'TIGHTEN' if (narrow if 'radius' in o else wide) else 'SOFTEN'
    if 'torso' in o and (verb_agree or picked['object']):
        if 'upright' in v:
            return 'UPRIGHT'
        if 'bend' in v:
            return 'BEND'
    if ('arm' in o or 'BOTH' in i) and side and (verb_agree or picked['object'] or picked['side']):
        act = 'DOWN' if 'lower' in v else 'MORE' if 'raise' in v and '더' in c else 'UP' if 'raise' in v else ''
        if act:
            return ('ARMS' if side == 'BOTH' else 'ARM_' + side) + '_' + act
    longitudinal = 'F' if 'F' in p and 'B' not in p else 'B' if 'B' in p and 'F' not in p else ''
    if 'DIAG' in p and ('move' in v or verb_agree):
        return 'DIAG_' + longitudinal + side if longitudinal and side in ('L', 'R') else 'ASK'
    if 'CURVE' in p and side in ('L', 'R') and ('move' in v or 'turn' in v):
        return 'CURVE_' + (longitudinal or 'F') + side
    if 'turn' in v and re.search('제자리|회전|돌아|틀어|바라|돌려', c) and verb_agree:
        return 'TURN_' + side if side in ('L', 'R') else 'ASK_TURN'
    if 'move' in v and verb_agree:
        if 'SIDE' in p or (('L' in i or 'R' in i) and (not longitudinal)):
            return 'LEFT' if side == 'L' else 'RIGHT' if side == 'R' else 'ASK_SIDE'
        if longitudinal:
            return 'FWD' if longitudinal == 'F' else 'BACK'
    if 'hold' in v and ev['scope'] == 'hold' and re.search('유지|계속|그대로', c):
        return 'HOLD'
    return 'ASK' if ev['scope'] in ('request', 'unclear') and v and (not re.search('정지|정치|정리', c)) else 'IGNORE'

COMMANDS = {
    "FWD": "앞으로 가",
    "BACK": "뒤로 가",
    "LEFT": "왼쪽 옆으로 가",
    "RIGHT": "오른쪽 옆으로 가",
    "DIAG_FL": "왼쪽 앞 대각선으로 가",
    "DIAG_FR": "오른쪽 앞 대각선으로 가",
    "DIAG_BL": "왼쪽 뒤 대각선으로 가",
    "DIAG_BR": "오른쪽 뒤 대각선으로 가",
    "TURN_L": "왼쪽으로 돌아",
    "TURN_R": "오른쪽으로 돌아",
    "CURVE_FL": "왼쪽 곡선으로 가",
    "CURVE_FR": "오른쪽 곡선으로 가",
    "CURVE_BL": "왼쪽 뒤 곡선으로 가",
    "CURVE_BR": "오른쪽 뒤 곡선으로 가",
    "TIGHTEN": "더 꺾어",
    "SOFTEN": "좀 덜",
    "ARM_L_UP": "왼팔 올려",
    "ARM_R_UP": "오른팔 올려",
    "ARMS_UP": "둘 다 올려",
    "ARM_L_DOWN": "왼팔 내려",
    "ARM_R_DOWN": "오른팔 내려",
    "ARMS_DOWN": "둘 다 내려",
    "ARM_L_MORE": "왼팔 더",
    "ARM_R_MORE": "오른팔 더",
    "ARMS_MORE": "둘 다 더",
    "BEND": "상체를 숙여",
    "UPRIGHT": "다시 펴",
    "FWD_THEN_STOP": "앞으로 갔다가 멈춰",
}


def infer_slot(text, velocity, pending):
    _, clause, spans = make(text)
    selected = {name: next(iter(matches), "") for name, matches in spans.items()}
    selected["scope"] = "request"
    state = {"velocity": velocity, "pending": pending.question if pending else None}
    return interpret(text, state, selected, clause, spans)


def ground(text, existing, velocity, pending):
    """Preserve existing typed commands and accept only evidence-backed slots."""
    if existing.kind not in ("ignore", "clarify"):
        return existing
    slot = infer_slot(text, velocity, pending)
    if slot in ("IGNORE", "STOP"):
        return existing
    if slot == "HOLD":
        return HOLD
    if slot == "ASK_SIDE":
        return SIDE_QUESTION
    if slot == "ASK_TURN":
        return CURVE_QUESTION if re.search("반경|반지름", text) else TURN_QUESTION
    if slot == "ASK":
        return existing if existing.kind == "clarify" else GENERAL_QUESTION
    angular = slot.startswith(("TURN_", "CURVE_")) or slot in ("TIGHTEN", "SOFTEN")
    if turn_is_negated(text) and angular:
        return IGNORE
    if slot in ("TIGHTEN", "SOFTEN") and re.search("반경|반지름", text) and not any(velocity[:2]):
        return CURVE_QUESTION
    text_for_controller = COMMANDS.get(slot)
    return resolve(text_for_controller, velocity, pending) if text_for_controller else existing
