"""Ground explicit body-frame diagonals and in-place pivots."""
import re

from .intent import IGNORE, Intent, compact


# This is the upper bound of walk_default's trained yaw command range.
PIVOT_YAW = 1.0
PREFACE = r"(?:(?:아니|그럼|이제|지금|다시|우선|일단|그냥|먼저))*"
LATERAL = r"왼(?:쪽|편)|오른(?:쪽|편)|좌측|우측"
FORE_AFT = r"앞(?:쪽|편)?|뒤(?:쪽|편)?|뒷편"
TURN = r"(?:돌아(?:봐)?|돌려|회전해|회전하세(?:요)?|도세요|틀어)"
END = r"(?:줘|주세요|요|봐|봐줘|줄래요?|주실래요?)?"
BRAKE_PREFIX = r"(?:(?:잠깐|먼저|일단|우선|지금|여기서|거기서|발을|걸음을|두발로|양발로))*"
BRAKE = BRAKE_PREFIX + (
    r"(?:(?:멈추|정지하|서)(?:고(?:나서)?|고서)|(?:섰|멈췄|정지했)다가|"
    r"서서|발부터세우고|걸음을끝낸다음|보행을끝낸다음)"
)
PIVOT = re.compile(rf"{PREFACE}(?P<brake>{BRAKE})?{PREFACE}(?:제|그|이)자리(?:에서|서|로)?"
                   rf"(?:(?P<side>{LATERAL})(?:으?로)?)?(?:몸을)?{TURN}{END}")
# The preceding explicit stop anchors an otherwise implicit in-place pivot.
BRAKED_PIVOT = re.compile(
    rf"{PREFACE}(?P<brake>{BRAKE}){PREFACE}(?P<side>{LATERAL})(?:으?로)?"
    rf"(?:(?:몸을|방향(?:을)?)?{TURN}|방향(?:을)?바꿔){END}"
)
DIAGONAL_SIDE = (
    rf"{PREFACE}(?:(?P<front>{FORE_AFT})(?P<side>{LATERAL})|"
    rf"(?P<other_side>{LATERAL})(?P<other_front>{FORE_AFT})?)"
    rf"(?:쪽)?대각선(?:방향)?"
)
DIAGONAL = re.compile(
    DIAGONAL_SIDE + rf"(?:으?로)?(?:가(?:세요|보세요|보자|봐|자)?|걸어가|걸어|이동해|이동하세요){END}"
)
# A complete directive ending in the directional particle can omit its verb.
ELLIPTICAL_DIAGONAL = re.compile(DIAGONAL_SIDE + r"(?:으로|로)(?:요)?")
SPOKEN_DIRECTION_ONLY = re.compile(r"[가-힣\s]+[.!。！]?\s*")

HALF_TURN_SECONDS = 8.
SPOKEN_HALF_TURN = re.compile(r"[가-힣0-9°\s]+[.!。！]?\s*")
HALF_TURN = re.compile(
    rf"{PREFACE}(?P<brake>{BRAKE})?{PREFACE}(?:(?:제|그|이)자리(?:에서|서)?)?"
    rf"(?:몸을)?(?:뒤(?:로|쪽으로)|반대(?:로|(?:쪽|방향)으로)|반대쪽을향해서|"
    rf"(?:(?P<side>{LATERAL})(?:으?로)?)?(?:딱|정확히)?(?:반바퀴|180도|백팔십도)(?:만)?)"
    rf"(?:몸을)?{TURN}{END}"
)
BODY = r"몸(?:통|전체)?(?:을|를)?"
OPPOSITE_BODY = re.compile(
    rf"{PREFACE}(?P<brake>{BRAKE})?{PREFACE}"
    rf"(?:{BODY}돌려서(?:완전히)?(?:뒤를향해|뒤를봐|반대편을봐)"
    rf"|(?:지금)?(?:보는|보고있는|선|서있는)방향(?:과|의)(?:정반대로|반대쪽으로|반대편으로)"
    rf"{BODY}{TURN}"
    rf"|(?:(?P<side>{LATERAL})(?:으?로)?)?돌아서(?:지금선방향의반대편을봐|등지고서(?:봐)?)"
    rf"|(?:고개(?:만)?말고)?몸전체로(?:완전히)?뒤를봐){END}"
)
PUNCTUATED_ARM_CORRECTION = re.compile(r"(?:아니|아니야|아니요|아냐)[ \t]*,[가-힣 \t]+[.!。！]?\s*")
ARM_RAISE = re.compile(
    rf"{PREFACE}(?P<side>왼|오른)(?:쪽)?"
    r"(?:팔(?:의|은|을|만)?(?:상박|위팔|윗팔|팔꿈치(?:높이)?|위쪽|상방(?=위(?:쪽)?로))?|"
    r"(?:상박|위팔|윗팔))(?:을|를|만)?"
    r"(?P<qualifiers>(?:위쪽으로|위로|(?:아주)?조금(?:만)?|살짝만|살짝|약간|좀)*)"
    rf"(?:들어|드세요|올려|올리세요){END}"
)
FORWARD = r"앞(?:쪽)?으로"
STEP_UNIT = r"(?:걸음|발(?:짝|자국)?)"
SHORT_AMOUNT = rf"(?:딱)?(?:(?:아주)?(?:조금|살짝)(?:만)?|좀만|(?:한|1){STEP_UNIT}(?:만)?)(?:더)?"
MULTIPLE_STEPS = rf"(?:딱)?(?:[0-9]+|한두|두세|두|세|네|다섯|여섯|일곱|여덟|아홉|열|몇|여러){STEP_UNIT}(?:만)?(?:더)?"
# A partial step unit still carries a distance constraint. It cannot release continuous walking.
INCOMPLETE_STEP = r"(?:딱)?(?:한|두|세|몇|[0-9]+)(?:발자|발장)(?:만)?(?:더)?"
WALK = r"(?:가|가봐|가자|가세요|걸어가|걸어|움직여|이동해)"
STEP_WALK = rf"(?:{WALK}|내딛어|내디뎌|내디디세요|내딛으세요)"
SPOKEN_FORWARD_STEPS = re.compile(r"[가-힣0-9\s]+[.!。！]?\s*")
TO = r"(?:쪽)?(?:으?로)"
SYNC = r"(?:(?:동시에|같이|함께))*"
WHILE_MOVE = r"(?:가|걸어가|나오|나아가|움직이|이동하|옮기|물러나)"
LATERAL_WHILE = re.compile(
    rf"{PREFACE}(?P<side>{LATERAL}){TO}{WHILE_MOVE}면서{SYNC}"
    rf"(?P<front>{FORE_AFT}){TO}(?:도)?{SYNC}{WALK}{END}"
)
LONGITUDINAL_WHILE = re.compile(
    rf"{PREFACE}(?:(?P<front>{FORE_AFT}){TO}{WHILE_MOVE}|(?P<progress>전진|후진)하)면서{SYNC}"
    rf"(?P<side>{LATERAL}){TO}(?:도)?{SYNC}{WALK}{END}"
)
OBLIQUE = re.compile(
    rf"{PREFACE}(?P<side>{LATERAL})(?:{TO})?(?P<front>{FORE_AFT})"
    rf"(?:를향해|{TO})?(?:비스듬히|사선으로)(?:{WALK}|물러나|나아가){END}"
)


def forward_with_amount(amount):
    return rf"(?:{FORWARD}{amount}|{amount}{FORWARD})"


SHORT_FORWARD = re.compile(rf"{PREFACE}{forward_with_amount(SHORT_AMOUNT)}{STEP_WALK}{END}")
MULTI_STEP_FORWARD = re.compile(rf"{PREFACE}{forward_with_amount(MULTIPLE_STEPS)}{STEP_WALK}{END}")
INCOMPLETE_STEP_FORWARD = re.compile(rf"{PREFACE}{forward_with_amount(INCOMPLETE_STEP)}{STEP_WALK}{END}")
UNKNOWN_FORWARD_AMOUNT = re.compile(
    rf"{PREFACE}(?:(?P<first>[가-힣]{{1,5}})만[가-힣]{{0,2}}{FORWARD}|"
    rf"{FORWARD}(?P<second>[가-힣]{{1,5}})만(?:더)?){WALK}{END}"
)
UNSUPPORTED_FORWARD_OBJECT = re.compile(rf"{PREFACE}{FORWARD}(?:이거|그거|저거)(?:를)?{WALK}{END}")
CONTINUATION_MODIFIERS = frozenset(("계속", "그냥", "쭉", "직진", "이번", "한번", "앞으로"))
FORWARD_DISTANCE_QUESTION = Intent(
    "clarify", target="forward_distance",
    question="얼마나 앞으로 갈까요? ‘앞으로 조금만 가’ 또는 ‘앞으로 계속 가’라고 말해 주세요.",
)
MULTI_STEP_QUESTION = Intent(
    "clarify", target="forward_distance",
    question="짧게 한 걸음 앞으로 갈까요? ‘앞으로 한 걸음만 가’ 또는 ‘앞으로 계속 가’라고 말해 주세요.",
)
SOFT_FORWARD_MORE = re.compile(rf"{PREFACE}{FORWARD}(?:조금|살짝|좀)(?:만)?더(?:요)?")
FORWARD_OPINION = re.compile(
    rf"{PREFACE}앞(?:쪽)?으로(?:도)?(?:조금|살짝|좀)?(?:좋은가|좋은가요|좋을까|좋을까요)"
)


FORWARD_PERMISSION = re.compile(
    rf"{PREFACE}(?:{FORWARD}(?:좀)?|{forward_with_amount(SHORT_AMOUNT)}|"
    rf"{forward_with_amount(MULTIPLE_STEPS)}|{forward_with_amount(INCOMPLETE_STEP)})"
    r"(?:가|걸어가|걸어|움직여|이동해|내딛어|내디뎌)도"
    r"(?:돼(?:요)?|되나(?:요)?|될까(?:요)?|되겠어(?:요)?|괜찮(?:아(?:요)?|을까(?:요)?))"
)


def bounded_request(text, moving):
    """Explicit new requests take priority over the ordinary direction-only grammar."""
    words = compact(text)
    if FORWARD_PERMISSION.fullmatch(words):
        return IGNORE
    turn = None
    if SPOKEN_HALF_TURN.fullmatch(text):
        angular = compact(text.replace("°", "도"))
        turn = HALF_TURN.fullmatch(angular) or OPPOSITE_BODY.fullmatch(angular)
    if turn:
        yaw = -PIVOT_YAW if (turn["side"] or "").startswith(("오른", "우")) else PIVOT_YAW
        kind = "brake_then_turn" if moving or turn["brake"] else "sequence"
        return Intent(kind, (0., 0., yaw), target="half_turn",
                      after_s=HALF_TURN_SECONDS if kind == "sequence" else None)
    if SPOKEN_FORWARD_STEPS.fullmatch(text):
        if SHORT_FORWARD.fullmatch(words) or SOFT_FORWARD_MORE.fullmatch(words):
            return Intent("sequence", (.32, 0., 0.), target="short_forward", after_s=3.)
        if INCOMPLETE_STEP_FORWARD.fullmatch(words):
            return FORWARD_DISTANCE_QUESTION
        if MULTI_STEP_FORWARD.fullmatch(words):
            return MULTI_STEP_QUESTION
    punctuated_arm = PUNCTUATED_ARM_CORRECTION.fullmatch(text) and ARM_RAISE.fullmatch(words)
    if not SPOKEN_DIRECTION_ONLY.fullmatch(text) and not punctuated_arm:
        return None
    braked = BRAKED_PIVOT.fullmatch(words)
    if braked:
        return Intent("brake_then_turn",(0.,0.,pivot_yaw(braked["side"])))
    if FORWARD_OPINION.fullmatch(words):
        return IGNORE
    simultaneous = LONGITUDINAL_WHILE.fullmatch(words)
    if simultaneous:
        direction = simultaneous["front"] or ("뒤" if simultaneous["progress"]=="후진" else "앞")
        return diagonal_motion(direction,simultaneous["side"])
    diagonal = LATERAL_WHILE.fullmatch(words) or OBLIQUE.fullmatch(words)
    if diagonal:
        return diagonal_motion(diagonal["front"],diagonal["side"])
    arm = ARM_RAISE.fullmatch(words)
    if arm:
        side = "left" if arm["side"] == "왼" else "right"
        target = "single_small" if any(mark in arm["qualifiers"] for mark in ("살짝", "조금", "약간", "좀")) else "single_up"
        return Intent("arm", sides=(side,), target=target)
    amount = UNKNOWN_FORWARD_AMOUNT.fullmatch(words)
    unknown_amount = amount is not None and (amount["first"] or amount["second"]) not in CONTINUATION_MODIFIERS
    if unknown_amount or UNSUPPORTED_FORWARD_OBJECT.fullmatch(words):
        return FORWARD_DISTANCE_QUESTION
    return None

def direct_motion(text):
    words = compact(text)
    pivot = PIVOT.fullmatch(words) or BRAKED_PIVOT.fullmatch(words)
    if pivot:
        side = pivot["side"] or "왼쪽"
        yaw = pivot_yaw(side)
        return Intent("brake_then_turn" if pivot["brake"] else "turn", (0., 0., yaw))
    diagonal = DIAGONAL.fullmatch(words)
    if diagonal is None and SPOKEN_DIRECTION_ONLY.fullmatch(text):
        diagonal = ELLIPTICAL_DIAGONAL.fullmatch(words)
    if diagonal is None:
        return None
    fore_aft = diagonal["front"] or diagonal["other_front"] or "앞"
    side = diagonal["side"] or diagonal["other_side"]
    return diagonal_motion(fore_aft,side)


def diagonal_motion(fore_aft,side):
    vx = -.19 if fore_aft.startswith(("뒤", "뒷")) else .19
    vy = -.19 if side.startswith(("오른", "우")) else .19
    return Intent("move",(vx,vy,0.))


def pivot_yaw(side):
    return -PIVOT_YAW if (side or "").startswith(("오른","우")) else PIVOT_YAW
