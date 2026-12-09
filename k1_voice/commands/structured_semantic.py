"""Ground the optional structured Korean model in the regular controller's typed intents."""
import re

from .intent import IGNORE, compact, resolve, turn_is_negated
from .semantic import GENERAL_QUESTION, UNSAFE_OR_AMBIGUOUS, candidate, proposal


OPTIONS = {'IGNORE': '잡담·인용·관찰·타인에게 전한 말·금지뿐인 말',
 'ASK': '확인 필요, 불완전/지원 불가/알아듣기 어려움',
 'ASK_SIDE': '옆걸음의 좌우가 빠짐',
 'ASK_TURN': '회전 방향이 빠지거나 돌고 있지 않음',
 'HOLD': '현재 동작·진행·자세 유지, 멈추지 말고 계속',
 'STOP': '지금 전체 정지 후 기립',
 'FWD': '전진',
 'BACK': '후진',
 'LEFT': '왼쪽 옆이동',
 'RIGHT': '오른쪽 옆이동',
 'DIAG_FL': '앞-왼 대각선',
 'DIAG_FR': '앞-오른 대각선',
 'DIAG_BL': '뒤-왼 대각선',
 'DIAG_BR': '뒤-오른 대각선',
 'TURN_L': '제자리 좌회전',
 'TURN_R': '제자리 우회전',
 'CURVE_FL': '전진 좌곡선',
 'CURVE_FR': '전진 우곡선',
 'CURVE_BL': '후진 좌곡선',
 'CURVE_BR': '후진 우곡선',
 'TIGHTEN': '진행 중 같은 쪽 회전을 강하게, 반경 줄임',
 'SOFTEN': '진행 중 같은 쪽 회전을 약하게, 반경 늘림',
 'ARM_L_UP': '왼팔 올림',
 'ARM_R_UP': '오른팔 올림',
 'ARMS_UP': '양팔 올림',
 'ARM_L_DOWN': '왼팔 내림',
 'ARM_R_DOWN': '오른팔 내림',
 'ARMS_DOWN': '양팔 내림',
 'ARM_L_MORE': '왼팔 더 올림',
 'ARM_R_MORE': '오른팔 더 올림',
 'ARMS_MORE': '양팔 더 올림',
 'BEND': '몸통 앞 굽힘',
 'UPRIGHT': '몸통만 펴기',
 'FWD_THEN_STOP': '앞으로 갔다가 멈춤'}

RENAME = {
    "FWD": "FORWARD", "TURN_L": "TURN_LEFT", "TURN_R": "TURN_RIGHT",
    "ARM_L_UP": "ARM_LEFT", "ARM_R_UP": "ARM_RIGHT", "ARMS_UP": "ARM_BOTH",
    "ARM_L_DOWN": "DOWN_LEFT", "ARM_R_DOWN": "DOWN_RIGHT",
    "CURVE_FL": "CURVE_LEFT", "CURVE_FR": "CURVE_RIGHT",
}


def eligible(text):
    words = compact(text)
    additional = re.search(r"(?:앞|뒤|왼쪽|오른쪽)[가-힣]{0,12}(?:걸어|옮겨|물러)|(?:속도|속력|빠르기).{0,8}그대로", words)
    return candidate(text) or bool(additional and not re.search(UNSAFE_OR_AMBIGUOUS, words))


def ground(text, code, velocity, pending):
    existing = resolve(text, velocity, pending)
    if existing.kind != "ignore":
        return existing
    if code in ("IGNORE", "STOP") or re.search(UNSAFE_OR_AMBIGUOUS, compact(text)):
        return IGNORE
    if turn_is_negated(text) and code.startswith(("TURN_", "CURVE_")):
        return IGNORE
    if code in ("TIGHTEN", "SOFTEN", "ARM_L_MORE", "ARM_R_MORE", "ARMS_MORE", "FWD_THEN_STOP",
                "CURVE_BL", "CURVE_BR"):
        # Relative edits, timed actions and reverse arcs keep the exact typed grammar's authority.
        return GENERAL_QUESTION
    return proposal(text, RENAME.get(code, code), velocity)
