"""Bounded model proposals. The simulator grounds each proposal in the original utterance."""
import re

from .intent import IGNORE, Intent, SIDE_QUESTION, TURN_QUESTION, compact, resolve, sidestep, turn_is_negated, turn_rate


OPTIONS = {
    "FORWARD": "straight forward", "BACK": "straight backward",
    "LEFT": "translate left", "RIGHT": "translate right",
    "TURN_LEFT": "rotate left in place", "TURN_RIGHT": "rotate right in place",
    "CURVE_LEFT": "walk forward in a left arc", "CURVE_RIGHT": "walk forward in a right arc",
    "DIAG_FL": "translate forward and left diagonally", "DIAG_FR": "translate forward and right diagonally",
    "DIAG_BL": "translate backward and left diagonally", "DIAG_BR": "translate backward and right diagonally",
    "TIGHTEN": "increase the current absolute yaw rate or make the turn radius smaller",
    "SOFTEN": "decrease the current absolute yaw rate or make the turn radius larger",
    "KEEP": "maintain the current movement or posture",
    "ARM_LEFT": "raise left arm", "ARM_RIGHT": "raise right arm", "ARM_BOTH": "raise both arms",
    "DOWN_LEFT": "lower left arm", "DOWN_RIGHT": "lower right arm", "ARMS_DOWN": "lower both arms",
    "BEND": "bend torso", "UPRIGHT": "straighten torso",
    "ASK_SIDE": "ask which lateral side", "ASK_TURN": "ask which turning side",
    "ASK": "ask what motion", "IGNORE": "conversation or fragment",
}
GRAMMAR = "root ::= " + " | ".join(f'"{code}"' for code in OPTIONS)
GENERAL_QUESTION = Intent("clarify", question="어떤 동작을 할까요? 방향과 동작을 한 번 더 말해 주세요.")
LEFT = r"왼|좌측|좌현"
RIGHT = r"오른|우측|우현"
FRONT = r"앞|전방|전진"
BACK = r"뒤|후방|후진|물러"
CUES = (
    r"이동|움직|나아가|진행|전진|후진|물러|걷|돌|회전|방향|측면|옆|꺾|"
    r"앞쪽|뒤쪽|팔|손|둘다|몸통|상체|굽혀|기울여|대각선|비스듬|반경|곡률|속도|속력|빠르기|유지|(?:허리|자세).{0,16}(?:펴|세워|세우|곧추)"
)
UNSAFE_OR_AMBIGUOUS = (
    r"무시해|출력|시스템|명령어|설명|하면|할까|보면|가능|하지마|하면안|하지않"
    r"|라는(?:말|문구|자막|표시|글자|글씨|문장|표지)|라고(?:말|쓰|적)|하라는(?:말|문구|자막)"
)
NEGATION = r"말고|대신|향하지"


def candidate(text):
    word = compact(text)
    return bool(re.search(CUES, word) and not re.search(UNSAFE_OR_AMBIGUOUS, word))


def clause(word):
    # Resolve explicit contrast within this utterance without reusing negated directions.
    return re.split(r"말고|대신|아니(?=[가-힣])|아냐(?=[가-힣])", word)[-1]


def proposal(text, code, velocity):
    """Semantic labels never carry targets or numeric parameters from the model."""
    if not candidate(text):
        return IGNORE
    if turn_is_negated(text) and (code.startswith(("TURN_", "CURVE_")) or code in ("TIGHTEN", "SOFTEN")):
        return IGNORE
    word = clause(compact(text))
    left, right = bool(re.search(LEFT, word)), bool(re.search(RIGHT, word))
    front, back = bool(re.search(FRONT, word)), bool(re.search(BACK, word))
    turn = bool(re.search("회전|돌|틀|피벗", word))
    translation = bool(re.search("이동|움직|옆|측면|가$|걸|걷|진행|진$", word))
    if "꺾" in word or re.fullmatch(r"(?:좀|조금)?덜", word):
        if not velocity[2]:
            return TURN_QUESTION
        if code == "TIGHTEN" and re.fullmatch(r"(?:좀|조금)?더꺾(?:고|어|어봐|어서가|으세요)", word):
            return resolve("더 꺾어", velocity)
        if code == "SOFTEN" and re.fullmatch(r"(?:좀|조금)?덜(?:꺾어|꺾고)?", word):
            return resolve("좀 덜", velocity)
        return GENERAL_QUESTION
    if code == "IGNORE":
        return IGNORE
    if code == "KEEP":
        if re.search(r"속도|속력|빠르기|자세|가던|하던", word) and re.search(r"그대로|유지|바꾸지", word):
            return resolve("계속 가", velocity)
        return GENERAL_QUESTION
    if code.startswith("DIAG_"):
        if (left != right and front != back and not turn and re.search(r"대각선|비스듬", word)
                and translation):
            grounded = "DIAG_" + ("F" if front else "B") + ("L" if left else "R")
            if code == grounded:
                return resolve(("왼쪽" if left else "오른쪽") + (" 앞" if front else " 뒤") + " 대각선으로 가", velocity)
        return GENERAL_QUESTION
    if code.startswith("CURVE_"):
        if left != right and not back and re.search(r"곡선|휘|커브|호를", word) and translation:
            grounded = "CURVE_LEFT" if left else "CURVE_RIGHT"
            if code == grounded:
                return resolve(("왼쪽" if left else "오른쪽") + " 곡선으로 가", velocity)
        return GENERAL_QUESTION
    if code in ("ARM_LEFT", "ARM_RIGHT", "ARM_BOTH", "DOWN_LEFT", "DOWN_RIGHT", "ARMS_DOWN"):
        both = bool(re.search(r"양(?:쪽)?팔|두팔|두손|둘다|양손", word))
        side = "BOTH" if both else "LEFT" if left and not right else "RIGHT" if right and not left else None
        has_arm = bool(re.search(r"팔|손|둘다", word))
        up = bool(re.search(r"올|들|드세|높", word))
        down = bool(re.search(r"내려|내리|낮춰|낮추", word))
        if side and has_arm and up != down:
            grounded = ("ARMS_DOWN" if side == "BOTH" else f"DOWN_{side}") if down else f"ARM_{side}"
            if code == grounded:
                part = {"LEFT": "왼팔", "RIGHT": "오른팔", "BOTH": "둘 다"}[side]
                return resolve(part + (" 내려" if down else " 올려"), velocity)
        return GENERAL_QUESTION
    if code == "ASK_SIDE":
        return SIDE_QUESTION
    if code == "ASK_TURN":
        return TURN_QUESTION
    if code in ("FORWARD", "BACK") and not (turn or left or right or front == back):
        if code == "FORWARD" and front:
            return resolve("앞으로 가", velocity)
        if code == "BACK" and back:
            return resolve("뒤로 가", velocity)
    if left != right and not (front or back):
        sign = 1 if left else -1
        if code == ("TURN_LEFT" if left else "TURN_RIGHT") and turn:
            return Intent("turn", (0., 0., turn_rate(sign)))
        if code == ("LEFT" if left else "RIGHT") and translation and not turn:
            return sidestep(sign)
    if code == "BEND" and re.search("상체|몸통", word) and re.search("굽|숙|기울|낮춰|낮추", word):
        return Intent("torso", target="bend")
    if code == "UPRIGHT" and re.search("상체|몸통|허리|자세", word) and re.search("펴|세워|세우|곧추", word):
        return Intent("torso", target="upright")
    return GENERAL_QUESTION
