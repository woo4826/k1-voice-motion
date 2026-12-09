"""Interpret direct Korean pose requests on a complete, unquoted clause."""
import re

from .intent import HOLD, Intent, STOP, compact


PREFIX = r"(?:(?:자|로봇아|이제|지금|다시|좀|조금|한번))*"
ENDING = r"(?:봐(?:주세요|줘요?|요)?|보자|보세요|볼래요?|줘요?|주세요|줄래요?|요)?"
BOW = re.compile(PREFIX + r"(?:(?:팔(?:은|을)두고)?(?:상체|몸통|몸|허리|가슴)(?:를|을|만)?"
                 r"(?:앞쪽으로|앞으로|좀|조금|살짝)*)?"
                 r"(?:숙여|숙이어|숙이세요|수그려|수그리어|수그리세요|굽혀|굽히세요)" + ENDING)
CROUCH_BODY = re.compile(
    PREFIX + r"(?:발을붙이고)?(?:몸|몸통)(?:을)?(?:작게)?(?:접고|말아)"
    r"(?:아래로)?(?:앉아|내려가)" + ENDING
)
CROUCH = re.compile(PREFIX + r"(?:(?:(?:몸|몸통|온몸)(?:을|만)?(?:조금|좀|살짝)?)?(?:웅크려|웅크리세요|쪼그려(?:앉아)?)|(?:몸|몸통|골반|자세)(?:을|를)?(?:좀|조금|살짝)?(?:낮춰|낮추어|낮추세요))" + ENDING)
RESET = re.compile(PREFIX + r"(?:(?:원래|원|기본)(?:서있던|서있을때)?자세로(?:다시)?(?:복귀(?:해)?|돌아(?:가|와)|서)?|리셋(?:해)?|똑바로(?:다시)?서)" + ENDING)

RESTORE_LABEL = r"(?:기본|초기|처음|원래|원)자세"
NAMED_RESTORATION = re.compile(
    PREFIX + rf"(?:{RESTORE_LABEL}(?:로)?(?:다시)?(?:복귀해|복구해|돌아가|돌아와|원위치해|리셋해)"
    rf"|{RESTORE_LABEL}(?:를|을)(?:다시)?(?:잡아|맞춰)"
    r"|자세(?:를)?(?:원래대로해|처음처럼맞춰)"
    r"|차렷(?:자세로(?:서|돌아가|돌아와)|하고(?:바르게|똑바로)서)?)" + ENDING
)
UPRIGHT_STANCE = re.compile(
    PREFIX + r"(?:(?:몸(?:통)?|상체)(?:을|를)?(?:펴고|세우고)|(?:머리(?:를)?들고)|"
    r"무릎(?:을)?펴고|일어서서)?"
    r"(?:(?:두발로|양발로|(?:그|이|제)자리에서|그자리에|그대로|똑바로|바르게|바로|곧게|제대로|바른자세로)+"
    r"(?:서|서세요|서있어|서있으세요|일어서|일어나|일어서세요|일어나세요)"
    r"|몸(?:을)?(?:곧게|똑바로)세워"
    r"|일어나서(?:그자리에|제자리에서)(?:서있어|서)"
    r"|몸(?:을)?(?:바로|곧게)세워서서있는상태로돌아와)" + ENDING
)
UPRIGHT_PERMISSION = re.compile(
    PREFIX + rf"(?:{RESTORE_LABEL}로(?:다시)?|똑바로|바르게|원래대로|차렷자세로)"
    r"(?:서|일어서|돌아가|돌아와|복귀해|리셋해)도"
    r"(?:돼(?:요)?|될까(?:요)?|되나(?:요)?|되겠어(?:요)?)"
)


def posture_permission(text):
    return UPRIGHT_PERMISSION.fullmatch(compact(text)) is not None


# Only explicit, complete standing/pose-reset requests own the whole-body reset.
EXPLICIT_RECOVERY = re.compile(
    PREFIX + r"(?:원래대로(?:다시)?서(?:세요)?|(?:기본)?자세(?:를)?리셋(?:해|하세요)?)" + ENDING
)


# A complete imperative after a time/location cue is distinct from 서서/서면.
STAND_NOW = re.compile(r"(?:(?:로봇아|자|이제|지금|일단|우선|바로|여기서|거기서|그자리에서|잠깐|그만))+서" + ENDING)
# Both parts must be affirmative and the second must end in a stationary pose.
CANCEL_THEN = re.compile(
    PREFIX + r"(?:아니야|아냐|아니(?!라))?" + PREFIX
    + r"(?:(?:현재|지금|하던|진행중인|예약한)?(?:동작|회전|보행|이동|걷는거)(?:을|를|은|는)?|다)?"
      r"취소(?:하고(?:나서)?|한(?:뒤|후)(?:에)?|해(?:줘요?|주세요|요)?)"
)
STAND_AFTER_CANCEL = re.compile(
    PREFIX + r"(?:(?:그냥|그대로|여기서|거기서|제자리에서|그자리에서|그자리에))*"
    r"(?:서있어|서있으세요|서|일어나|일어서)" + ENDING
)

LOW_STANCE = re.compile(PREFIX + r"(?:더|한층)?낮은자세로(?:가|해|맞춰|바꿔|있어)?" + ENDING)


def upright_from_supported_pose(text, settled):
    """Resolve a common final-syllable confusion only during a confirmed lower pose."""
    if not settled or not re.fullmatch(r"[가-힣 \t]+[.!。！]?",text.strip()):
        return None
    words=compact(text)
    if re.fullmatch(r"다시(?:똑바로|바르게|곧게)써(?:요|줘|주세요)?",words):
        return STOP
    return None


def direct_pose(text, crouched=False, *, primary_recovery=False):
    if any(mark in text for mark in ('"', "'", '“', '”', '‘', '’', '「', '」')):
        return None
    # Whisper may spell the Korean loanword 리셋 in Latin script.
    if re.fullmatch(r"reset\.?", text.strip(), re.IGNORECASE | re.ASCII):
        return STOP
    words = compact(text)
    if (not text.rstrip().endswith(("?", "？"))
            and re.fullmatch(r"(?:그|이|제)자리에서(?:똑바로|바르게|곧게)서주어(?:요)?",words)):
        return STOP
    if (primary_recovery and re.fullmatch(r"[가-힣 \t]+[.!。！]?", text.strip())
            and EXPLICIT_RECOVERY.fullmatch(words)):
        return STOP
    cancellation = CANCEL_THEN.match(words)
    if cancellation and not text.rstrip().endswith(("?", "？")):
        remainder = words[cancellation.end():]
        if RESET.fullmatch(remainder) or STAND_NOW.fullmatch(remainder) or STAND_AFTER_CANCEL.fullmatch(remainder):
            return STOP
    if LOW_STANCE.fullmatch(words):
        return HOLD if crouched else Intent("torso", target="crouch")
    if (STAND_NOW.fullmatch(words) or RESET.fullmatch(words)
            or NAMED_RESTORATION.fullmatch(words) or UPRIGHT_STANCE.fullmatch(words)):
        return STOP
    if CROUCH.fullmatch(words) or CROUCH_BODY.fullmatch(words):
        return Intent("torso", target="crouch")
    if BOW.fullmatch(words):
        return Intent("torso", target="bend")
    return None
