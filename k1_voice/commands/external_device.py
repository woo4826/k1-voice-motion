"""Scope an explicitly named appliance and a separately addressed K1 command."""
import re

from .intent import IGNORE, STOP
from .movement_language import resolve_movement


# Whole-clause matching keeps location phrases such as "청소기 옆을 지나" available
# to the ordinary movement resolver. Omitted objects cannot identify an appliance.
_DEVICE = r"(?:로봇(?:진공)?청소기|진공청소기|청소기|팟캐스트|오디오북|오디오|라디오|재생기|플레이어|동영상|영상|음악|노래)"
_PREFIX = r"(?:지금|듣던|듣는|틀어놓은|듣고있는|샤오미|그|이|저|내|우리|좀|방금)*"
_TARGET = rf"{_PREFIX}{_DEVICE}(?:을|를|은|는|만|에서)?"
_MODIFIER = r"(?:지금|잠시만?|잠깐만?|좀|그만|재생을?|한에피소드|한편|다음편으로|앞으로)*"
_ENDING = r"(?:해)?(?:줘요?|주세요|줄래(?:요)?|주시겠어요|줄수있어(?:요)?|부탁해(?:요)?|요)?"
_DEVICE_ACTION = r"(?:멈춰|(?:일시)?정지|중지|꺼|켜|돌려|틀어|넘겨|활성화|시작해|재생해)"
# An optional speaker is the destination of the media command. A preceding
# explicit prohibition against stopping the robot leaves its current motion intact.
_AUDIO_OUTPUT = r"(?:(?:블루투스)?스피커(?:에서|로))?"
_NO_ROBOT_STOP = r"(?:(?:너(?:는|도)?)?(?:서지|멈추지)말고)?"
_ONLY_DEVICE = re.compile(rf"{_NO_ROBOT_STOP}{_AUDIO_OUTPUT}{_TARGET}{_MODIFIER}{_DEVICE_ACTION}{_ENDING}")

# A named appliance can be aimed, or its audio panned, without addressing K1.
_DEVICE_DIRECTION = re.compile(
    rf"{_TARGET}(?:왼(?:쪽|편)|오른(?:쪽|편)|좌측|우측)(?:으?로)(?:좀)?"
    rf"(?:틀어|돌려|옮겨|해){_ENDING}"
)

_COORDINATE = r"(?:멈추고|(?:일시)?정지하고|끄고|켜고|틀고|틀어놓고|돌리고)"
_AFTER_DEVICE = r"(?:멈춘|(?:일시)?정지한|끈|켠|튼|돌린)(?:다음|뒤)(?:에)?"
_OBSERVED_EVENT = re.compile(
    rf"{_PREFIX}{_DEVICE}(?:재생)?(?:이|가)"
    r"(?:멈추면|끝나면|꺼지면|켜지면|(?:멈춘|끝난|꺼진|켜진)(?:다음|뒤)(?:에)?)"
    r"[,.!?…]?(?:로봇)?너(?:는|도)(?P<tail>[가-힣]+)"
)
_ADDRESSED_ROBOT = re.compile(
    rf"{_TARGET}{_MODIFIER}(?:(?P<after>{_AFTER_DEVICE})|{_COORDINATE})"
    r"[,.!?…]?(?:로봇)?너(?:는|도)(?P<tail>[가-힣]+)"
)
_STAND = re.compile(r"(?:이제|거기서|여기서|지금|가만히|그대로)*(?:서|서있어|멈춰|정지해)(?:요|줘|주세요)?")
_TRAVEL = re.compile(
    r"(?:지금|이제|일단|다시)*(?:앞쪽?|뒤쪽?|왼쪽|오른쪽|좌측|우측)(?:으로|로)"
    r"(?:가|걸어가|걸어|움직여|옮겨)(?:줘|주세요|요)?"
)


def explicit_device_intent(text, applied_velocity, pending):
    """Return the scoped robot intent, or None to use the existing resolver."""
    if not text or len(text) > 180:
        return None
    clause = re.sub(r"\s+", "", text.strip()).rstrip(".!?…。？！")
    if _ONLY_DEVICE.fullmatch(clause) or _DEVICE_DIRECTION.fullmatch(clause):
        return IGNORE
    event = _OBSERVED_EVENT.fullmatch(clause)
    if event and (_STAND.fullmatch(event["tail"]) or _TRAVEL.fullmatch(event["tail"])):
        return IGNORE
    joint = _ADDRESSED_ROBOT.fullmatch(clause)
    if joint is None:
        return None
    # The receiver cannot know that the external device has completed its action.
    tail = joint["tail"]
    if joint["after"] is not None:
        return IGNORE if _STAND.fullmatch(tail) or _TRAVEL.fullmatch(tail) else None
    if _STAND.fullmatch(tail):
        return STOP
    if _TRAVEL.fullmatch(tail):
        return resolve_movement(tail, applied_velocity, pending)
    return None
