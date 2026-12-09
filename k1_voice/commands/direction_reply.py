"""Parse answers to a question about direction using only the speaker's explicit choice."""
import re

from .intent import compact

AXIS = r"(?:앞(?:쪽|편)?|뒤(?:쪽|편)?|왼(?:쪽|편)|오른(?:쪽|편)|좌측|우측)"
LEAD = re.compile(r"^(?:(?:아니야|아니|아냐|응|음|어|아|네|예|맞아|그래|그럼|저기)){1,3}")
ENDING = (r"(?:으?로(?:요)?|이?요|이야|이예요|이에요|입니다|이맞아(?:요)?|"
          r"(?:을|를)?(?:말한거(?:야|예요)|말하는거(?:야|예요)|말이(?:야|에요)))?")
SHORT_ANSWER = re.compile(rf"(?P<axis>{AXIS}){ENDING}")
CONTRAST = re.compile(rf"(?:{AXIS})(?:으?로)?(?:은|는)?(?:이?아니라|말고)(?P<choice>{AXIS}{ENDING})")
UNSURE = re.compile(rf"(?:{AXIS})(?:인가(?:요)?|이었나(?:요)?|일까(?:요)?|인(?:것|거)같(?:기는|긴)?한데|일지도|인지모르겠어)")
ALTERNATIVE = re.compile(rf"{AXIS}(?:아니면|인지|또는){AXIS}(?:인지)?")
NEXT_REQUEST = re.compile(rf"{AXIS}(?:으?로)(?:(?:조금만|살짝|좀|계속))?(?:가|걸어|돌아)(?:봐|줘|주세요|요)?")


# These forms express a choice only when the receiver is already asking for an axis.
CURRENT_CHOICE = re.compile(r"^(?:이번에는|이번엔)")
POLITE_CHOICE = re.compile(
    rf"(?P<axis>{AXIS})(?:"
    r"으?로(?:좀)?(?:부탁(?:해(?:요)?|드려요|드립니다)|해(?:줘(?:요)?|주세요|주시겠어요))"
    r"|(?:을|를)(?:고를게|선택할게)(?:요)?)"
)
REJECTED_CHOICE = re.compile(rf"{AXIS}(?:으?로)?(?:은|는)?(?:말고|이?아니라)(?P<chosen>.+)")
WITHDRAW = re.compile(r"(?:방금|아까|그|이)?(?:말한)?(?:요청|부탁|명령)(?:은|는|을|를)?취소(?:해|할게)(?:줘|요)?")
PLAIN = re.compile(r"[가-힣\s,.，。!！…]+")


def direction_reply(text):
    """Return an explicit axis/command, an empty string for uncertainty, or None for another utterance."""
    if any(mark in text for mark in ('“','”','"',"'",'‘','’','「','」','『','』')):
        return None
    words = compact(text)
    body = LEAD.sub("", words, count=1)
    if PLAIN.fullmatch(text):
        if WITHDRAW.fullmatch(body):
            return "취소"
        current = CURRENT_CHOICE.sub("", body, count=1)
        rejected = REJECTED_CHOICE.fullmatch(current)
        selected = POLITE_CHOICE.fullmatch(rejected["chosen"] if rejected else current)
        if selected:
            return selected["axis"].replace("앞편","앞쪽").replace("뒤편","뒤쪽")
    choice = CONTRAST.fullmatch(body)
    answer = SHORT_ANSWER.fullmatch(choice["choice"] if choice else body)
    if answer:
        return "" if text.strip().endswith(("?", "？")) else answer["axis"].replace("앞편","앞쪽").replace("뒤편","뒤쪽")
    if UNSURE.fullmatch(body) or ALTERNATIVE.fullmatch(body):
        return ""
    if body != words and NEXT_REQUEST.fullmatch(body):
        return body
    return None
