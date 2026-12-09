"""Recognize an instruction to keep the current motion without scheduling a command."""
import re

from .natural_stop import strip_acknowledgement


# Match a complete utterance. A naked manner adverb, permission question, or a
# motion quoted inside a longer statement cannot supply the imperative.
_LEAD = r"(?:그래|응|야|아니|이제|아직은?|지금은?|그냥|여기서(?:는)?|방금){0,4}"
_STOP = r"(?:멈추|정지하|서)"
_DENY_STOP = (
    rf"(?:{_STOP}지(?:는)?(?:말고|마(?:요|세요)?)|"
    rf"{_STOP}라는(?:거|게|것|얘기|뜻|말)(?:이|가|은|는)?"
    r"(?:아니(?:야|에요|라)|아냐)|"
    r"(?:멈출|설)(?:때(?:가)?아니야|필요(?:가)?없어)|안서도돼)"
)
_REFERENCE = (
    r"(?:(?:지금|방금)?(?:가던|걷던|하던|가(?:고있)?는|걷는|하(?:고있)?는)"
    r"(?:(?:길|방향|속도)(?:은|는|으?로)?(?:그대로)?|(?:걸)?대로)|"
    r"(?:그대로|이대로|지금대로|지금처럼|그렇게|(?:그|이|지금)속도(?:로|그대로))|"
    r"(?:속도(?:도|랑)|방향(?:도|이랑))(?:속도|방향)(?:도|은|는)?(?:지금처럼|그대로))"
    r"(?:만)?"
)
_CUE = rf"(?:{_REFERENCE}|계속(?:해서)?|쭉|(?:좀|조금)더)"
_CONTEXT = (
    rf"(?:{_DENY_STOP}|"
    r"(?:속도|방향)(?:은|는)?바꾸지말고|다른쪽으로가지말고|"
    r"(?:그|지금)?속도(?:가|는)?(?:딱)?(?:좋아|괜찮아)|"
    r"(?:다)?안(?:왔어|끝났어)|"
    r"내가(?:다시)?(?:부를|말할)때까지|"
    r"멈출(?:때|시점)(?:은|는)?내가말할게|"
    rf"(?:{_REFERENCE}|속도(?:는)?지금처럼)(?:두고))"
)
_POLITE = r"(?:줘|주세요|줄래요?|주겠어|주면(?:돼요?|됩니다)|봐(?:요)?|보면돼요?|보자|요)?"
_GO = rf"(?:(?:가|걸어가|걸어|걷고있어|움직여){_POLITE}|가자|걸어가자|걷자|(?:가|걸어가)면돼요?|걸으면돼요?)"
_REPEAT = rf"(?:{_CUE}){{1,3}}(?:{_GO}|유지해{_POLITE}|유지하자)"
_POST = r"(?:(?:내가)?(?:뒤|옆)에서(?:볼게|보고있을게))?"
_REQUEST = re.compile(
    rf"{_LEAD}(?:{_CONTEXT}{_LEAD})?(?:{_REPEAT}|"
    rf"지금하던걸계속해{_POLITE}|유지해{_POLITE}{_REFERENCE}){_POST}"
)


_KEEP_WALKING = re.compile(
    rf"{_LEAD}(?:(?:발|걸음|발걸음|움직임)(?:은|을|는)?)?"
    rf"{_STOP}(?:지|진)(?:는)?(?:말아(?:줘|주세요|줄래요?|요)|마(?:요|세요)?)"
)


def asks_to_continue(text):
    """True only for a full, immediately actionable request to preserve state."""
    if not text or len(text) > 300:
        return False
    stripped = strip_acknowledgement(text)
    if not re.fullmatch(r"[가-힣\s,.!?…。？！]+", stripped):
        return False
    # In ASR a bare ongoing verb with a question mark usually asks about a state.
    if stripped.endswith(("?", "？")) and not re.search(r"(?:줄래요?|주겠어)\s*[?？]$", stripped):
        return False
    words = re.sub(r"[\s,.!?…。？！]", "", stripped)
    return bool(_REQUEST.fullmatch(words) or _KEEP_WALKING.fullmatch(words))
