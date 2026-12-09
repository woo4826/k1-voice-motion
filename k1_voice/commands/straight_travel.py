"""Ground a direct walking request with a companion or an explicit no-turn constraint."""
import re


ADDRESS = r"(?:(?:자|그래|그럼|그렇게|우리|나랑|저랑|같이|함께|지금|이제|그냥|그대로|계속|쭉)\s*){0,5}"
AXIS = r"(?P<axis>앞(?:쪽)?|뒤(?:쪽)?|왼(?:쪽|편)|오른(?:쪽|편))(?:으?로)"
MANNER = r"(?:(?:같이|함께|좀|쭉|계속|그대로)\s*){0,3}"
WALK = r"(?:가|걸어(?:가)?|움직여)(?:\s*(?:자|요|줘(?:요)?|주세요|봐(?:요)?|보자|볼래(?:요)?|줄래(?:요)?))?"
REQUEST = re.compile(rf"{ADDRESS}{AXIS}\s*{MANNER}{WALK}")
INVITATION = re.compile(r"나랑|저랑|우리|같이|함께")
CONTINUE = re.compile(r"계속|쭉|그대로")
NO_TURN = (
    r"(?:(?:제자리에서|몸(?:을|은)?)\s*)?"
    r"(?:돌(?:리)?지(?:는)?|회전(?:은|을)?\s*하지(?:는)?)\s*"
    r"(?:말고|마(?:세요|요)?|말아\s*줘(?:요)?)"
)
LEADING_BAN = re.compile(rf"^(?:{NO_TURN})\s*[,，.]?\s*")
TRAILING_BAN = re.compile(rf"[\s,，.]*{NO_TURN}$")


def straight_request(text):
    if not text or len(text) > 130 or not re.fullmatch(r"[가-힣\s.,，!?…。？！]+", text):
        return None
    sentence = text.strip()
    cleaned = sentence.rstrip(".!?。！？").strip()
    if sentence.endswith(("?", "？")) and not re.search(r"(?:볼래|줄래)요?$", cleaned):
        return None
    leading = LEADING_BAN.match(cleaned)
    trailing = TRAILING_BAN.search(cleaned) if leading is None else None
    clause = cleaned
    if leading:
        clause = cleaned[leading.end():]
    elif trailing:
        clause = cleaned[:trailing.start()]
    clause = clause.strip(" .,，")
    if leading is None and trailing is None and not INVITATION.search(clause):
        return None
    walk = REQUEST.fullmatch(clause)
    if walk is None:
        return None
    return walk["axis"], bool(CONTINUE.search(clause))
