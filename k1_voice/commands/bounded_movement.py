"""Extract one explicit short translation from a whole Korean request clause."""
import re
from typing import NamedTuple

from .intent import compact


PREFIX = re.compile(
    r"^(?:(?:지금있는(?:데|자리)(?:에)?서|지금자리에서|여기서|거기서|지금은|이제|그럼|그러면|"
    r"이번에는|이번엔|우선|일단|야|실례지만|괜찮으면|부탁인데|아니야|아니|아냐|그렇게말고|그게아니라|지금|다시|그냥)){1,4}"
)
DIRECTION = r"(?:앞(?:쪽)?|뒤(?:쪽)?|왼(?:쪽|편)|오른(?:쪽|편)|좌측|우측)(?:으?로)"
AXIS = re.compile(rf"(?P<direction>{DIRECTION})(?:는)?")
LATERAL_TOPIC = re.compile(r"^옆(?:쪽)?으로(?:갈|걸을|움직일|이동할)(?:건데|거니까)(?=(?:왼|오른|좌측|우측))")
REPEATED_VERB = re.compile(r"^(가|걷|움직이|이동하|비키|옮기)긴\1(?:는데|지만)")
AMOUNT = re.compile(r"(?:딱|아주|진짜)?(?:(?:조금|쪼금|쬐금|쬐끔|조끔|찔끔|약간)(?:만)?|살짝(?:만)?|(?:좀|쫌)만|짧게(?:만)?|잠깐(?:만)?)(?:더)?")

EXTENT = re.compile(
    r"(?:(?:정확히|대략|약|딱)?(?:[0-9]+|한|두|세|네|다섯|열|스무)"
    r"(?:센티미터|센티|미터|킬로미터|밀리미터|발짝|걸음|칸|초|분)(?:만|쯤|정도)?"
    r"|(?:저기|표시|벽|목표지점|문|모퉁이)(?:앞|옆)?까지)"
)
UNRESOLVED_LIMIT = re.compile(r"^(?:[0-9가-힣]{1,8})(?:만큼만?|만)")
TRAVEL_CONCESSION = re.compile(r"^(?:걸어가|가|걷|움직이|옮기|비키|이동하)되")


class QualifiedTranslation(NamedTuple):
    direction: str
    has_verb: bool
    requires_extent: bool


# A limit may be self-corrected while keeping the direction: forward, but not far.
LIMIT_CORRECTION = re.compile(
    rf"^(?P<direction>{DIRECTION})?"
    r"(?:너무)?(?:많이|멀리|계속|쭉|몇걸음씩)(?:(?:걸어가|가|걷|움직이|이동하)지(?:는)?)?말고"
)
TRAILING_LIMIT = re.compile(r"(?:많이|멀리)(?:가|걷|움직이)지(?:는)?말고$")
REQUEST_END = (r"(?:봐|봐줘|보자|볼래|보세요|봐주세요|줘|주자|주세요|주겠어|"
               r"줄래|주실래|주실수있어|줄수있어|주시겠어|보면돼|보면됩니다|자|요)?(?:요)?")
REQUEST = re.compile(
    rf"(?:걸어가|걸어|가|나와|움직여|옮겨|비켜|이동해){REQUEST_END}"
    r"|(?:가면|걸어가면|걸으면|움직이면|옮기면|비키면|이동하면)(?:돼(?:요)?|됩니다)"
    rf"|(?:가는|걷는|움직이는|옮기는|비키는|이동하는)(?:것|거)만해{REQUEST_END}"
)
TRAVEL_THEN_REST = re.compile(
    r"(?:갔다가|가고(?:나서는?|나면)?|가다가|가서|걸었다가|걸어갔다가|걷고(?:나서)?|걸어가고|걷다가|"
    r"걸어서|움직였다가|움직이고|옮겼다가|옮기고|비켰다가|비키고(?:나서)?|이동했다가)"
    r"(?:이제|거기서|거기|그자리에(?:서)?|그대로|가만히)?"
    r"(?:멈추자|멈춰|정지해|서있으면돼|서있어|서|있어|기다려)"
    + REQUEST_END
)


def bounded_request(text):
    """Match a whole move or move-then-rest request; retain explicit quantities for clarification."""
    # Retain common written units before compact() strips Latin characters.
    text = re.sub(r"(?<=[0-9])\s*cm(?![a-z])", "센티", text, flags=re.I)
    text = re.sub(r"(?<=[0-9])\s*m(?![a-z])", "미터", text, flags=re.I)
    words = compact(text)
    if not EXTENT.search(words) and text.rstrip().endswith(("?", "？")) and re.search(r"면(?:돼|됩니다)(?:요)?$", words):
        return None
    if "만" not in words and not (AMOUNT.search(words) or EXTENT.search(words)):
        return None
    words = PREFIX.sub("", words, count=1)
    if (correction := LIMIT_CORRECTION.match(words)):
        tail = words[correction.end():]
        words = tail if AXIS.search(tail) else (correction["direction"] or "") + tail
    words = LATERAL_TOPIC.sub("", words, count=1)
    words = TRAILING_LIMIT.sub("", words, count=1)
    extent = EXTENT.search(words)
    if extent:
        words = words[:extent.start()] + words[extent.end():]
    directions = list(AXIS.finditer(words))
    if len(directions) != 1:
        return None
    direction = directions[0]
    remainder = words[:direction.start()] + words[direction.end():]
    remainder = REPEATED_VERB.sub("", remainder, count=1)
    remainder = TRAVEL_CONCESSION.sub("", remainder, count=1)
    amounts = list(AMOUNT.finditer(remainder))
    if len(amounts) > 1:
        return None
    if not amounts and not extent:
        # An unfamiliar explicit limit must never turn a request into an indefinite walk.
        unknown = UNRESOLVED_LIMIT.match(remainder)
        if not unknown or not REQUEST.fullmatch(remainder[unknown.end():]):
            return None
        return QualifiedTranslation(direction["direction"], True, True)
    travel = AMOUNT.sub("", remainder, count=1)
    if travel and not (REQUEST.fullmatch(travel) or TRAVEL_THEN_REST.fullmatch(travel)):
        return None
    return QualifiedTranslation(direction["direction"], bool(travel), bool(extent))
