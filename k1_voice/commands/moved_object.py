"""Distinguish bringing or moving a named object from driving the robot's base."""
import re


_DIRECTION = r"(?:앞(?:쪽)?으로|뒤(?:쪽)?(?:으)?로|(?:왼|오른)(?:쪽|편)으로|(?:좌측|우측)으로)"
_ADVERB = r"(?:아주|조금만|조금|살짝만|살짝|잠깐만|잠깐|좀|다시|더|바로)"
# A particle identifies unseen nouns too. For particle-free ASR require a common
# tangible referent. Manner adverbs between the direction and verb are not objects.
_OBJECT = r"(?:[가-힣]{1,14}(?:을|를)|(?:이거|그거|저거|공|짐|상자|박스|의자|책상|가방|책|장난감|수레|물건))"
_REQUEST = r"(?:줘(?:봐|요)?|주(?:라|세요)|봐(?:줄래요?|줘|요)?|줄래요?|요)?"
_DIRECTED = re.compile(
    rf"{_DIRECTION}(?:{_ADVERB}){{0,3}}(?:(?P<object>{_OBJECT})(?:{_ADVERB}){{0,3}})?"
    rf"(?P<verb>가져와|가져가|옮겨|움직여|밀어|굴려){_REQUEST}$"
)
_BEFORE = re.compile(rf"(?P<object>{_OBJECT})(?:{_ADVERB}){{0,2}}$")
_SELF = {"몸을", "온몸을", "걸음을", "발을", "양발을", "발걸음을", "무게중심을", "중심을"}


def asks_to_move_object(text):
    # Physical qualifiers can occur on either side of the direction; no
    # transport command is grounded by interpreting the first syllable of 가져와 as 가.
    spans = list(re.finditer(r"[가-힣]", text))
    words = "".join(m[0] for m in spans)
    request = _DIRECTED.search(words)
    if not request:
        return False
    if request["verb"] in ("가져가", "가져와"):
        return True
    match = request if request["object"] else _BEFORE.search(words[:request.start()])
    if not match:
        return False
    # Recover the final original noun, e.g. “신발을” versus “발을”. A
    # possessive or a vocative before the noun is often compacted by ASR.
    start, end = match.span("object")
    original = text[spans[start].start():spans[end - 1].end()]
    return re.findall(r"[가-힣]+", original)[-1] not in _SELF
