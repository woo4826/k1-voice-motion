"""Recognize an explicitly directed request or a direct instruction to the addressed robot."""
import re
from .attempt_capability import terminal_attempt_capability

from .moved_object import asks_to_move_object

# Arabic quantities, locations, subjects, conjunctions and quoted clauses are outside this grammar.
# Match the complete original utterance before correction rules can discard any clause.
PRESENTATION = re.compile(r"[가-힣\s,，]+[.!?…？！]*")
ADDRESS = r"(?:(?:야|실례지만)[,，]?|저[,，])?"

def patterns(axis, soft):
    preface = r"(?:(?:지금은|지금|이젠|이제|이번엔|이번에는|그럼|바로|여기서|거기서|다시|일단))*"
    extent = rf"(?:딱)?(?:{soft})"
    lead = (rf"{ADDRESS}{preface}(?P<short>{extent})?(?P<axis>{axis})(?:으로|로)(?:만)?"
            rf"(?P<after_short>{extent})?(?:좀|쭉|계속|그냥)?")
    move = r"(?:걸어가|걸어|가|비켜|옮겨|움직여|이동해|와)"
    # Benefactive 주 distinguishes a request for action from a question about capability.
    # Only these turn-openers can precede a complete personal request. Keep
    # the whole utterance so a place, an object, or an earlier quote cannot vanish.
    opening = r"(?:(?:아니야|아니|아냐|응|그래|자|로봇아)[,，]?|저기[,，]){0,2}"
    request = (rf"(?P<go>{move})(?:주세요|주라|봐요|봐줄래요?|줘(?:봐(?:요)?|요)?|주(?:실래(?:요)?|시겠(?:어|어요|니|습니까)|겠(?:어|어요|니))"
               rf"|(?:줄|주실)수(?:있겠(?:어|어요|니)|있을(?:까|까요)|있나요|있어(?:요)?))")
    guide = (rf"(?P<go>(?:걸어가면|가면|걸으면|비키면|옮기면|움직이면|이동하면|오면)"
             rf"|{move}(?:주면|주시면))(?:돼|돼요|됩니다)")
    return re.compile(opening+lead+request), re.compile(lead+guide)

def match_request(text, request_pattern, guide_pattern):
    raw = text.strip()
    if not PRESENTATION.fullmatch(raw):
        return None
    # Keep commas so that a deictic 저 (over there) cannot turn into a vocative.
    clause = re.sub(r"[\s.!?…？！]", "", raw)
    request = request_pattern.fullmatch(clause)
    if request:
        # Without a question mark the plain ability ending also reads as an offer ('I can go').
        if re.search(r"수있어요?$", clause) and not raw.endswith(("?", "？")):
            return None
        return request
    # A question about how to proceed can share all segmental words with a declarative instruction.
    if "?" in raw or "？" in raw:
        return None
    return guide_pattern.fullmatch(clause)

# On unclear inputs the older evidence resolver searches for motion words anywhere. These
# clause shapes carry a direction but do not authorize starting a move now.
AXIS_CUE = re.compile(r"앞(?:쪽)?(?:으로|을)|뒤(?:쪽)?(?:으?로|를)|(?:왼|오른)(?:쪽|편|측)(?:으?로)?")
MOTION_CUE = re.compile(r"걸어|걷|걸으|걸을|옮|비키|비켜|움직|가(?:면|주|줄|라|자|줘|다|야|세|요|봐|$)|갈수|돌(?:아|수)")
ABILITY = re.compile(r"(?:갈|걸어갈|걸을|옮길|비킬|움직일|이동할|돌|틀|꺾을)수(?:있|없)")
EMBEDDED_MODAL = re.compile(
    r"(?:[줄실]수(?:있|없)(?:다(?:는|고)|는(?:건|것|지))|"
    r"(?:가면|걸으면|비키면|움직이면|옮기면|오면|주면|주시면)(?:되는(?:지|건|거|것)|될(?:까|지)|되(?:나|니|죠|겠)))"
)
# Look for the case-marked subject and the predicate of a subordinate clause before the direction.
# "화면 앞으로" and "공원에서 앞으로" contain a noun/location but no such subordinate predicate.
IF_SUBJECT = re.compile(r"(?:^|\s)[가-힣]+(?:가|이|은|는)(?=\s)")
IF_END = re.compile(r"(?:[가-힣]{1,}(?:면|거든))\s*[,，]?\s*$")
# In casual speech a subject particle or ASR word boundary may be missing. For this
# secondary form, require a verbal conditional ending in a separate pre-direction clause.
# A noun like 화면 before a direction is insufficient. An omitted particle is common in speech.
NOMINAL_ENDINGS = ("화면", "도면", "정면", "표면", "측면", "뒷면", "앞면", "옆면", "후면", "서면")
POLITE_CONDITION = {"가능하면", "괜찮으면", "괜찮으시면", "그러면", "웬만하면", "이왕이면", "할수있으면"}
# A previously named actor other than the robot can be the subject of an ability/permission statement.
THIRD_SUBJECT = re.compile(r"(?:사람|친구|동생|아이|누나|엄마|아빠|강아지|버스|택시|자동차|차|기사님|학생)(?:이|가|은|는)$|(?:내가|제가|나는|저는|난|우리가|우리는)$")
GUIDE_END = re.compile(r"(?:가면|걸으면|비키면|움직이면|옮기면|오면|주면|주시면)(?:돼요?|됩니다)$")
DIRECT_AXIS = re.compile(r"(?:앞(?:쪽)?으로|뒤(?:쪽)?(?:으)?로|(?:왼|오른)(?:쪽|편)(?:으)?로)")

def conditional_ending(head):
    if head.endswith("거든"):
        return True
    if len(head) < 3 or not head.endswith("면") or head.endswith(NOMINAL_ENDINGS):
        return False
    # Productive -(으)면 follows a vowel or ㄹ; default consonant stems supply 으.
    # The Hangul final-consonant index is zero for a vowel and eight for ㄹ.
    return (ord(head[-2]) - ord("가")) % 28 in (0, 8)


def non_immediate_scope(text):
    if asks_to_move_object(text):
        return "other_object"
    words = re.sub(r"[^가-힣]", "", text)
    capability = terminal_attempt_capability(text)
    axis = AXIS_CUE.search(words)
    if not axis and capability:
        axis = re.search(r"(?:좌측|우측)(?:으로)?", words)
    if not axis or not MOTION_CUE.search(words):
        return None
    # Leave distinct sentences to the established correction/sequence path. A bare direction
    # question followed by a verb is not itself a full direction-and-action sentence.
    interior = re.search(r"[.!?。？！]+(?=\s*[가-힣])", text.strip())
    if interior:
        simple_question = re.fullmatch(
            r"(?:앞(?:쪽)?으로|뒤(?:쪽)?으?로|(?:왼|오른)(?:쪽|편)으?로)\s*[?？]\s*.+", text.strip())
        return "separate_question" if simple_question and re.search(r"주(?:실|시겠|겠)|줄수", words) else None
    if capability or ABILITY.search(words) or EMBEDDED_MODAL.search(words):
        return "ability_or_embedded_question"
    if GUIDE_END.search(words) and ("?" in text or "？" in text):
        return "question_about_instruction"
    if THIRD_SUBJECT.search(words[:axis.start()]) and (
            GUIDE_END.search(words) or re.search(r"(?:줄|주실)수(?:있|없)", words)):
        return "other_subject"
    # Look in the raw text to preserve the boundary between a subject, its condition and the motion.
    written_axis = DIRECT_AXIS.search(text)
    if written_axis:
        prefix = text[:written_axis.start()].strip()
        # An earlier separately stated instruction can be handled by its own clause.
        head = re.sub(r"[^가-힣]", "", prefix)
        if head not in POLITE_CONDITION and IF_END.search(prefix):
            explicit = IF_SUBJECT.search(prefix)
            implicit = conditional_ending(head)
            if explicit or implicit:
                return "unobserved_condition"
    return None
