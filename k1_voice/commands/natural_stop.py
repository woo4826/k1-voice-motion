"""Recognize a complete, affirmative Korean request to stop walking or stand.

The caller owns cancellation, stance and velocity. This recognizer sees only
what was said. Unsupported destinations, objects and additional actions abstain.
"""
import re
import unicodedata


# Retain word boundaries so an acknowledgement cannot eat the start of a verb.
ACKNOWLEDGEMENT = re.compile(r"^(?:(?:응|어|음|네|예|자)(?:[\s,，]+)){1,2}")


def strip_acknowledgement(text):
    return ACKNOWLEDGEMENT.sub("", text.strip(), count=1)


def alternatives(*phrases):
    return "(?:" + "|".join(phrases) + ")"


# No arbitrary filler is skipped. Every part of a multi-clause request has to
# belong to this language, including material after the stop predicate.
LOCATION = r"(?:(?:여기|거기|지금|저기|[이그요]쯤)(?:에?서)?|(?:그자리|제자리)(?:에?서|에))"
MODIFIER = r"(?:이제는?|지금|일단|우선|바로|잠깐만?|잠시만?|좀|편하게|똑바로|가만히|그대로|딱|두발로|기본자세로)"
ADDRESS = r"(?:야|아|그래|좋아|됐어|됐으니(?:까)?)"
LIMIT = alternatives(
    r"[이그]정도면(?:됐어|충분해)", r"(?:거기|여기)(?:딱)?좋아",
    r"(?:거기|여기)까지가면됐어", r"[여거]기까지만하자",
    r"(?:지금)?동작끝", r"내가다시말할때까지",
)
ONGOING = r"(?:(?:가던|걷던|가고있는|하고있는)(?:걸음|발걸음|거|것)|(?:움직임|동작|보행|걷기|발걸음|걸음)(?:을|은|는|이)?)"
WALK = r"(?:가|걷|움직이)"
PREVIOUS = alternatives(
    rf"(?:(?:앞으?로|앞에|더|계속|아직))*{WALK}지(?:말고|마시고|마(?:세요)?)",
    r"더안가도(?:돼|좋아)", r"(?:이제)?그만가도돼",
    rf"{ONGOING}(?:그만하고|그만두고|끝내고)",
)
LEAD = alternatives(LOCATION, MODIFIER, ADDRESS, LIMIT, PREVIOUS)
POLITE = alternatives(
    r"줘(?:요)?|주세요|주십시오|주렴|주라", r"(?:줄래|주실래|주겠어|주시겠어|줄까)(?:요)?",
    r"(?:줄|주실)수(?:있(?:을까|어|나요)|있겠(?:어|어요))요?", r"봐(?:요)?|보세요|보자",
    r"요",
)
STOP = alternatives(
    rf"(?:{ONGOING})?멈춰(?:{POLITE})?",
    rf"(?:{ONGOING})?정지(?:해(?:{POLITE})?|하세요|하자|하십시오)", rf"(?:{ONGOING})?멈춰(?:있어|계세?요)(?:{POLITE})?",
    rf"(?:{ONGOING})?멈추(?:면(?:돼|됩니다)|세요|자|시죠|어줘)",
    rf"(?:{ONGOING})?멈췄으면(?:좋겠어|해)(?:요)?",
    rf"(?:걷는(?:거|것)|걷기|걸어가는(?:거|것)|움직이는(?:거|것))(?:는|은|를)?그만(?:해|하자|해주세요|해줘|둬|둬줘)(?:요)?",
    r"그만(?:걸어|움직여)(?:도(?:돼|좋아))?(?:요)?",
)
STAND = alternatives(
    rf"서(?:있어|있자|있을래|있으세요|계세요|계셔)(?:{POLITE})?",
    rf"서서(?:기다려|기다리세요)(?:{POLITE})?",
    rf"기다려(?:{POLITE})?", rf"가만히있어(?:{POLITE})?",
    rf"서(?:{POLITE})", r"서면돼(?:요)?",
)
# A bare '서' requires the preceding clause to independently specify stopping.
STOP_THEN_STAND = rf"(?:{ONGOING})?멈추고(?:{MODIFIER}|{LOCATION})*(?:{STAND}|서)"
AFTER = alternatives(r"바로(?:여기|거기)", r"다시안가도돼", r"방향은내가다시알려줄게")
REQUEST = re.compile(rf"(?:{LEAD}){{0,8}}(?:{STOP_THEN_STAND}|{STOP}|{STAND})(?:{AFTER})?")
# A reached limit and an explicit reset to the present form one stop turn.
# A destination followed by '나서' or '도착하면' has a different time reference.
REACHED_LIMIT = re.compile(
    rf"(?:{ADDRESS}|{MODIFIER}){{0,4}}(?:여기|거기|[이그요]쯤)까지만"
    rf"(?:가고|걷고|걸어가고|움직이고)(?:이제는?|지금|바로)(?:{MODIFIER}|{LOCATION}){{0,4}}"
    rf"(?:{STOP}|{STAND}|그만(?:해|하자|해줘))"
)
DEFERRED_LIMIT = re.compile(
    r"(?:여기|거기|저기|[이그요]쯤|문|벽|표시)까지(?:가고나서|갔다가|간(?:다음|뒤|후)|도착하면)"
)

# In these forms punctuation supplies an otherwise missing speech-act cue.
# Korean ASR can omit or mis-predict it. Abstain on unmarked sufficiency and
# plain ability, and on a written question about an existing state.
SUFFICIENCY = re.compile(r"(?:멈추면|서면)돼(?:요)?$")
QUESTION_ABOUT_STATE = re.compile(r"(?:있어(?:요)?|기다려(?:요)?|(?:도돼|좋겠어|으면해)(?:요)?)$")
PLAIN_ABILITY = re.compile(r"(?:줄|주실)수있어(?:요)?$")

# “그만 걷고 서자” gives a stop and a resulting posture in one clause.
# An activity-specific “그만 돌아” only cancels a pivot that is in progress.
OPENING = rf"(?:(?:{LOCATION}|{MODIFIER}|{ADDRESS}|응|자|우리){{0,6}})"
STAND_REQUEST = r"서(?:자|주세요|줘요?|보자|볼래요?|줄래요?|보세요)"
CEASE_AND_STAND = re.compile(
    rf"{OPENING}(?:그만(?:하고|걷고|움직이고|돌고|가고)(?:{LOCATION}|{MODIFIER})*)?"
    rf"(?:{STAND_REQUEST}|그만(?:걷고|움직이고)쉬자)"
)
END_HERE = re.compile(rf"{OPENING}(?:거기서|여기서|[이그]쯤에서)그만(?:하자|해줘|해요)?")
WALK_FINISHED = re.compile(rf"{OPENING}(?:걷는(?:건|거는)|걷기는)(?:여기까지|이쯤에서그만)하자")
PIVOT_FINISHED = re.compile(
    rf"{OPENING}(?:그만(?:돌아(?:봐|줘|요)?|돌자|도세요)|"
    rf"(?:빙빙)?(?:도는(?:거|건|걸)|돌기(?:는|를)?)그만(?:해|하자|해줘|해요))"
)
# "거기 서 볼래?" requests standing. In "거기서 볼래?" the same syllable
# belongs to the place particle, and the verb asks about looking instead.
LOCATIVE_BEFORE_AUX = re.compile(r"(?:[여거저]기|자리|[이그요]쯤)에?서\s*(?:볼래|보자|보세요|주세|줘|줄래|자)")


def ends_movement(text, velocity):
    """Recognize a literal cessation request and respect the named activity."""
    if len(text) > 140 or not re.fullmatch(r"[가-힣\s.,!?…。？！]+", text):
        return False
    words = re.sub(r"[\s.,!?…。？！]", "", text)
    if text.rstrip().endswith(("?", "？")) and not re.search(r"(?:볼래|줄래)요?$", words):
        return False
    if CEASE_AND_STAND.fullmatch(words) and not LOCATIVE_BEFORE_AUX.search(text):
        return True
    if END_HERE.fullmatch(words):
        return True
    forward, lateral, yaw = velocity
    if abs(yaw) > .1 and max(abs(forward), abs(lateral)) < .05:
        return bool(PIVOT_FINISHED.fullmatch(words))
    if max(abs(forward), abs(lateral)) > .1:
        return bool(WALK_FINISHED.fullmatch(words))
    return False


def requests_stand(text: str) -> bool:
    """True only for a whole request grounded in a stop or standing predicate."""
    normalized = strip_acknowledgement(unicodedata.normalize("NFC", text))
    if not normalized or len(normalized) > 140 or re.search(r"[^가-힣\s.,!?…。？！]", normalized):
        return False
    if LOCATIVE_BEFORE_AUX.search(normalized):
        return False
    words = re.sub(r"[\s.,!?…。？！]", "", normalized)
    question = normalized.endswith(("?", "？"))
    if SUFFICIENCY.search(words) and not normalized.endswith((".", "。")):
        return False
    if PLAIN_ABILITY.search(words):
        if not question:
            return False
    elif question and QUESTION_ABOUT_STATE.search(words):
        return False
    return bool(REQUEST.fullmatch(words) or REACHED_LIMIT.fullmatch(words))
