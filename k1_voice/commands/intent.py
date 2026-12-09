"""Ground Korean motion commands in the last applied body-frame motion."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Intent:
    kind: str
    velocity: tuple[float, float, float] = (0., 0., 0.)  # m/s, m/s, rad/s
    sides: tuple[str, ...] = ()
    target: str = ""
    question: str = ""
    after_s: float | None = None


STOP = Intent("stop_and_stand")
IGNORE = Intent("ignore")
HOLD = Intent("hold")
SIDE_QUESTION = Intent("clarify", question="왼쪽과 오른쪽 중 어느 쪽으로 갈까요?")
TURN_QUESTION = Intent("clarify", question="어느 쪽으로 돌까요?")
CURVE_QUESTION = Intent("clarify", question="어느 방향으로 이동하면서 돌까요?")
DIRECTION_DISAGREEMENT = Intent("clarify", question="현재 도는 방향을 유지할까요?")

CURVATURE = r"(?:(?:회전|회전하는)(?:량|각도|정도)|곡률|각도)"
RADIUS = r"(?:(?:회전|곡선|커브)(?:의)?)?반경"
MODIFIER = r"(?:(?:지금보다|현재보다|조금|살짝|좀|더|훨씬))*"
ENDING = r"(?:요|봐|서(?:계속(?:가|걸어|해)?|가))?"
UP_CHANGE = r"(?:늘려|키워|높여|크게해)"
DOWN_CHANGE = r"(?:줄여|낮춰|작게해)"
TURN_NEGATION = r"(?:(?:왼쪽|오른쪽)(?:으로)?)?(?:몸을|상체를|방향을)?(?:돌리|틀|회전하|돌)(?:지않(?:은채(?:로)?|고)|지말고|지마(?:세요|요)?)"
DIRECTION_PREFIX = r"(?:현재|지금의)?(?:(?:왼쪽|오른쪽)(?:의|으로)?)?"
FORWARD_ARC_YAW = .42
STOP_LOCATION = r"(?:(?:지금|여기|거기|저기|이쯤)(?:에?서)?|(?:그|이|제)자리에서)"
DIRECT_STOP = re.compile(rf"(?:(?:{STOP_LOCATION}|이제|일단|바로|잠깐만|잠깐|아예|좀|걸음을))*"
                         r"(?:멈춰(?:봐)?|멈추세요|멈추자|정지|스톱|그만(?:서)?|발을?멈춰)"
                         r"(?:해|해줘|해주세요|하세요|줘|주세요|요)?")


def sidestep(direction):
    # The pinned policy undertravels on the left at the keyboard's 0.25 m/s target.
    # Both commands remain within its configured lateral training range.
    return Intent("move", (0., .30 if direction > 0 else -.25, 0.))


def turn_rate(direction):
    return .75 * direction


def compact(text):
    return re.sub(r"[^가-힣0-9]", "", text.lower())


PERMISSION_END = (r"(?:돼(?:요)?|될까(?:요)?|되나(?:요)?|되겠어(?:요)?|괜찮(?:아(?:요)?|을까(?:요)?)"
                  r"|좋(?:아(?:요)?|을까(?:요)?)|오케이(?:야|예요|인가요)?)")


def motion_permission_query(text):
    spoken = text.strip()
    phrase = spoken.rstrip(" .!?。！？").rstrip()
    # A separately punctuated direct command can precede a question.
    if not phrase or re.search(r"[.!?。！？]",phrase):
        return False
    words = compact(phrase)
    if re.search(rf"도{PERMISSION_END}$",words):
        return True
    return bool(spoken.endswith(("?","？")) and re.search(rf"면{PERMISSION_END}$",words))


def after_permission_question(text):
    """Scope an independently stated follow-up to the speech after a permission question."""
    if QUOTED_SPAN.search(text):
        return None
    match=re.match(r"^([^.!?。！？]+)[?？]\s*(.+)$",text.strip(),re.DOTALL)
    if match is None:
        return None
    lead,following=match.groups()
    if not (motion_permission_query(lead+"?") or compact(lead).endswith("도되냐고")):
        return None
    return CORRECTION.sub("",following,count=1).strip() or None


# These are subordinate endings or context, even when a direction word survived ASR.
UNFINISHED_MOTION = re.compile(r"(?:물러와(?:서)?|걸어서|물러서서|움직여서|이동해서|(?:걸어가|가|걷|움직이|돌)(?:다가|려면)"
                               r"|(?:이동한|걸어간|움직인|돌아선)(?:뒤|후)에?|(?:가|걸어|움직여)주면)$")
OTHER_SUBJECT = re.compile(r"^(?:(?:내일|오늘|어제|아까|보통|평소에는?))*"
                           r"(?:내가|나는|우리가|우리는|누가|다들|(?:우리|그|이|저)?(?:팀|버스|기차|차량|친구|동생|사람)(?:가|이|는|은))"
                           r"(?:지금|이제|그냥|좀|항상)*(?:앞|뒤|왼|오른|좌측|우측|반대|옆|그대로)")


# The final predicate decides whether an embedded action describes an event.
MOTION_PREDICATE = r"(?:걷|걸어가|가|물러서|돌아가|돌|움직이|이동하|멈추|회전하)"
REPORT_END = re.compile(
    r"(?:는(?:모습|장면|거|게|걸|것)(?:이|을|가)?"
    r"(?:보이(?:는데|나|니|네|지|죠)|보여|보였어|봤어|이잖아)"
    r"|는(?:게|것이|모습이)[가-힣]{1,8}(?:하다|하네|하군|롭다)"
    r"|고있(?:네|구나|군|는데)"
    r"|(?:라|다|자)고(?:적혀|쓰여)(?:있(?:어|네|는데|대|다))?"
    rf"|{MOTION_PREDICATE}(?:고있는(?:것|거)같(?:아|네|은데)|고있(?:네|구나|군|어|는데)|더라(?:고)?|는구나|네요|네|는중이(?:야|네))|던데)"
    r"(?:요)?$"
)
# Retrospective nominal questions describe a completed event (e.g. 걸어간 거야?).
COMPLETED_MOTION = re.compile(
    r"(?:걸어간|걸어온|돌아간|돌아온|물러선|물러난|움직인|옮긴|비킨|회전한|이동한|멈춘|돈|간|온|걸은"
    r"|[가-힣]던)(?:거|건|것|게)(?:맞는(?:거|건)|맞|아니(?:었)?|이었|였)?"
    r"(?:예요|에요|야|어|아|지|죠|니|냐|나|가요|인가요|일까|지궁금해|지궁금하네)?(?:요)?$"
)
MEANING_CUE = re.compile(r"뜻|의미|표현|말투|뉘앙스|단어|문장|라는말|다는말|(?:이?랑|하고).{1,20}(?:달라|다르|같|반대)")
MEANING_END = re.compile(
    r"(?:다르(?:지|죠|네|냐|니|던데)|달라|다른가요|다른거(?:지|야|죠)|같(?:아|지|죠|은데|은거지)|비슷하(?:지|죠)"
    r"|(?:무슨|어떤|같은|반대|다른|공손한|정중한)?(?:뜻|의미|말투|표현)(?:이?[야여]|이?지|이?죠|이?냐|이에요|예요|일까|인가요)"
    r"|(?:다른지|다른건지|차이가뭔지)(?:설명해|말해|알려)(?:줘|주세요|줄래)?"
    r"|뭐(?:야|죠|예요)|차이가뭐야|비교하는중이야)(?:요)?$"
)
PAST_END = re.compile(r"([가-힣])(?:어|네|대|다|는데|지|죠|니|냐|나)(?:요)?$")
REPORT_TRANSITION = r"(?:근데\s*(?:지금은?|이제)?|이제|그럼|이번에는|지금부터|지금은?|바로|너는|넌|로봇은)"
CLAUSE_BREAK = re.compile(rf"[.!?…。？！]+|[,，]+|{REPORT_TRANSITION}")
CORRECTION = re.compile(r"^(?:아니(?:야|고)?|아냐)(?!라)\s*[,，]?\s*")
PREFACE_ONLY = re.compile(rf"^{REPORT_TRANSITION}\s*")
AFTER_QUOTE = re.compile(
    rf"^\s*[,，]?\s*(?:(?:라는\s*말\s*)?(?:말고|대신)|{REPORT_TRANSITION}|"
    r"(?:이?라고)\s*(?:했는데|했지만|물었는데|적혀\s*있는데))\s*[,，]?\s*"
)
QUOTED_SPAN = re.compile(r"\"[^\"\n]*\"|'[^'\n]*'|“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』")


def ends_report(text):
    words = compact(text)
    past = PAST_END.search(words)
    # 받침 ㅆ marks contracted past predicates such as 봤어, 옮겼어요, 했네.
    # Keep 됐어 available to the direct stop grammar; 있 and 겠 are not past markers.
    return bool(REPORT_END.search(words) or COMPLETED_MOTION.search(words)
                or MEANING_CUE.search(words) and MEANING_END.search(words) or past and past[1] not in {"됐", "있", "겠"}
                and (ord(past[1]) - 0xAC00) % 28 == 20)


def motion_report_scope(text):
    """Select the latest independent instruction outside quoted and reported speech."""
    visible = QUOTED_SPAN.sub(lambda span: " " * len(span.group()), text)
    sections = []
    start = 0
    for mark in CLAUSE_BREAK.finditer(visible):
        prefix = text[start:mark.start()].strip(" ,，")
        # ASR can omit punctuation. A transition word is a boundary only after a complete report.
        if mark[0][0] in ".!?…。？！" or ends_report(prefix):
            if prefix:
                sections.append(prefix)
            start = mark.end()
    tail = text[start:].strip(" ,，")
    if tail:
        sections.append(tail)

    latest, scoped = "", False
    for index, section in enumerate(sections):
        correction = CORRECTION.match(section) if index else None
        if correction:
            scoped, latest = True, ""
            section = section[correction.end():].strip()
        quotations = list(QUOTED_SPAN.finditer(section))
        if ends_report(section):
            scoped = True
        elif quotations:
            # Only a contiguous unquoted instruction after an explicit transition can supersede a quote.
            scoped = True
            after = section[quotations[-1].end():]
            marker = AFTER_QUOTE.match(after)
            if marker:
                latest = PREFACE_ONLY.sub("", after[marker.end():].strip(), count=1).strip()
        elif section:
            latest = PREFACE_ONLY.sub("", section, count=1).strip()
    return latest if scoped else None


def movement_is_nonrequest(text):
    words = compact(text)
    quoted = text.strip().rstrip(".!?…。？！").rstrip()
    quote_pairs = {'"': '"', "'": "'", '“': '”', '‘': '’', '「': '」', '『': '』'}
    whole_quote = len(quoted) >= 2 and quote_pairs.get(quoted[0]) == quoted[-1]
    return bool(whole_quote or UNFINISHED_MOTION.search(words) or OTHER_SUBJECT.match(words))


def turn_is_negated(text):
    return bool(re.search(TURN_NEGATION, compact(text)))


def is_direct_stop(words):
    return bool(DIRECT_STOP.fullmatch(words) or re.fullmatch(r"(?:거기|여기|그자리에|제자리에)서봐(?:요)?", words))


def lateral(text):
    left, right = "왼" in text, "오른" in text
    return int(left) - int(right)


def adjust_curve(words, applied):
    """Ground a size adjustment in an established turn without changing its sign."""
    radius = re.fullmatch(
        DIRECTION_PREFIX + RADIUS + r"(?:을|를)?" + MODIFIER
        + "(?P<change>넓혀|좁혀|늘려|줄여|키워|크게해|작게해)" + ENDING, words,
    )
    curvature = re.fullmatch(
        DIRECTION_PREFIX + CURVATURE + r"(?:을|를)?" + MODIFIER
        + f"(?P<change>{UP_CHANGE}|{DOWN_CHANGE})" + ENDING, words,
    )
    softer = re.fullmatch(r"(?:좀|조금|살짝)?덜(?:꺾어|꺾고|꺾어서가|꺾으면서가)?", words)
    tighter = re.fullmatch(r"(?:좀|조금|현재보다|지금보다)?더꺾(?:어|고|어봐|어서가|으면서가)", words)
    if not (radius or curvature or softer or tighter):
        return None
    vx, vy, yaw = applied
    translating = bool(vx or vy)
    if radius and (not yaw or not translating):
        return CURVE_QUESTION
    if not yaw:
        return TURN_QUESTION
    requested_side = lateral(words)
    if requested_side and yaw * requested_side < 0.:
        return DIRECTION_DISAGREEMENT
    if radius:
        reduce_yaw = radius["change"] in ("넓혀", "늘려", "키워", "크게해")
    elif curvature:
        reduce_yaw = curvature["change"] in ("줄여", "낮춰", "작게해")
    else:
        reduce_yaw = bool(softer)
    factor = (.30 / FORWARD_ARC_YAW if vx > 0. else .55) if reduce_yaw else 1.5
    yaw_goal = yaw * factor
    # The first left-arc reduction cleared the measured yaw delta at this
    # reference. The right arc needs the higher reference to sustain the turn.
    if reduce_yaw and vx > 0. and not vy and abs(yaw - FORWARD_ARC_YAW) < 1e-6:
        yaw_goal = .29
    limit = .70 if translating else .90
    return Intent("move" if translating else "turn", (vx, vy, max(-limit, min(limit, yaw_goal))))


def resolve(spoken, applied=(0., 0., 0.), pending=None):
    if movement_is_nonrequest(spoken):
        return IGNORE
    words = compact(spoken).removesuffix("주세요").removesuffix("줘")
    words = re.sub(r"^(?:(?:몸이향한|몸이바라보는)쪽|바라보는방향)으로(?=앞)", "", words)
    words = re.sub(r"(?<=로)(?:한번|쭉)(?=가|걸|걷|이동|움직)", "", words)
    words = words.replace("왼편", "왼쪽").replace("오른편", "오른쪽")
    words = words.replace("좌측", "왼쪽").replace("우측", "오른쪽")
    correction = bool(re.search(r"(?:아니|아냐)(?=[가-힣])", words))
    if (re.fullmatch(r"(?:아직은?|지금은?)?(?:멈추지|정지(?:는)?하지)말고"
                     r"(?:그대로|지금처럼|앞으로|뒤로|옆으로|왼쪽으로|오른쪽으로|그냥|가던방향)?"
                     r"(?:계속(?:해서)?(?:가|걸어|걸어요)?|가|가요|걸어|걸어요|걸어봐|걸어가|움직여|유지해)", words)
            or re.fullmatch(r"(?:지금은?|아직)?(?:멈추지|정지하지)(?:마(?:세요|요)?|말고(?:더가|움직여)?)", words)):
        return HOLD
    words = re.split(r"(?:가지|들지|돌지|숙이지)말고|(?:가는|걷는|도는|움직이는)대신|(?:아니|아냐)(?=[가-힣])",
                     words)[-1]
    words = re.sub(r"^(?:그렇게말고|아까말한건잊고)", "", words)
    if is_direct_stop(words) or re.fullmatch(
        r"(?:지금|일단|여기서|이제|다|됐어|걷는거)?"
        r"(?:정지|멈춰|멈춰요|멈추세요|그만|됐어|다취소|취소|원래대로서)(?:해|해요|하세요|줘|요)?",
        words,
    ):
        return STOP
    if re.fullmatch(r"(?:그속도로쭉|계속가|지금같은속도로계속가|그대로걷기를계속|그자세유지|팔은그대로|유지|그대로|계속)(?:해|해요|요)?", words):
        return HOLD
    if re.fullmatch(r"지금[가-힣]{0,6}속도로계속(?:해서)?(?:가|걸어|가요|걸어요)?", words):
        return HOLD
    if re.fullmatch(r"(?:그냥)?(?:이대로|그대로|지금대로)(?:가|가요|움직여|걸어|유지해|가되멈추지마)?", words):
        return HOLD
    turn_prefix = re.match(TURN_NEGATION, words)
    if turn_prefix:
        remainder = words[turn_prefix.end():]
        if not remainder:
            return HOLD
        following = resolve(remainder, applied, pending)
        # An explicit positive turn in a new clause follows the usual grammar.
        if following.kind != "ignore":
            return following
        return IGNORE
    if re.fullmatch(r"(?:앞으로)?(?:갔다가|가다가)(?:멈춰|정지)(?:요)?", words):
        return Intent("sequence", (.40, 0., 0.), after_s=1.5)
    if re.fullmatch(
        r"(?:(?:걷고있는|가고있는|가던|지금(?:의)?|현재(?:의)?)?)(?:속도|속력|빠르기)(?:을|를|는)?"
        r"(?:그대로(?:유지해(?:요)?|둬|계속가|걸어)?|유지해(?:요)?|바꾸지말고(?:계속(?:해서)?)?(?:가|걸어|움직여))",
        words,
    ):
        return HOLD
    if re.fullmatch(
        DIRECTION_PREFIX + f"(?:{RADIUS}|{CURVATURE})(?:을|를)?" + MODIFIER
        + r"(?:넓히|좁히|늘리|줄이|키우|낮추|바꾸|변경하)"
        + r"(?:지마(?:세요|요)?|지말고(?:그대로)?(?:계속)?(?:가|걸어|움직여)?)", words,
    ):
        return HOLD
    adjustment = adjust_curve(words, applied)
    if adjustment is not None:
        return adjustment
    if re.fullmatch(r"(?:상체|몸통)(?:만|을|를)?(?:앞으로|앞쪽으로|조금|좀|살짝|더)*(?:숙여|숙이세요|굽혀|기울여|낮춰)(?:요|봐)?",
                    words):
        return Intent("torso", target="bend")
    if re.fullmatch(r"(?:숙였던)?(?:상체를?|몸통을?)?(?:다시|똑바로|수직으로)*(?:펴|펴요|세워|세워요)(?:봐)?", words):
        return Intent("torso", target="upright")
    words = re.sub(r"^(?:양팔|두팔)(?:을|은|다)?", "둘다", words)
    if re.search(r"(?:팔|손|둘다)", words):
        if "놔두고" in words:
            words = words.split("놔두고", 1)[1]
        sides = ("left", "right") if "둘다" in words else {
            1: ("left",), -1: ("right",), 0: (),
        }[lateral(words)]
        if not sides:
            return IGNORE
        tail = re.fullmatch(
            r"(?:(?:왼|오른)(?:쪽)?(?:팔|손)(?:만|을|은)?|둘다)"
            r"((?:좀|조금|서서히|천천히)?(?:위로|위쪽으로|높이|아래로|아래쪽으로|밑으로|바닥쪽으로)?"
            r"(?:한번)?(?:내려|내리세요|낮춰|낮추세요|들어|드세요|올려|올리세요|더)?(?:요|봐|줘)?)",
            words,
        )
        if tail is None:
            return IGNORE
        action = tail[1]
        if re.search(r"내려|내리|낮춰|낮추", action):
            return Intent("arm", sides=sides, target="down")
        if re.search(r"들어|드세요|올려|올리세요|위로|더", action) or (correction and not action):
            return Intent("arm", sides=sides, target="more" if "더" in action else "up")
        return IGNORE

    direction = lateral(words)
    if pending == SIDE_QUESTION and re.fullmatch(r"(?:왼|오른)쪽(?:으로요?|이요|요)?", words):
        return sidestep(direction)
    if pending == TURN_QUESTION and re.fullmatch(r"(?:왼|오른)쪽(?:으로요?|이요|요)?", words):
        return Intent("turn", (0., 0., turn_rate(direction)))
    if re.fullmatch(r"(?:좌우|왼쪽과오른쪽)중한쪽으로(?:옮겨|가|걸어|움직여)(?:봐|요)?", words):
        return SIDE_QUESTION
    if re.fullmatch(r"(?:제자리|그자리)에서(?:왼|오른)쪽을바라(?:봐)?", words):
        return Intent("turn", (0., 0., turn_rate(direction)))
    # Whole command shape is required. Isolated words in conversation have no authority.
    words = words.replace("측면", "옆").replace("전방", "앞").replace("정면", "앞").replace("후방", "뒤")
    if not re.fullmatch(
        r"(?:(?:왼쪽|오른쪽|앞(?:쪽)?|뒤(?:쪽)?|뒷걸음(?:질)?|후진|옆(?:걸음|쪽)?|대각선|제자리|그자리|곡선"
        r"|완만하게|살짝|조금|좀|똑바로|비켜|평행|방향|으로|로|에서|을향해(?:서)?|을보고|몸을)+"
        r"(?:(?:[0-9]+|한|두|세|네)(?:발짝|걸음)(?:만)?)?"
        r"(?:가(?:라니까|봐|볼래|보자|보세요|십시오|요|세요)?|물러서(?:세요)?|걷자|걸어(?:가|가보세요|가볼까|가세요|요|봐)?|움직여|이동(?:해|해요|해보세요)|옆걸음(?:을|해|해요|해봐|하자|쳐|치세요)|돌(?:아|아요|아가|아봐|아서봐|려)|바라봐|회전(?:해|해요)?"
        r"|틀어|꺾어(?:서가)?)?|옆으로가라니까)",
        words,
    ):
        return IGNORE
    if re.search(r"발짝|걸음만|(?:[0-9]+|한|두|세|네)걸음", words):
        return Intent("clarify", question="걸음 수는 세지 않아요. 계속 이동할까요?")
    front = int("앞" in words) - int("뒤" in words or "뒷걸음" in words or "후진" in words)
    if re.search(r"돌|회전|틀어|꺾|곡선|바라봐", words):
        if not direction:
            return TURN_QUESTION
        vx = .37 * front if front else (.36 if "곡선" in words else 0.)
        yaw = (FORWARD_ARC_YAW if vx > 0. else .34) * direction if vx else turn_rate(direction)
        return Intent("move" if vx else "turn", (vx, 0., yaw))
    if "대각선" in words:
        direction = direction or (1 if applied[1] > 0 or (not applied[1] and applied[2] > 0)
                                  else -1 if applied[1] < 0 or applied[2] < 0 else 0)
        if not direction or not front:
            return Intent("clarify", question="앞뒤와 좌우를 함께 말해 주세요.")
        return Intent("move", (.19 * front, .19 * direction, 0.))
    if front:
        return Intent("move", (.40 if front > 0 else -.28, 0., 0.))
    if "옆" in words and not direction:
        prior = applied[1] or applied[2]
        if not prior:
            return SIDE_QUESTION
        direction = 1 if prior > 0 else -1
    return sidestep(direction) if direction else IGNORE
