"""Conservative fallback for direct Korean motion requests in the simulator."""
import re
from .morph_runtime import load
from .intent import STOP
from .movement_language import resolve_movement

AXES = {
    "왼쪽": "LEFT", "왼편": "LEFT", "좌측": "LEFT",
    "오른쪽": "RIGHT", "오른편": "RIGHT", "우측": "RIGHT",
    "앞": "FRONT", "앞쪽": "FRONT", "앞편": "FRONT",
    "뒤": "BACK", "뒤쪽": "BACK", "뒷편": "BACK",
    "반대쪽": "OPPOSITE", "반대편": "OPPOSITE",
}
COMMAND = {"LEFT": "왼쪽으로 가", "RIGHT": "오른쪽으로 가",
           "FRONT": "앞으로 가", "BACK": "뒤로 가"}
TRAVEL = {"가", "걷", "걸어가", "움직이", "옮기"}
TAGS = {
    "VV": {"서": "STAND", "끝내": "END", "멈추": "END", "그만두": "QUIT", "하": "DO", "되": "DONE"},
    "MAG": {"이제": "ADV", "지금": "ADV", "그만": "CEASE", "좀": "PLEASE"},
    "MAJ": {"그럼": "ADV", "그러면": "ADV"},
    "IC": {"자": "ADV", "그래": "AGREE"},
    "MM": {"그": "DET", "이": "DET"},
    "NNG": {"이번": "WHEN", "다음": "WHEN", "차례": "ORDER", "순서": "ORDER",
            "자리": "PLACE", "제자리": "PLACE", "반대": "OPP", "방향": "DIR",
            "이동": "NTRAVEL", "걷기": "WALKNOUN"},
    "NP": {"여기": "HERE", "거기": "HERE", "이쯤": "HERE"},
    "NNB": {"거": "THING"}, "JKB": {"로": "TO", "으로": "TO", "에": "AT", "서": "AT", "에서": "AT"},
    "JX": {"ᆫ": "TOP", "는": "TOP", "은": "TOP"},
    "JKO": {"ᆯ": "OBJ", "을": "OBJ", "를": "OBJ"},
    "XSV": {"하": "DO"}, "VX": {"주": "AUX", "보": "AUX"},
    "EP": {"었": "PAST", "시": "HON"}, "ETM": {"는": "ATTR"}, "ETN": {"기": "NOM"},
    "SP": {",": "BREAK"}, "SF": {".": "BREAK", "!": "BREAK", "?": "QUESTION"},
}
ENDINGS = {"어", "어요", "세요", "십시오", "자", "자꾸나", "ᆯ래", "ᆯ래요", "죠", "지요"}
TIME = r"(?:(?:ADV |WHEN (?:ORDER )?(?:AT )?(?:TOP )?)*)"
PLACE = r"(?:(?:(?:DET )?PLACE |HERE )(?:AT )?(?:TOP )?)"
CIRC = rf"(?:{TIME}(?:{PLACE})?{TIME})"
MOVE = r"(?:GO |NTRAVEL DO )"
FINISH = r"(?:LINK AUX )*(?:HON )?(?:(?:FIN |LINK )|WILL QUESTION )"
AXIS = r"(?P<axis>LEFT|RIGHT|FRONT|BACK|OPPOSITE|OPP DIR)"
TRAVEL_REQUEST = re.compile(rf"{TIME}(?:DET )?{AXIS} TO {TIME}(?:PLEASE )?{MOVE}{FINISH}")
CEASE_TRAVEL = re.compile(rf"{CIRC}CEASE (?:PLEASE )?{MOVE}{FINISH}")
TRAVEL_NOUN = rf"(?:{MOVE}(?:ATTR THING |NOM )|WALKNOUN )(?:TOP |OBJ )?"
CEASE_EVENT = re.compile(rf"{CIRC}{TRAVEL_NOUN}{CIRC}(?:CEASE DO |QUIT |END ){FINISH}")
STAND = re.compile(rf"(?:(?:DONE PAST (?:FIN|LINK) |AGREE )(?:BREAK )?)?{CIRC}STAND (?:{FINISH})?")


def symbols(text):
    model, _ = load()
    if model is None:
        return ""
    words = []
    for t in model.tokenize(text):
        tag = t.tag.split("-")[0]
        if tag == "NNG" and t.form in AXES:
            word = AXES[t.form]
        elif tag == "VV" and t.form in TRAVEL:
            word = "GO"
        elif tag in ("EF", "EC") and t.form in ENDINGS:
            word = "WILL" if t.form in ("ᆯ래", "ᆯ래요") else "LINK" if t.form == "어" else "FIN"
        else:
            word = TAGS.get(tag, {}).get(t.form, "UNKNOWN")
        # In "자리에서죠" ASR can erase the only boundary between the location and
        # the verb "stand". The identical written string also permits a locative reply.
        if word == "STAND" and t.start and text[t.start - 1].isalpha():
            word = "UNKNOWN"
        words.append(word)
    if words and words[-1] == "BREAK":
        words.pop()
    # Question intonation is useful for a real request only with a volitional ending.
    if words and words[-1] == "WILL":
        words[-1] = "FIN"
    return " ".join(words) + " "


def opposite(velocity):
    x, y, yaw = velocity
    if abs(yaw) > .035:
        return None
    if abs(x) >= .10 and abs(y) < .035:
        return "BACK" if x > 0 else "FRONT"
    if abs(y) >= .10 and abs(x) < .035:
        return "RIGHT" if y > 0 else "LEFT"
    return None


def ground(text, velocity, pending):
    if not text or not text.strip() or len(text) > 92 or pending is not None:
        return None
    signature = symbols(text)
    moving = any(abs(v) >= .10 for v in velocity)
    if moving and any(p.fullmatch(signature) for p in (CEASE_TRAVEL, CEASE_EVENT, STAND)):
        return STOP
    travel = TRAVEL_REQUEST.fullmatch(signature)
    if not travel:
        return None
    axis = travel["axis"]
    if axis in ("OPPOSITE", "OPP DIR"):
        axis = opposite(velocity)
    if axis not in COMMAND:
        return None
    return resolve_movement(COMMAND[axis], velocity, None)
