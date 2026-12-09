"""Physical-state guard for changing a low stance to the standing torso-bend task."""
import re
from .intent import compact

KEEP = re.compile(r"(?:그|지금|현재|이)?(?:웅크린|쪼그린|쭈그린|낮은)(?:자세(?:를)?(?:유지한채(?:로)?|그대로|로)|채(?:로)?)(?:상체|허리|몸통)(?:를|을)?(?:조금|좀|더)?(?:숙여|굽혀)(?:줘|주세요|봐|요)?")
VETO = re.compile(r"(?:이제|지금|그냥)?(?:허리|상체|몸통)(?:를|을)?(?:더)?(?:숙이|굽히)지(?:는)?(?:마|마라|말아줘|마세요)")

def literal(pattern,text):
    return not any(c in text for c in '?？"“”') and pattern.fullmatch(compact(text)) is not None

def observation(state, crouch, height_drop, knee_delta, supported, speed, yaw, up):
    low=crouch or state in ("preparing to crouch","lowering","crouched","rising") or (height_drop>.075 and min(knee_delta)>.38)
    return {"low":bool(low),"state":state,"both_support":bool(supported),"safe_to_rise":bool(supported and speed<.12 and
            abs(yaw)<.18 and up>.97),"height_drop_m":float(height_drop),"knee_delta_rad":[float(v) for v in knee_delta]}
