"""Recognize a complete ordered pause when only the following travel destination is unresolved."""
import re
from .intent import compact, motion_report_scope, movement_is_nonrequest
from .evidence_semantic import make, REPORT, OBS
from .stand_then_walk import PAUSE, UNQUOTED
# Use the v4 temporal parser including its existing location prefixes.
_TRAVEL = re.compile(r'(?P<destination>[가-힣]{1,16}?)(?:으?로)(?:좀)?(?:가(?:줘|주세요|요|죠|자|봐)?|걸어(?:줘|주세요|요)?|이동해(?:줘|주세요|요)?)')
def paused_unknown_destination(text):
    if not UNQUOTED.fullmatch(text) or movement_is_nonrequest(text) or motion_report_scope(text) is not None:
        return None
    words=compact(text)
    if re.search(REPORT,words) or re.search(OBS,words):return None
    lead=PAUSE.match(words)
    if lead is None:return None
    rest=words[lead.end():]
    travel=_TRAVEL.fullmatch(rest)
    if travel is None:return None
    _,_,slots=make(rest)
    if slots['neg'] or slots['actor'] or slots['side'] or slots['path'] or slots['object']:
        return None
    return lead.group(0)
