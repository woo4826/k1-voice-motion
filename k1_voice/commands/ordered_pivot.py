"""Never shorten an affirmative stop-before-pivot in a single received utterance to an immediate turn."""
import re
from .intent import IGNORE, Intent, compact
from .composed_frame import ASK, QUOTED, ROTATE, analysis, axis_of, command_form

BRAKE = {"멈추","멎","서","멈춰서","정지","제동"}
PIVOT = ROTATE | {"회전"}
LINK = {"고","고서","다가","었다가","고는"}
LATER = {"다음","뒤","후"}
# Explicit correction can withdraw an earlier planned brake. Never promote the quoted material.
WITHDRAWN = re.compile(r"아니야|아냐|그건말고|그거말고|취소")
INDIRECT = re.compile(r"(?:라고|다고|라는)(?:쓰|써|적|했|말|듣|들)|라는뜻|라는말이맞|걸릴|걸려|얼마나|언제|할수있|돌수있")
NEGATIVE_END = re.compile(r"(?:돌|회전하|틀|돌리)지(?:는)?(?:말|마|않)|회전하지(?:마|말)")
STAGE_PLACE = re.compile(r"(?:제|그|이)자리")
HEADING = re.compile(r"왼쪽|왼편|좌측|오른쪽|오른편|우측")
BOUNDED = re.compile(r"[0-9]|한바퀴|반바퀴|조금만|잠깐만|살짝만|쬐끔만")
def lexical(t,values):
    w,tag,*_=t
    return w in values and (tag=='VV' or (tag in ('NNG','NNP') and w in {'정지','제동','회전'}))

def relation(between):
    """Use the connective attached to the brake, not a later -고 on some other verb."""
    content=[(w,tag) for w,tag,*_ in between if tag not in {'SP','SE'}]
    # Terminal report ends the earlier clause. A comma after '-고' does not.
    if any(tag in {'EF','SF'} for w,tag in content):
        return None
    end=min((i for i,(w,t) in enumerate(content) if t in {'VV','VA'} and w not in {'하','나','서','있'}),default=len(content))
    head=content[:end]
    if any(w in {'지','말','않','안','못','아니'} for w,tag in head):
        return 'negative'
    if any(w in {'면','거든','려면','기전'} for w,tag in head):return 'conditional'
    if any(w in LATER and tag in {'NNG','NNB'} for w,tag in head) and any(tag in {'ETM','ETN'} for w,tag in head):
        return 'ordered'
    if any(tag=='EC' and w in LINK for w,tag in head):
        if any(w=='있' for w,tag in head):return None
        return 'ordered'
    return None

def last_turn_is_timing_question(tokens, pivot):
    # "언제" in an earlier, finished sentence has its own referent.
    boundary = max((i for i,t in enumerate(tokens[:pivot]) if t[1] == 'SF'), default=-1)
    clause = tokens[boundary+1:]
    for i,(word,tag,*_) in enumerate(clause):
        next_word = clause[i+1][0] if i+1 < len(clause) else ''
        if word == '언제' and next_word not in {'든','든지','나'}:
            return True
        if word in {'방법','방식','요령','어떻게','어찌'}:
            return True
        if word == '어떻' and next_word == '게' and not any(t[0] in {'든','든지'} for t in clause[i+2:i+3]):
            return True
    # Obligation has no direct request ending and can be a question with ASR punctuation lost.
    after_pivot=tokens[pivot+1:]
    return any(w in {'어야','아야','여야'} and tag=='EC' for w,tag,*_ in after_pivot)



def linked_sentences(raw, tokens, stop, pivot):
    # Prior observation ("이미 섰어") does not request a new stop.
    middle = tokens[stop+1:pivot]
    cuts = [i for i,t in enumerate(middle) if t[1] == 'SF']
    if stop > 0 and tokens[stop-1][0] in {'안','못'}:
        return None
    if len(cuts) != 1:
        return None
    split = cuts[0]
    head = middle[:split]
    if any(w in {'있','었','더','았','않','말','아니','못','지','ㄴ다','는다'} for w,tag,*_ in head):
        return None
    if any(t[1] in {'VV','VA','NNG','NNP','ETM','ETN'} for t in head):
        return None
    end = middle[split][2]
    part = raw[tokens[stop][2]:end]
    plain = compact(part) in {'서','멎어','멈춰','멈추세요','서세요','정지해','정지하세요'}
    if not (plain or command_form(part, analysis(part))):
        return None
    link = compact(raw[middle[split][2]+middle[split][3]:tokens[pivot][2]])
    return 'ordered' if re.match(r'^(?:그러고나서|그(?:다음|뒤|후)|그런다음|그런뒤|그런후|그리고나서)',link) else 'unproven'


def after_turn(suggested,raw):
    if suggested.kind not in {'turn','brake_then_turn','ignore','clarify'} or not raw or len(raw)>180:
        return None
    tokens=analysis(raw)
    pivots=[i for i,t in enumerate(tokens) if lexical(t,PIVOT)]
    if not pivots:return None
    pivot=pivots[-1]
    if last_turn_is_timing_question(tokens,pivot):
        return IGNORE if suggested.kind in {'turn','brake_then_turn'} else None
    prior=[i for i,t in enumerate(tokens[:pivot]) if lexical(t,BRAKE)]
    if not prior:return None
    # If an utterance already received an explicit no-op, require a fully proven direct suffix before adding anything.
    words=compact(raw)
    for stop in reversed(prior):
        rel=relation(tokens[stop+1:pivot]) or linked_sentences(raw,tokens,stop,pivot)
        if not rel:continue
        start=tokens[stop][2];finish=tokens[pivot][2]
        middle=compact(raw[start:finish])
        if WITHDRAWN.search(middle) or rel=='negative':return None
        if rel=='unproven':
            return ASK if suggested.kind in {'turn','brake_then_turn'} else None
        if set(raw)&QUOTED or INDIRECT.search(words) or NEGATIVE_END.search(words) or rel=='conditional':
            return IGNORE if suggested.kind in {'turn','brake_then_turn'} else None
        # An affirmative temporal condition now forbids an immediate yaw. An unknown target remains a question.
        # Only the final pivot must have a direct present request ending. In
        # "멈췄다가 돌아 줘" the brake's past marker is part of the connector.
        clause=raw[finish:]
        if not command_form(clause,analysis(clause)) or BOUNDED.search(middle) or suggested.after_s is not None:
            return ASK if suggested.kind in {'turn','brake_then_turn'} else None
        dirs={m[0] in '오우' for m in HEADING.findall(middle)}
        if len(dirs)>1 or not dirs and not STAGE_PLACE.search(middle):
            return ASK if suggested.kind in {'turn','brake_then_turn'} else None
        if suggested.kind=='brake_then_turn':return None
        yaw=suggested.velocity[2] if suggested.kind=='turn' else (-1. if True in dirs else 1.)
        if dirs and (yaw<0) != (True in dirs):return ASK
        return Intent('brake_then_turn',(0.,0.,yaw))
    return None
