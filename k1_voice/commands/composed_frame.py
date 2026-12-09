"""Interpret one complete, directed utterance in body coordinates. No cross-turn buffer."""
from dataclasses import dataclass, replace
from functools import lru_cache
import re

from .intent import HOLD, IGNORE, STOP, Intent, compact, sidestep
from .morph_runtime import load
from .movement_language import SHORT_MOVE_S

TURN_RATE = 1.
BRIEF_S = SHORT_MOVE_S
ASK = Intent("clarify", question="어떤 동작과 방향으로 할까요?")
AXIS = re.compile(r"왼(?:쪽|편)|오른(?:쪽|편)|좌측|우측|앞쪽|앞편|앞|뒤쪽|뒤편|뒷쪽|뒷편|뒤")
AXIS_NAME = {"왼":"left","좌":"left","오":"right","우":"right","앞":"forward","뒤":"backward","뒷":"backward"}
TRAVEL = {"가","걸","걷","걸어가","움직이","옮기","나가"}
ROTATE = {"돌","돌리","틀"}
RISE = {"일어서","일어나"}
BODY = {"허리","몸","몸통","상체","무릎","자세","기본자세","키","발","걸음","보행"}
NOUNS = BODY | set("왼쪽 왼편 오른쪽 오른편 뒤 앞 앞쪽 앞편 뒤쪽 뒤편 뒷쪽 대각선 방향 제자리 자리 위치 기본 처음 선 지금 현재 여기 거기 옆 반대 몸체 회전 이동 초기 리셋 걷기 동작 차례 쪽 이번 처음 지금 오늘 걸음 키 높이 조금 속도 유지 허벅지 발걸음 이때 이제 살짝 말 얼마큼 끝 바로 앞으로 원래 원 자세 약간".split())
COMMAND_END = {"어","아","게","ᆸ시다","읍시다","십시다","어요","세요","십시오","자","ᆯ래","ᆯ래요","죠","지요","ᆯ까","ᆯ까요"}
NEG = re.compile(r"지(?:는)?(?:말|마|않)|(?:하|가|걷|돌)진마|지못|하지마")
UNSAFE = re.compile(r"라[고는]+(?:말|했)|라고하면|나중에|할때|(?:으)?려면|수있|가능|할줄|어떻게|궁금|였니|을까봐|말하면|고싶|아직안")
BRIEF = re.compile(r"조금만|좀만|살짝(?:만)?|잠깐(?:만)?|짧게(?:만)?")
PREVIOUS = re.compile(r"었|았|했|갔|됐|네[요]?$|잖아|있어|여기까지|거기까지|그만$|필요(?:는|가)?없어$|빼|말고|지마|아니|아냐|하던|하려던|정했|골랐|갈까|걸을까|을지|할지|회전이야|동작이야|자세로돌아가|지금당장이야")
MARKER = re.compile(r"아니야|아냐|아니(?!라)|말고|빼고")
QUOTED = set('“”‘’「」"\'')
STOP_FIRST = re.compile(r"(?:멈추고(?:나서)?|멈춘(?:다음|뒤|후)(?:에)?|정지하고(?:나서)?|서고(?:나서)?|섰다가)")
GOAL_CHOICE = re.compile(r"(?:정했|정한|정할게|골랐|고를게|결정했)")
UNSUPPORTED = re.compile(r"미터|센티|[0-9]|한걸음|두걸음|세걸음|한발짝|두발짝|한바퀴|반바퀴|도만큼")
ALT = re.compile(r"또는|혹은|아니면|(?:쪽|편)(?:이나|이든|이거나)")
LOCATION = {"여기","거기","제자리","자리","이쯤","그쯤","이곳","그곳"}
@dataclass(frozen=True)
class Reading:
    intent: Intent
    evidence: str
    rule: str
    overrides: bool = False

@lru_cache(maxsize=256)
def analysis(text):
    model,_ = load()
    if model is None:return ()
    return tuple((t.form,t.tag.split('-')[0],t.start,t.len) for t in model.tokenize(text))

def axis_of(words):
    return list(dict.fromkeys(AXIS_NAME[m.group()[0]] for m in AXIS.finditer(words)))

def allowed_content(tokens):
    for word,tag,_,_ in tokens:
        if tag in {"NNG","NNP","NP"} and word not in NOUNS | LOCATION:
            return False
    return True

def surface_parts(text):
    """Boundaries within this ASR only. Non-final clauses need their own scope evidence."""
    parts=[x.strip() for x in re.split(r"[.!?…。？！]+",text) if x.strip()]
    return parts or [text]

def vector(axes,diagonal):
    sides=set(axes)&{"left","right"};lng=set(axes)&{"forward","backward"}
    if len(sides)>1 or len(lng)>1 or not axes or (diagonal and not sides):return ASK
    if sides and (lng or diagonal):
        return Intent("move",(-.19 if "backward" in lng else .19,-.19 if "right" in sides else .19,0.))
    if sides:return sidestep(1 if "left" in sides else -1)
    return Intent("move",(-.28 if "backward" in lng else .4,0.,0.))

def goal(axis,mode,brief=False,diagonal=False,in_place=False):
    if mode=="travel":i=vector(axis,diagonal)
    elif len(axis)==1 and axis[0] in ("left","right") or not axis and in_place:
        side=axis[0] if axis else "left"
        i=Intent("turn",(0.,0.,-TURN_RATE if side=="right" else TURN_RATE))
    else:return ASK
    if brief and i.kind in ("turn","move"):
        return replace(i,kind="sequence" if i.kind=="move" else i.kind,after_s=BRIEF_S)
    return i

def pending_mode(question):
    q=question.question if question else ""
    if "돌" in q:return "turn"
    if "갈까요" in q or "움직일까요" in q or "대각선" in q:return "travel"
    return None

def command_form(text,tokens):
    words=compact(text)
    restated=bool(re.search(r"달라(?:고(?:요)?|는(?:거|말)(?:야|예요|이야))$",words))
    terminal=[(w,t) for w,t,_,_ in tokens if t not in ("SF","SP","SE")]
    # Kiwi may tag the polite particle 요 separately after a volitional ending.
    if terminal[-1:]==[("요","JX")]:
        terminal.pop()
    if not terminal:return False
    offered_help = len(terminal)>=4 and terminal[-4:]==[("주","VX"),("시","EP"),("겠","EP"),("어요","EF")]
    if terminal[-1][0] not in COMMAND_END or terminal[-1][1] not in ("EF","EC"):
        return restated
    if any(t=='EP' and w=='었' for w,t in terminal):return False
    if text.rstrip().endswith(("?","？")) and not offered_help and terminal[-1][0] not in {"ᆯ래","ᆯ래요","ᆯ까","ᆯ까요","세요"}:return False
    return True

def direct_clause(text,pending,crouched):
    words=compact(text);tokens=analysis(text)
    if not tokens or any(t=="NNB" and w in {"뼘","걸음","초","분","도"} for w,t,_,_ in tokens) or NEG.search(words) or UNSAFE.search(words) or not allowed_content(tokens):return None
    axes=axis_of(words); forms={w for w,t,_,_ in tokens}
    # Selection can be an answer on its own. A following actual action is not an answer.
    choice = GOAL_CHOICE.search(words)
    motion_verbs = {w for w,t,_,_ in tokens if t=="VV"} & (ROTATE | TRAVEL | RISE | {"숙이","멈추","웅크리"})
    if choice and axes and not motion_verbs:
        mode=pending_mode(pending)
        result=goal(axes,mode,'얼마나' in pending.question,'대각선' in words) if mode else ASK
        return Reading(result,text,"answer_to_active_question",True)
    if not command_form(text,tokens):return None
    # Identify principal motion from verb lemmas; direction nouns do not determine motion type.
    # An attributive "멈춘 자리에서" supplies location. It does not command a stop.
    verbs=[w for j,(w,t,_,_) in enumerate(tokens) if t=="VV"
           and not (j+2<len(tokens) and tokens[j+1][1]=="ETM" and tokens[j+2][0] in {"자리","위치","자세"})]
    if any(w in {"면","다가"} and t=="EC" for w,t,_,_ in tokens):return None
    # A nominalized activity is the object of ending it, not an additional goal.
    if "멈추" in verbs and re.search(r"(?:걷|가|움직이|돌)(?:는(?:거|걸|건)|기)(?:은|는|를)?그만(?:하고|두고|끝내고)",words):
        verbs=[w for w in verbs if w not in TRAVEL|ROTATE]
    if set(verbs) & (TRAVEL | ROTATE) and set(verbs) & (RISE | {"낮추","숙이","웅크리","멈추","굽히","펴"}):return None
    if "멈추" in verbs and any(w in verbs for w in ROTATE | TRAVEL):return None
    if any(v in {"적히","쓰이","보이","읽","들리","알리"} for v in verbs):return None
    if not verbs and not (forms & {"리셋","회전","초기"}):return None
    if any(w in verbs for w in RISE) or "리셋" in words or "초기화" in words:
        action=STOP
    elif "멈추" in verbs or ("서" in verbs and ("자세" in words or verbs[-1]=="서")) or "정지" in words:
        action=STOP
    elif "웅크리" in verbs or ("무릎" in forms and "굽히" in verbs and not forms & {"허리","상체"}):
        action=HOLD if crouched else Intent("torso",target="crouch")
    elif "낮추" in verbs or ("낮" in forms and "지" in forms and "하" in forms):
        if not forms & {"몸","자세","기본자세","키"}:return None
        action=HOLD if crouched else Intent("torso",target="crouch")
    elif "숙이" in verbs or ("굽히" in verbs and forms & {"허리","상체","몸통"}):
        action=Intent("torso",target="bend")
    elif "버티" in verbs and crouched:action=HOLD
    else:
        turn=any(v in ROTATE for v in verbs) or "회전" in forms
        travel=any(v in TRAVEL for v in verbs) or "이동" in forms
        if turn==travel:return None
        if UNSUPPORTED.search(words):return Reading(ASK,text,"unsupported_exact_extent",True)
        if ALT.search(words):return Reading(ASK,text,"conflicting_axis",True)
        diagonal_explicit="대각선" in words or "비스듬" in words
        action=goal(axes,"turn" if turn else "travel",bool(BRIEF.search(words)),"대각선" in words or "비스듬" in words, "자리" in words)
        explicit_plane = travel and len(axes)==2 and action.kind=="move"
        exact_brief_turn = turn and action.after_s is not None
        return Reading(action,text,"predicate_coordinate",explicit_plane or exact_brief_turn or
                       (action.kind=="clarify" and (bool(axes) or diagonal_explicit)))
    return Reading(action,text,"posture_or_brake")

def incompatible_postures(text,tokens):
    """Alternative or successive concrete actions cannot be silently flattened into one."""
    verbs={w for w,t,_,_ in tokens if t=="VV"}
    forms={w for w,_,_,_ in tokens}
    posture=set()
    if verbs & {"숙이","수그리"}:posture.add("bend")
    if verbs & {"웅크리","앉","낮추"} or ("굽히" in verbs and "무릎" in forms):posture.add("crouch")
    if verbs & RISE or "서" in verbs:posture.add("stand")
    if verbs & TRAVEL:posture.add("travel")
    if verbs & ROTATE:posture.add("turn")
    connective=any(w in {"거나","든지","다가"} and t=="EC" for w,t,_,_ in tokens)
    # The dependent time noun 뒤/후 does not mean backwards movement.
    temporal=any(t=="ETM" and next_word in {"뒤","후","다음"} for (_,t,_,_),(next_word,_,_,_) in zip(tokens,tokens[1:]))
    connective=connective or temporal
    if temporal:
        for j,(w,tag,start,width) in enumerate(tokens[1:],1):
            if w not in {"뒤","후","다음"} or tokens[j-1][1]!="ETM":
                continue
            before,after=text[:start],text[start+width:]
            first,second=set(axis_of(compact(before))),set(axis_of(compact(after)))
            explicit_before=any(t=="VV" and v in TRAVEL for v,t,_,_ in tokens[:j])
            explicit_after=any(t=="VV" and v in TRAVEL for v,t,_,_ in tokens[j+1:])
            if explicit_before and explicit_after and first and second and first!=second:
                return True
    return len(posture)>1 and connective

def conditional_stop_question(text, tokens):
    """The stop stem in a concessive clause cannot answer an interrogative tail."""
    if not (text.rstrip().endswith(("?", "？")) or
            any(tag=="EF" and word in {"ᆯ까", "ᆯ까요", "을까", "을까요"} for word,tag,_,_ in tokens)):
        return False
    for index,(verb,tag,_,_) in enumerate(tokens):
        if (verb,tag)==("멈추","VV"):
            ending=index+1
        elif verb=="정지" and tokens[index+1:index+2] and tokens[index+1][:2] in {("하","XSV"),("하","VV")}:
            ending=index+2
        else:
            continue
        token_pairs=[token[:2] for token in tokens[ending:ending+2]]
        if token_pairs[:1] in [[("어도","EC")],[("아도","EC")],[("더라도","EC")]]:
            tail=tokens[ending+1:]
        elif token_pairs in [[("어","EC"),("도","JX")],[("아","EC"),("도","JX")]]:
            tail=tokens[ending+2:]
        else:
            continue
        concrete=TRAVEL | ROTATE | RISE | {"멈추","서","숙이","웅크리","낮추","굽히","펴","들","올리","내리"}
        if not any(t=="VV" and w in concrete or w in {"리셋","초기화","정지","회전","이동"} for w,t,_,_ in tail):
            return True
    return False


def protected_reading(text):
    tokens=analysis(text)
    forms={w for w,t,_,_ in tokens}
    words=compact(text)
    if conditional_stop_question(text,tokens):
        return Reading(IGNORE,text,"dependent_stop_question",True)
    reporting=[j for j,(word,tag,_,_) in enumerate(tokens) if word in {"라고","다고","자고"} and tag in {"EC","JKQ"}]
    if reporting:
        tail=tokens[reporting[-1]+1:]
        main=[word for word,tag,_,_ in tail if tag=="VV"]
        if main in (["쓰"],["쓰이"],["적히"]) and any(word=="있" for word,_,_,_ in tail):
            return Reading(IGNORE,text,"written_request_report",True)
    if incompatible_postures(text,tokens) and command_form(text,tokens) and not UNSAFE.search(words):
        return Reading(ASK,text,"unresolved_multiple_goals",True)
    if forms & {"허리","상체","팔","몸통","무릎"} and forms & ROTATE:
        return Reading(IGNORE,text,"unsupported_partial_body_rotation",True)
    if any(w=="면" and t=="EC" for w,t,_,_ in tokens) and not re.search(r"면(?:돼|됐어)(?:요|바로|지금|이제|$)",words):
        return Reading(IGNORE,text,"unobserved_condition",True)
    if re.search(r"고(?:는)?있(?:어|어요|네|네요|었어)$",words) and not re.search(r"(?:그대로|계속).*(?:있어|있어요)$",words):
        return Reading(IGNORE,text,"ongoing_motion_description",True)
    return None

def frame(text,pending,crouched):
    if not text or len(text)>145 or set(text)&QUOTED:return None
    parts=surface_parts(text)
    if len(parts)==1:
        protected=protected_reading(text)
        if protected:return protected
    final=parts[-1];words=compact(final)
    # Clauses with an open condition remain under its scope even if an ASR inserts punctuation.
    if any(UNSAFE.search(compact(p)) for p in parts):return None
    prefix=parts[:-1]
    commas=[x.strip() for x in re.split(r"[,，]",final) if x.strip()]
    if len(commas)>1 and all(PREVIOUS.search(compact(x)) for x in commas[:-1]):
        prefix+=commas[:-1];final=commas[-1];words=compact(final)
    if prefix and not all(PREVIOUS.search(compact(p)) or re.fullmatch(r"(?:자|아|응|맞아|그래|그럼|아주조금만)",compact(p)) for p in prefix):
        return None
    # A connector cancels only an explicitly mentioned earlier motion. It never creates a missing verb.
    corrections=list(MARKER.finditer(final))
    if corrections:
        earlier=final[:corrections[-1].start()];later=final[corrections[-1].end():].lstrip(" ,，")
        if later and (axis_of(compact(earlier)) or any(w in BODY or w in TRAVEL|ROTATE|{"숙이","웅크리","멈추","낮추"} for w,t,_,_ in analysis(earlier))):
            result=direct_clause(later,pending,crouched)
            if result:return Reading(result.intent,later,"corrected_final_clause",True)
    sequence=STOP_FIRST.search(final.replace(" ",""))
    if sequence:
        unspaced=final.replace(" ","");front=unspaced[:sequence.start()]
        if front and not re.fullmatch(r"(?:(?:먼저|지금|걷는걸|걷던걸|걸음(?:을)?|걷기를|일단|우선|여기서|거기서))*",front):return None
        right=unspaced[sequence.end():];a=axis_of(right)
        # Use original token boundaries to identify the imperative in the dependent clause.
        # A completed brake anchors the pivot even when "제자리" is implied.
        positions=[j for j,ch in enumerate(final) if ch!=" "]
        remainder=final[positions[sequence.end()-1]+1:].strip()
        follow=direct_clause(remainder,None,crouched)
        if follow and follow.intent.kind=="turn" and follow.intent.after_s is None and len(a)==1:
            return Reading(Intent("brake_then_turn",follow.intent.velocity),remainder,"brake_before_turn",True)
        if not NEG.search(right) and not UNSAFE.search(right) and ("제자리" in right or "자리" in right) and re.fullmatch(r"(?:그|이|제)자리(?:에서|서|로)?(?:(?:왼쪽|오른쪽|오른편|왼편)(?:으?로)?)?(?:몸을)?(?:돌아|돌려|회전해)(?:봐|줘|주세요|줄래)?[.?!]?",right):
            i=goal(a,"turn",in_place=True)
            if i.kind=="turn":return Reading(Intent("brake_then_turn",i.velocity),right,"brake_before_turn",True)
    result=direct_clause(final,pending,crouched)
    if result and result.rule=="posture_or_brake" and STOP_FIRST.search(words) and result.intent==STOP:
        return None
    if result and prefix and result.intent.kind in ("turn","move") and any(BRIEF.fullmatch(compact(q).removeprefix("아주")) for q in prefix):
        return Reading(replace(result.intent,kind="sequence" if result.intent.kind=="move" else "turn",after_s=BRIEF_S),
                       final,"preceding_explicit_extent",True)
    if result and prefix and result.intent.kind=="clarify" and not result.overrides:
        return None
    if result and (prefix or result.overrides):
        return Reading(result.intent,result.evidence,result.rule,True)
    return result

def choose(reading,old):
    """Retain recognized contextual reply, calibrated speed and duration where meanings match."""
    if not reading:return False
    new=reading.intent
    if new.kind=="clarify":
        if reading.rule=="unresolved_multiple_goals":
            return old.kind in {"turn","move","torso","stop_and_stand"}
        if old.kind=="clarify":return False
        if reading.rule=="answer_to_active_question":return old.kind=="ignore"
        return reading.overrides and reading.rule in {"conflicting_axis","unsupported_exact_extent","predicate_coordinate","unresolved_multiple_goals"}
    if old.kind==new.kind:
        signs=lambda v:tuple((n>0)-(n<0) for n in v)
        if signs(old.velocity)==signs(new.velocity) and old.target==new.target and (old.after_s is None)==(new.after_s is None):
            return False
    return old.kind in {"ignore","clarify"} or reading.overrides
