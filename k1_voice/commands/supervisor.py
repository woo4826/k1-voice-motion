"""One owner for a live motion, including scheduled work and cancellation."""
from dataclasses import asdict

from .explicit_first_clause import paused_unknown_destination
from .action_clarification import clarify_action
from .ongoing_stop import stop_current
from .stand_then_walk import interpret as ordered_stand_walk
from .brake_clause import OpenBrakeClause, explicit_lead
from .posture_request import direct_pose, posture_permission, upright_from_supported_pose
from .low_bow import KEEP, VETO, literal as low_bow_literal
from .contrastive_posture import resolve_contrast
from .ordered_pivot import after_turn
from .composed_frame import choose, frame
from .conversational_motion import grounded_clause
from .current_pivot import requests_current_pivot
from .current_motion import asks_to_continue
from .direction_correction import replacement
from .direct_motion import HALF_TURN_SECONDS, bounded_request, direct_motion
from .evidence_semantic import ground as ground_evidence
from .external_device import explicit_device_intent
from .intent import HOLD, IGNORE, SIDE_QUESTION, STOP, Intent, after_permission_question, motion_permission_query, motion_report_scope, movement_is_nonrequest, resolve
from .movement_language import resolve_direction_answer, resolve_movement, resolve_movement_ban
from .morph_slots import ground as ground_morph
from .semantic import GENERAL_QUESTION, candidate, proposal
from .structured_semantic import eligible as slot_eligible, ground as ground_slot


class Supervisor:
    def __init__(self, use_model=False, plant_after_pivot=False, plant_after_walk=False):
        self.velocity = STOP.velocity
        self.arms = {"left": 0., "right": 0.}
        self.pitch = 0.
        self.crouch = False
        self.active = None
        self.generation = 0
        self.pending = None
        self.stop_at = None
        self.brake_turn = None
        self.brake_turn_target = ""
        self.stand_walk = None
        self.open_brake_clause = None
        self.last_id = 0
        self.discard_before = float("-inf")
        self.use_model = use_model
        self.semantic_profile = "standard"
        self.model_request = None
        self.plant_after_pivot = plant_after_pivot
        self.pivot_hold = False
        self.plant_after_walk = plant_after_walk
        self.walk_hold = False

    def dispatch(self, message, wall_s, sim_s, applied_velocity, pose=None):
        kind = message["kind"]
        receipt = {"message": message, "wall_s": wall_s, "sim_s": sim_s}
        opening_brake_clause = False
        following_walk = None
        if kind == "expire_brake_clause":
            held = self.open_brake_clause
            if held is None or (held.parent_id, held.generation) != (message["parent_id"], message["generation"]):
                return dict(receipt, outcome="stale_brake_clause", generation=self.generation)
            self.open_brake_clause = None
            return dict(receipt, outcome="brake_clause_closed", generation=self.generation,
                        closed_brake_clause={"parent_id": held.parent_id, "reason": message["reason"]})
        if kind == "utterance":
            ident = message["id"]
            if ident <= self.last_id or message["onset_s"] <= self.discard_before:
                return dict(receipt, outcome="stale")
            # Audio can restore a confirmed standalone axis and release its independent
            # successor in one physics tick. game.command still describes the last
            # tick. Use the new accepted target only if that exact axis still owns it.
            restored_id = message.get("restored_axis_id")
            if restored_id is not None:
                vx, vy, yaw = self.velocity
                owns_axis = (self.semantic_profile == "movement"
                             and restored_id == self.last_id == self.active
                             and self.pending is None and self.stop_at is None
                             and not yaw and bool(vx) != bool(vy))
                if not owns_axis:
                    return dict(receipt, outcome="stale_restored_axis")
                applied_velocity = self.velocity
                receipt["command_basis_id"] = restored_id
            self.last_id = ident
            self.model_request = None
            raw = message.get("asr_raw", message["transcript"])
            if self.semantic_profile == "movement" and raw == message["transcript"]:
                following = after_permission_question(raw)
                if following:
                    receipt["permission_question_original"] = raw
                    receipt["permission_followup"] = following
                    message = dict(message, asr_raw=following, transcript=following)
                    raw = following
            if self.semantic_profile == "movement" and motion_permission_query(raw):
                if self.open_brake_clause is not None:
                    receipt["closed_brake_clause"] = {"parent_id": self.open_brake_clause.parent_id,
                                                       "reason": "permission_question"}
                    self.open_brake_clause = None
                return dict(receipt, outcome="ignore", generation=self.generation, intent=asdict(IGNORE),
                            route="permission_question", interpreted_clause=raw)
            clause = motion_report_scope(raw)
            spoken = message["transcript"] if clause is None else clause
            action = resolve(spoken, applied_velocity, self.pending)
            guarded = action.kind != "stop_and_stand" and movement_is_nonrequest(raw)
            source_clause = raw if clause is None else clause
            prohibition = resolve_movement_ban(source_clause, applied_velocity, self.pending)
            correction = (replacement(source_clause, applied_velocity, self.pending)
                          if self.semantic_profile == "movement" and source_clause and not (
                              action == STOP and spoken != raw and spoken == "정지") else None)
            reply = (resolve_direction_answer(source_clause, applied_velocity, self.pending)
                     if self.semantic_profile == "movement" and source_clause and action != STOP else None)
            device = (explicit_device_intent(source_clause, applied_velocity, self.pending)
                      if self.semantic_profile == "movement" else None)
            literal = direct_motion(source_clause) if self.semantic_profile == "movement" else None
            pose_request = (direct_pose(source_clause, self.crouch,
                                        primary_recovery=(source_clause == raw == message.get("primary_recovery_source", raw)))
                            if self.semantic_profile == "movement"
                            and source_clause and not (spoken == "정지" and spoken != raw) else None)
            observed = (pose or {}).get("settled_posture")
            supported_pose = (observed is not None and observed["confirmed_sim_s"] == sim_s
                              and ((self.crouch and observed["kind"] == "crouch")
                                   or (self.pitch > .04 and observed["kind"] == "bend")))
            if (pose_request is None and self.semantic_profile == "movement" and source_clause==raw==spoken
                    and supported_pose and not any(self.velocity) and not any(applied_velocity)):
                pose_request = upright_from_supported_pose(raw,supported_pose)
                if pose_request is not None:
                    receipt["upright_evidence"] = observed
            composed = (grounded_clause(raw, applied_velocity, self.pending, self.crouch)
                        if self.semantic_profile == "movement"
                        and not (spoken == "정지" and spoken != raw) else None)
            held, self.open_brake_clause = self.open_brake_clause, None
            linked = None
            if held is not None:
                linked, reason = held.attach(message, self.generation, wall_s)
                receipt["closed_brake_clause"] = {"parent_id": held.parent_id, "reason": reason}
            heard_brake_lead = (self.semantic_profile == "movement" and clause is None
                                and "last_voiced_s" in message and explicit_lead(raw))
            pose_active = self.crouch or self.pitch or any(self.arms.values())
            opening_brake_clause = heard_brake_lead and not pose_active
            if linked is not None:
                action, guarded = linked, True
                receipt.update(route="linked_brake_clause", brake_parent_id=held.parent_id,
                               brake_parent_generation=held.generation)
            elif opening_brake_clause:
                action, guarded = STOP, True
                receipt["route"] = "explicit_brake_lead"
            elif heard_brake_lead:
                action, guarded = HOLD, True
                receipt["route"] = "brake_lead_preserved_pose"
            elif composed is not None:
                action, interpreted = composed
                guarded = True
                receipt.update(interpreted_clause=interpreted, route="complete_direct_clause")
            elif pose_request is not None:
                action, guarded = pose_request, True
                receipt.update(interpreted_clause=source_clause, route="direct_posture")
            elif device is not None:
                action, guarded = device, True
                receipt.update(interpreted_clause=source_clause, route="external_device")
            elif reply is not None:
                action, guarded = reply, True
                receipt.update(interpreted_clause=source_clause, route="direction_answer")
            elif correction is not None:
                action, interpreted = correction
                guarded = True
                receipt.update(interpreted_clause=interpreted, route="direction_correction")
            elif prohibition is not None:
                # A shortened acoustic hypothesis cannot turn a ban into an affirmative move.
                action, guarded = prohibition, True
                receipt.update(interpreted_clause=source_clause, route="movement_ban")
            elif literal is not None:
                action, guarded = literal, True
                receipt.update(interpreted_clause=source_clause, route="direct_motion")
            elif (self.semantic_profile == "movement" and action.kind != "stop_and_stand"
                  and asks_to_continue(raw)):
                action, guarded = HOLD, True
                receipt.update(interpreted_clause=raw, route="current_motion")
            elif clause is not None:
                # Only literal commands can follow a completed report. Keep original ASR in the receipt.
                if clause and self.semantic_profile == "movement":
                    action = resolve_movement(clause, applied_velocity, self.pending) or action
                receipt.update(interpreted_clause=clause, route="report_scope")
            elif guarded:
                # Model and evidence fallbacks must not promote an incomplete or quoted raw clause.
                action = IGNORE
            elif self.semantic_profile in ("evidence", "movement") and action.kind != "stop_and_stand":
                direct = resolve(raw, applied_velocity, self.pending)
                action = ground_evidence(raw, direct, applied_velocity, self.pending)
                route = "evidence"
                if self.semantic_profile == "movement":
                    movement = resolve_movement(raw, applied_velocity, self.pending)
                    if movement is not None:
                        action, route = movement, "movement"
                    if action.kind in ("ignore", "clarify"):
                        grounded = ground_morph(raw, applied_velocity, self.pending)
                        if grounded is not None:
                            action, route = grounded, "morph_slots"
                receipt.update(message=dict(message, transcript=raw), route=route)
            # Linked generations and unfinished brake leads are resolved by the stream receiver.
            # A later pass over only the last fragment would lose the first clause and its timing.
            if (self.semantic_profile == "movement" and raw and linked is None and not heard_brake_lead
                    and not (message["transcript"] == "정지" and raw != message["transcript"])):
                reading = frame(raw, self.pending, self.crouch)
                if choose(reading, action):
                    action, guarded = reading.intent, True
                    if action == HOLD and self.brake_turn is not None:
                        action = IGNORE
                    receipt.update(route="composed_frame", interpreted_clause=reading.evidence,
                                   frame_rule=reading.rule)
            if self.semantic_profile == "movement" and message.get("asr_raw", spoken) == raw and spoken != "정지":
                ordered = after_turn(action, raw)
                if ordered is not None:
                    action, guarded = ordered, True
                    receipt.update(route="ordered_pivot_gate", interpreted_clause=raw)
            if (self.semantic_profile == "movement" and raw and clause is None and linked is None
                    and not heard_brake_lead and not (spoken == "정지" and spoken != raw)):
                contrast = resolve_contrast(raw, self.velocity, self.crouch, self.pitch, self.pending)
                if contrast is not None:
                    result, evidence, rule = contrast
                    action, guarded = result, True
                    receipt.update(route="contrastive_posture", interpreted_clause=evidence, frame_rule=rule)
            if (self.semantic_profile == "movement" and linked is None
                    and not heard_brake_lead and message["transcript"] == raw):
                ceased = stop_current(raw, self.velocity, self.stand_walk, self.brake_turn)
                if ceased is not None:
                    action, reason = ceased
                    guarded = True
                    receipt.update(route="ongoing_activity_stop", interpreted_clause=raw,
                                   activity_owner=reason)
            if (self.semantic_profile == "movement" and action.kind in ("ignore", "clarify")
                    and raw == message["transcript"] and linked is None and not heard_brake_lead
                    and self.pending is None and self.stop_at is None
                    and self.brake_turn is None and self.stand_walk is None
                    and requests_current_pivot(raw, self.velocity, applied_velocity)):
                action, guarded = HOLD, True
                receipt.update(route="current_pivot", interpreted_clause=raw)
            eligible = slot_eligible if self.semantic_profile == "slots" else candidate
            if self.semantic_profile == "movement" and not (spoken == "정지" and raw != spoken):
                ordered = ordered_stand_walk(raw, queued=self.stand_walk is not None)
                if ordered is not None:
                    action, following_walk, guarded = ordered.action, ordered.following, True
                    receipt.update(route="ordered_stand_walk", interpreted_clause=raw)
            if (self.semantic_profile == "movement" and raw == spoken and clause is None
                    and linked is None and not heard_brake_lead and following_walk is None):
                clarification = clarify_action(raw, action, self.pending)
                if clarification is not None:
                    action, question_route = clarification
                    guarded = True
                    receipt.update(route=question_route, interpreted_clause=raw)
            # A preserved squat/bow after "which side?" cannot enter the walking
            # policy immediately. Give this exact answer its own standing sequence;
            # the existing physical gate releases it only after both feet settle.
            if (self.semantic_profile == "movement" and self.pending == SIDE_QUESTION
                    and (self.crouch or self.pitch > .04)
                    and reply is not None and action == reply and action.kind == "move"
                    and action.velocity[0] == 0. and action.velocity[1] != 0. and action.velocity[2] == 0.
                    and following_walk is None):
                receipt.update(route="posture_side_answer", question_id=self.active,
                               question_generation=self.generation, interpreted_clause=source_clause)
                action, following_walk, guarded = STOP, action, True
            # While getting up, a clear new translation replaces the reserved one.
            # A first translation can use the same queue if the simulator actually
            # confirmed a stationary non-upright pose on this utterance's tick.
            if (self.semantic_profile == "movement" and following_walk is None
                    and (self.stand_walk is not None or supported_pose) and not any(self.velocity)
                    and not any(applied_velocity) and action.kind == "move" and action.after_s is None
                    and not action.velocity[2] and any(action.velocity[:2])
                    and clause is None and prohibition is None):
                receipt["translation_route"] = receipt.get("route")
                receipt["route"] = "replace_stand_walk" if self.stand_walk is not None else "stand_before_translation"
                if self.stand_walk is not None:
                    receipt["replaced_walk_generation"] = self.generation
                else:
                    receipt["translation_from_posture"] = observed
                action, following_walk, guarded = STOP, action, True
            low = (pose or {}).get("low_bow", {})
            pending_bow = self.stand_walk is not None and self.stand_walk.kind == "torso"
            if self.semantic_profile == "movement" and not (spoken == "정지" and raw != spoken):
                if pending_bow and low_bow_literal(VETO, raw):
                    action, following_walk, guarded = STOP, None, True
                    receipt["route"] = "cancel_reserved_bow"
                elif low.get("low") and low_bow_literal(VETO, raw):
                    action, following_walk, guarded = HOLD, None, True
                    receipt["route"] = "keep_low_after_bow_veto"
                elif low.get("low") and low_bow_literal(KEEP, raw):
                    action, following_walk, guarded = HOLD, None, True
                    receipt.update(route="keep_requested_low_pose", feedback="현재 낮은 자세를 유지합니다.")
                elif low.get("low") and action.kind == "torso" and action.target == "bend":
                    if low["safe_to_rise"]:
                        action, following_walk, guarded = STOP, action, True
                        receipt.update(route="stand_before_bow", starting_posture=low)
                    else:
                        action, following_walk, guarded = HOLD, None, True
                        receipt.update(route="hold_low_bow_unsupported", starting_posture=low,
                                       feedback="지지가 안정될 때까지 추가 숙임을 보류합니다.")
            # A genuine request to keep a physical posture supersedes a queued goal.
            # Other HOLD/IGNORE decisions continue to preserve their active owner.
            if (self.semantic_profile == "movement" and self.stand_walk is not None
                    and not (spoken == "정지" and raw != spoken)):
                named_low = low_bow_literal(KEEP, raw)
                keep_current = action == HOLD and receipt.get("frame_rule") in ("current_pose", "prohibition_then_hold")
                if named_low or keep_current:
                    return_low = (named_low and low.get("safe_to_rise") and low.get("height_drop_m", 0.) > .10
                                  and min(low.get("knee_delta_rad", [0., 0.])) > .60)
                    action = Intent("torso", target="crouch") if return_low else STOP
                    following_walk, guarded = None, True
                    receipt.update(route="cancel_reserved_goal_for_pose", starting_posture=low,
                                   cancelled_goal=self.stand_walk.target or self.stand_walk.kind,
                                   posture_after_cancel="crouch" if return_low else "complete_neutral_recovery")
            if self.use_model and clause is None and not guarded and action.kind == "ignore" and eligible(message["transcript"]):
                job = {
                    "id": ident, "generation": self.generation, "deadline_wall_s": wall_s + 1.8,
                    "context": {"utterance": message["transcript"], "body_velocity": applied_velocity,
                                "posture": pose, "currently_asking": self.pending.question if self.pending else None},
                }
                if self.semantic_profile == "slots":
                    job["context"].update(applied_arms=list(self.arms.values()), applied_pitch=self.pitch)
                self.model_request = (message, job)
                return dict(receipt, outcome="model_requested", request=job)
            if (self.semantic_profile == "movement" and action == IGNORE and not guarded
                    and receipt.get("route") == "evidence" and clause is None and linked is None
                    and self.pending is None and self.stand_walk is None and self.brake_turn is None
                    and self.stop_at is None and any(self.velocity) and any(applied_velocity)
                    and not (spoken == "정지" and spoken != raw)):
                pause = paused_unknown_destination(raw)
                if pause:
                    action = Intent("clarify", question="먼저 멈췄어요. 어느 방향으로 갈까요?")
                    receipt.update(route="explicit_pause_unknown_direction", applied_pause_clause=pause,
                                   destination_resolved=False)
            if (self.semantic_profile == "movement" and clause is None and linked is None
                    and not heard_brake_lead and not movement_is_nonrequest(raw)
                    and not (spoken == "정지" and spoken != raw)):
                requested = (IGNORE if posture_permission(raw)
                             else bounded_request(raw, any(self.velocity) or any(applied_velocity)))
                if requested is not None:
                    action, guarded = requested, True
                    receipt.update(route="bounded_request", interpreted_clause=raw)
        elif kind == "model_result":
            if self.model_request is None:
                return dict(receipt, outcome="stale_model")
            original, job = self.model_request
            if message["id"] != job["id"] or message["generation"] != self.generation:
                return dict(receipt, outcome="stale_model")
            self.model_request = None
            ident = original["id"]
            expired = wall_s >= job["deadline_wall_s"]
            velocity = tuple(job["context"]["body_velocity"])
            if expired or message.get("error"):
                action = GENERAL_QUESTION
            elif self.semantic_profile == "slots":
                action = ground_slot(original["transcript"], message["code"], velocity, self.pending)
            else:
                action = proposal(original["transcript"], message["code"], velocity)
            receipt.update(message=original, route="model", model=message, timed_out=expired,
                           semantic_profile=self.semantic_profile)
        elif kind in ("stand_walk_ready", "stand_walk_timeout"):
            saved = self.stand_walk
            if saved is None or (message.get("sequence_id"), message.get("generation")) != (self.active, self.generation):
                return dict(receipt, outcome="stale_stand_walk")
            ident = self.active
            action = saved if kind == "stand_walk_ready" else STOP
            receipt.update(route=kind, sequence_id=ident, stand_generation=self.generation)
        elif kind in ("brake_turn_ready", "brake_turn_timeout"):
            if self.brake_turn is None or message["generation"] != self.generation:
                return dict(receipt, outcome="stale_brake_turn")
            ident = self.active if kind == "brake_turn_ready" else kind
            action = STOP
            if kind == "brake_turn_ready":
                action = (Intent("sequence", self.brake_turn, target="half_turn", after_s=HALF_TURN_SECONDS)
                          if self.brake_turn_target == "half_turn" else Intent("turn", self.brake_turn))
            receipt.update(route=kind, sequence_id=self.active, brake_generation=self.generation)
        elif kind in ("abort", "reset", "disconnect", "scheduled_stop"):
            self.model_request = None
            if kind != "scheduled_stop":
                self.discard_before = wall_s
            ident, action = kind, STOP
        else:
            raise ValueError(f"Unknown input kind {kind}")
        if self.stand_walk is not None and action.kind not in ("ignore", "hold"):
            if kind not in ("stand_walk_ready", "stand_walk_timeout"):
                receipt["cancelled_stand_walk"] = self.active
            self.stand_walk = None
        if self.brake_turn is not None and action.kind != "ignore":
            if kind not in ("brake_turn_ready", "brake_turn_timeout"):
                receipt["cancelled_brake_turn"] = self.active
            self.brake_turn = None
            self.brake_turn_target = ""
        if kind != "utterance" and self.open_brake_clause is not None and action.kind not in ("ignore", "hold"):
            receipt["closed_brake_clause"] = {"parent_id": self.open_brake_clause.parent_id, "reason": kind}
            self.open_brake_clause = None
        receipt["intent"] = asdict(action)
        if action.kind in ("ignore", "hold"):
            return dict(receipt, outcome=action.kind, generation=self.generation)
        if action.kind == "clarify" and action == self.pending:
            return dict(receipt, outcome="clarify_already_asked", generation=self.generation)
        previous = self.active
        self.generation += 1
        self.active = ident
        if opening_brake_clause:
            self.open_brake_clause = OpenBrakeClause.from_message(message, self.generation, wall_s)
            receipt["open_brake_clause"] = asdict(self.open_brake_clause)
        self.pending = action if action.kind == "clarify" else None
        stationary = action.kind in ("stop_and_stand", "clarify", "brake_then_turn")
        self.pivot_hold = self.plant_after_pivot and stationary and (
            self.pivot_hold or (not any(applied_velocity[:2]) and abs(float(applied_velocity[2])) > .15)
        )
        self.walk_hold = self.plant_after_walk and stationary and (
            self.walk_hold or (float(applied_velocity[0]) > .10 and
                               abs(float(applied_velocity[1])) < .035 and abs(float(applied_velocity[2])) < .1)
        )
        observed = (pose or {}).get("settled_posture")
        keep_posture = (self.semantic_profile == "movement" and kind == "utterance"
                        and action.kind == "clarify" and observed is not None
                        and observed["confirmed_sim_s"] == sim_s and not any(self.velocity)
                        and not any(applied_velocity) and not any(self.arms.values())
                        and ((self.crouch and observed["kind"] == "crouch")
                             or (not self.crouch and self.pitch > .04 and observed["kind"] == "bend")))
        if keep_posture:
            receipt["preserved_posture"] = observed
        if action.kind != "arm" and not keep_posture:
            self.crouch = action.kind == "torso" and action.target == "crouch"
        self.velocity = action.velocity
        if action.kind == "brake_then_turn":
            self.brake_turn = action.velocity
            self.brake_turn_target = action.target
            self.velocity = STOP.velocity
            receipt.update(reserved_velocity=self.brake_turn, sequence_id=ident)
        if following_walk is not None:
            self.stand_walk = following_walk
            if following_walk.kind == "torso":
                receipt.update(reserved_posture=following_walk.target, sequence_id=ident)
            else:
                receipt.update(reserved_walk=list(following_walk.velocity), sequence_id=ident)
        self.stop_at = sim_s + action.after_s if action.after_s is not None else None
        if action.kind in ("stop_and_stand", "move", "turn", "sequence", "clarify", "brake_then_turn"):
            self.arms = dict.fromkeys(self.arms, 0.)
            if not keep_posture:
                self.pitch = 0.
        elif action.kind == "arm":
            if action.target in ("single_up", "single_small"):
                self.arms = dict.fromkeys(self.arms, 0.)
            for side in action.sides:
                self.arms[side] = {"up": 1.20, "more": min(1.55, self.arms[side] + .24),
                                   "down": 0., "single_up": .78, "single_small": .31}[action.target]
        elif action.kind == "torso":
            self.pitch = .19 if action.target == "bend" else 0.
        return dict(receipt, outcome="applied", generation=self.generation, cancelled=previous,
                    velocity=self.velocity, arms=self.arms.copy(), pitch=self.pitch, pivot_hold=self.pivot_hold,
                    walk_hold=self.walk_hold)
