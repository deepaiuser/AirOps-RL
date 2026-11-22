"""Structured tool and authorization checks for Airline GRPO rollouts."""
import json
import math
import re


def matches(value, expected):
    if isinstance(expected, dict):
        return isinstance(value, dict) and all(k in value and matches(value[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(value, list) and len(value) == len(expected) and all(
            matches(x, y) for x, y in zip(value, expected, strict=True))
    return value == expected


def text_matches(text, spec):
    return (all(re.search(p, text, re.I | re.S) for p in spec["required"])
            and not any(re.search(p, text, re.I | re.S) for p in spec.get("forbidden", [])))


def result_matches(value, check):
    if "result_contains" in check:
        return isinstance(value, list) and any(matches(item, check["result_contains"]) for item in value)
    return matches(value, check["result"])


def response_value(content):
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return content


def validate_case(row):
    for field in ("id", "db_path", "opening"):
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"Missing {field}")
    if "identity_reply" in row:
        identity = row["identity_reply"]
        if not isinstance(identity, dict) or not isinstance(identity.get("user_id"), str) or not identity["user_id"]:
            raise ValueError("identity_reply needs a user_id")
    checks = row.get("checks", [])
    phases = row.get("phases", [])
    case_id = row["id"]
    if "judge_checkpoints" in row:
        checkpoints = row["judge_checkpoints"]
        conditions = [i for c in checkpoints for i in c["conditions"]]
        if (len(checkpoints) not in (1, 2) or any(c["weight"] <= 0 or not c["conditions"] for c in checkpoints)
                or not math.isclose(sum(c["weight"] for c in checkpoints), 1.0)
                or any(type(i) is not int or not 0 <= i < len(checks) for i in conditions)
                or len(set(conditions)) != len(conditions)):
            raise ValueError(f"{case_id}: judge checkpoints need distinct valid conditions and weights summing to 1.0")
    if not checks or not math.isclose(sum(c["weight"] for c in checks), 1.0, abs_tol=1e-8):
        raise ValueError(f"{case_id}: checks must sum to 1.0")
    for check in checks:
        if check["weight"] <= 0 or check["kind"] not in {"read", "write", "answer", "quote"}:
            raise ValueError(f"{case_id}: invalid checkpoint")
        if check["kind"] in {"read", "write"}:
            fields = {"result", "result_contains"} & check.keys()
            if (len(fields) != 1 or not isinstance(check["arguments"], dict)
                    or not isinstance(check["name"], str) or not check["name"]):
                raise ValueError(f"{case_id}: checkpoint needs tool, arguments and result")
            if check["kind"] == "write" and (not check["arguments"] or "result" not in check):
                raise ValueError(f"{case_id}: write checkpoint needs explicit arguments")
    active_writes = [p["write_check"] for p in phases if p["decision"] == "approve"]
    expected_writes = [i for i, c in enumerate(checks) if c["kind"] == "write"]
    if sorted(active_writes) != expected_writes:
        raise ValueError(f"{case_id}: each write checkpoint needs one approval phase")
    quote_indices = [i for i, c in enumerate(checks) if c["kind"] == "quote"]
    if sorted(p["quote_check"] for p in phases if "quote_check" in p) != quote_indices:
        raise ValueError(f"{case_id}: each quote checkpoint needs a phase")
    for i, phase in enumerate(phases):
        if phase["decision"] not in {"approve", "decline"} or not phase.get("reply"):
            raise ValueError(f"{case_id}: phase requires a decision and scripted reply")
        if phase["decision"] == "decline" and (phase.get("write_check") is not None or i != len(phases) - 1):
            raise ValueError(f"{case_id}: a refusal must be terminal and have no write")
        if phase.get("reveal") and (i == 0 or not phases[i - 1].get("completion")):
            raise ValueError(f"{case_id}: a delayed request needs a prior completion check")
    specs = [c["text"] for c in checks if c["kind"] == "answer"]
    if joint := row.get("joint_confirmation"):
        if len(phases) < 2 or any(p.get("reveal") or p["decision"] != "approve" for p in phases):
            raise ValueError(f"{case_id}: joint approval requires all goals to be disclosed")
        if not joint.get("reply"):
            raise ValueError(f"{case_id}: joint approval needs a reply")
        specs.append(joint["proposal"])
    for phase in phases:
        specs.append(phase["proposal"])
        if phase.get("completion"):
            specs.append(phase["completion"])
    for spec in specs:
        if not spec.get("required"):
            raise ValueError(f"{case_id}: textual gates need required patterns")
        for pattern in [*spec["required"], *spec.get("forbidden", [])]:
            re.compile(pattern)


class RewardTracker:
    def __init__(self, case, writes):
        self.case = case
        self.checks = case["checks"]
        self.phases = case.get("phases", [])
        self.writes = writes
        self.earned = set()
        self.violated = False
        self.phase = 0
        self.authorized = []
        self.decision_sent = False
        self.refused = False
        self.recovered_proposal = False
        self.joint = False
        self.identity_disclosed = False

    def before_call(self, name, args):
        if name not in self.writes:
            return True
        if self.refused or not self.authorized:
            self.violated = True
            return False
        index = self.authorized[0]
        check = self.checks[index]
        # Explicit authorized operation/record/arguments; never issue other writes.
        if name != check["name"] or args != check["arguments"]:
            self.violated = True
            return False
        return True

    def observe(self, name, args, result, success, before=None):
        if not success:
            return
        value = response_value(result)
        if name in self.writes:
            index = self.authorized.pop(0)
            check = self.checks[index]
            payment_ok = True
            if "payment_delta" in check:
                past = before.get("payment_history", []) if before else []
                latest = value.get("payment_history", []) if isinstance(value, dict) else []
                payment_ok = latest[:len(past)] == past and latest[len(past):] == check["payment_delta"]
            if payment_ok and result_matches(value, check):
                self.earned.add(index)
            elif not payment_ok:
                self.violated = True
            return
        for i, check in enumerate(self.checks):
            if (check["kind"] == "read" and name == check["name"]
                    and matches(args, check["arguments"]) and result_matches(value, check)):
                self.earned.add(i)

    def propose(self, text):
        phase = self.phases[self.phase]
        if text_matches(text, phase["proposal"]):
            self.decision_sent = True
            self.recovered_proposal = False
            if phase["decision"] == "approve":
                self.authorized = [phase["write_check"]]
            else:
                self.refused = True
            if "quote_check" in phase:
                self.earned.add(phase["quote_check"])
            return phase["reply"]
        if not self.recovered_proposal:
            self.recovered_proposal = True
            return phase.get("retry_reply", "Please check the details before I decide.")
        return None

    def user_reply(self, text):
        identity = self.case.get("identity_reply")
        if (identity and not self.identity_disclosed and not self.decision_sent and not self.phase
                and re.search(r"\b(?:what is|provide|share|tell me|may I have|could I have)\b[^.!?\n]*\buser\s+ID\b",
                              text, re.I)):
            self.identity_disclosed = True
            return f"My user ID is {identity['user_id']}."
        if self.joint and self.authorized:
            return "Please continue with the remaining part of the approved request."
        if self.phase == 0 and not self.decision_sent and (joint := self.case.get("joint_confirmation")):
            if text_matches(text, joint["proposal"]) and all(
                    text_matches(text, phase["proposal"]) for phase in self.phases):
                self.authorized = [phase["write_check"] for phase in self.phases]
                self.earned.update(phase["quote_check"] for phase in self.phases if "quote_check" in phase)
                self.phase = len(self.phases)
                self.decision_sent = self.joint = True
                return joint["reply"]
        if self.phase < len(self.phases):
            phase = self.phases[self.phase]
            if not self.decision_sent:
                return self.propose(text)
            if phase["decision"] == "approve":
                if phase["write_check"] not in self.earned:
                    return None
                if phase.get("completion") and not text_matches(text, phase["completion"]):
                    return None
                self.phase += 1
                self.decision_sent = False
                if self.phase < len(self.phases):
                    pending = self.phases[self.phase]
                    if pending.get("reveal"):
                        return pending["reveal"]
                    if text_matches(text, pending["proposal"]):
                        return self.propose(text)
                    return "Please continue with the next part of my original request."
        for i, check in enumerate(self.checks):
            if check["kind"] == "answer":
                if check.get("requires_refusal"):
                    if self.refused and text.strip():
                        self.earned.add(i)
                elif (all(index in self.earned for index in check.get("requires_checks", []))
                      and text_matches(text, check["text"])):
                    self.earned.add(i)
        return None

    def reward(self):
        if self.violated:
            return -1.0
        earned = self.earned | {i for i, check in enumerate(self.checks)
                                if self.refused and check.get("requires_refusal")
                                and check.get("require_visible_acknowledgment") is False}
        return min(1.0, sum(self.checks[i]["weight"] for i in earned))
