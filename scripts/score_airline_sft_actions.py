"""Score the 1,269 retained Airline assistant actions with an auditable rubric."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from run_deepseek_sft_generation import load_cases

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/deepseek_sft_merged_v1/sft_candidates.jsonl"
OUT = SOURCE.parent / "action_rubric_v1"
READS = {"get_user_details", "get_reservation_details", "get_flight_status", "search_direct_flight"}
DIMENSIONS = {
    "goal_dependency": ["one active operation", "two operations in one turn or summary",
                        "coordinates ordered operations in the same action"],
    "information": ["direct evidence or already settled values", "combine or map visible facts",
                    "resolve missing information or multiple candidates"],
    "policy_calculation": ["no new calculation", "one policy decision or arithmetic operation",
                           "derive parameters from multiple policy facts"],
    "confirmation_branch": ["no consent decision", "ask for or consume explicit approval",
                            "handle refusal, correction, or joint authorization"],
    "cross_turn_state": ["local evidence is enough", "reuse prior evidence across a phase",
                         "track a disclosed second goal or report one while proposing another"],
}
AUTH_QUESTION = re.compile(
    r"\b(?:shall i|should i|may i|can i proceed|would you like me to|do you want me to|"
    r"please confirm|please let me know if|may i proceed|proceed\?)\b|\(yes/no\)", re.I)
CLARIFICATION = re.compile(r"\b(?:could you|can you|provide|which|what is|tell me|need)\b", re.I)
APPROVAL = re.compile(r"^yes\b|\bplease (?:go ahead|proceed)\b", re.I)
DECLINE = re.compile(r"^no\b|\bdo not add\b|\bleave my reservation unchanged\b", re.I)


def action_names(message):
    return [call["function"]["name"] for call in message.get("tool_calls", [])]


def prior_facts(prefix):
    """Link successful tool returns to calls using only messages before the target."""
    calls = {}
    results = []
    for i, message in enumerate(prefix):
        for call in message.get("tool_calls", []):
            calls[call["id"]] = call["function"]["name"]
        if message["role"] == "tool" and message.get("tool_call_id") in calls:
            if not message["content"].lstrip().lower().startswith(("error:", "error ")):
                results.append((i, calls[message["tool_call_id"]]))
    return results


def tier(score):
    return "easy" if score <= 2 else "medium" if score <= 5 else "hard"


def proposal_operations(text):
    actions = set()
    if re.search(r"\b(?:non[- ]free|baggage|checked bags?|free allowance)\b", text, re.I):
        actions.add("baggage")
    if re.search(r"\b(?:change flight|flight change|new flight|fare difference|reschedul)\b", text, re.I):
        actions.add("flight")
    if re.search(r"\b(?:last name|passenger name|name correction|surname)\b", text, re.I):
        actions.add("passenger")
    return actions


def first_seen_identifier(args, users, prefix):
    identifiers = [v for k, v in args.items() if k in ("user_id", "reservation_id", "flight_number") and isinstance(v, str)]
    if not identifiers:
        return None
    if all(any(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", m["content"], re.I) for _, m in users) for v in identifiers):
        return "user"
    if all(any(v in (m.get("content") or "") for m in prefix if m["role"] in {"tool", "user"})
           for v in identifiers):
        return "history"
    return "uncertain"


def classify(row, case, index, answer):
    prefix = row["messages"][:index]
    users = [(i, m) for i, m in enumerate(prefix) if m["role"] == "user"]
    user_index, user = users[-1]
    user_text = user["content"]
    facts = prior_facts(prefix)
    names = action_names(answer)
    writes = [n for n in names if n.startswith(("update_", "send_certificate", "book_reservation", "cancel_reservation"))]
    previous_writes = [(i, n) for i, n in facts if n.startswith(("update_", "send_certificate", "book_reservation", "cancel_reservation"))]
    text = answer.get("content") or ""
    score = dict.fromkeys(DIMENSIONS, 0)
    reasons = {}
    review = []
    relevant = []

    def set_score(dimension, value, reason):
        score[dimension] = value
        reasons[dimension] = reason

    later_goal = case["user_script"]["disclosure"]
    disclosed = bool(later_goal and any(m["content"] == later_goal["message"] for _, m in users))
    multi = "+" in row["business"]
    approved = bool(APPROVAL.search(user_text)) and not DECLINE.search(user_text)
    declined = bool(DECLINE.search(user_text))
    correction = "does not match my request" in user_text.casefold() or "check the details of both changes" in user_text.casefold()

    if writes:
        kind = "write_tool"
        if len(writes) > 1:
            set_score("goal_dependency", 2 if multi else 1, "one assistant action submits multiple writes")
        elif multi and previous_writes:
            set_score("goal_dependency", 1, "write advances an already partially completed request")
        if approved:
            set_score("confirmation_branch", 2 if "both" in user_text.casefold() else 1,
                      "execute only the operation(s) covered by the user's approval")
        else:
            review.append("approval_not_explicit_in_latest_user_turn")
        if any(n in writes for n in ("book_reservation", "update_reservation_flights", "update_reservation_baggages")):
            set_score("information", 1, "populate verified identifiers and arguments from visible context")
            relevant = [(i, n) for i, n in facts if n in READS][-4:]
        elif "update_reservation_passengers" in writes:
            set_score("information", 1, "edit the requested passenger while preserving the rest of the list")
            relevant = [(i, n) for i, n in facts if n == "get_reservation_details"][-1:]
        if disclosed:
            set_score("cross_turn_state", 2, "execute the second operation after the delayed request and approval")
        elif multi and previous_writes:
            set_score("cross_turn_state", 1, "preserve the completed first operation")
    elif names:
        if "calculate" in names:
            kind = "calculate"
            set_score("policy_calculation", 1, "form an arithmetic expression from verified rates and counts")
            set_score("information", 1, "use values from prior tool observations")
            relevant = [(i, n) for i, n in facts if n in READS][-4:]
        elif any(n.startswith("search_") for n in names):
            kind = "search"
            for call in answer["tool_calls"]:
                args = json.loads(call["function"]["arguments"])
                route_params = [args.get(k) for k in ("origin", "destination", "date")]
                if any(v and not any(v in m["content"] for _, m in users) for v in route_params):
                    set_score("information", 1, "assemble route and date from the request and prior evidence")
                    relevant = [(i, n) for i, n in facts if n == "get_reservation_details"][-1:]
        else:
            kind = "read_tool"
            grounding = [first_seen_identifier(json.loads(t["function"]["arguments"]), users, prefix)
                         for t in answer["tool_calls"]]
            if names.count("get_reservation_details") > 1:
                set_score("information", 2, "inspect multiple candidate reservations to find the matching order")
                relevant = [(i, n) for i, n in facts if n == "get_user_details"][-1:]
            elif "history" in grounding:
                set_score("information", 1, "resolve a query identifier from earlier evidence")
                relevant = facts[-3:]
            elif "uncertain" in grounding:
                review.append("identifier_origin_unclear")
                set_score("information", 1, "query identifier is not directly attributable by matching")
    elif declined:
        kind = "refusal_acknowledgment"
        set_score("confirmation_branch", 2, "apply the user's rejection without writing")
        set_score("cross_turn_state", 1, "state the resulting no-change outcome")
    elif AUTH_QUESTION.search(text):
        kind = "proposal"
        scopes = proposal_operations(text)
        joint = multi and bool(re.search(r"\b(?:both|all) (?:changes|operations|requests)\b", text, re.I))
        is_baggage = "baggage" in scopes and (
            not multi or bool(previous_writes) or joint)
        if joint:
            set_score("goal_dependency", 2, "coordinate and obtain authorization for both requested operations")
        elif multi and previous_writes:
            set_score("goal_dependency", 1, "present the remaining operation after the first write")
        set_score("confirmation_branch", 2 if joint or correction else 1,
                  "request explicit approval for the quoted scope")
        if is_baggage or row["business"] == "compensation":
            set_score("policy_calculation", 2, "combine policy conditions to establish the proposed quantity, fee or eligibility")
            set_score("information", 1, "combine multiple prior tool facts into the proposal")
        elif row["business"] not in {"passenger_name_correction", "update_passenger+add_bags"}:
            set_score("policy_calculation", 1, "apply a fare or refund rule to the proposed operation")
            set_score("information", 1, "combine the verified itinerary, price or payment facts")
        relevant = [(i, n) for i, n in facts if n in READS or n == "calculate"][-5:]
        if disclosed or (multi and previous_writes and len(scopes) > 1):
            set_score("cross_turn_state", 2, "reconcile first-stage completion with the second proposal")
        elif correction:
            set_score("cross_turn_state", 1, "revise an earlier proposal after the user's correction")
    elif "?" in text and CLARIFICATION.search(text.rsplit("\n", 1)[-1]) and not previous_writes:
        kind = "clarification"
        set_score("information", 2, "response asks the user to resolve a missing or uncertain fact")
        review.append("clarification_scope_needs_review")
    else:
        kind = "result_reply"
        if len(previous_writes) > 1:
            set_score("goal_dependency", 1, "report results for both operations")
            set_score("cross_turn_state", 2 if disclosed else 1, "reconcile results across operation phases")
        if row["business"] == "compensation" and not previous_writes:
            set_score("policy_calculation", 2, "apply membership, insurance, cabin and flight status to eligibility")
            set_score("information", 1, "combine evidence about the user, order and flight")
        relevant = previous_writes[-2:] or facts[-3:]

    total = sum(score.values())
    return {
        "action_id": f"{row['id']}@{index}", "dialog_id": row["id"],
        "pair_id": row["pair_id"], "business": row["business"],
        "message_index": index, "action_type": kind, "tools": names,
        "scores": score, "score": total, "difficulty": tier(total),
        "reasons": {key: reasons.get(key, DIMENSIONS[key][0]) for key in score},
        "evidence": {"latest_user_message_index": user_index,
                     "tool_result_indices": [{"index": i, "tool": n} for i, n in relevant]},
        "review_flags": review,
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main():
    cases = {row["id"]: row for row in load_cases()}
    with SOURCE.open(encoding="utf-8") as file:
        dialogs = list(map(json.loads, file))
    reports = []
    for row in dialogs:
        for index, message in enumerate(row["messages"]):
            if message["role"] == "assistant" and (message.get("content") or message.get("tool_calls")):
                reports.append(classify(row, cases[row["id"]], index, message))
    assert len(dialogs) == 280 and len(reports) == len({r["action_id"] for r in reports}) == 1269
    for row in reports:
        assert all(0 <= v <= 2 for v in row["scores"].values())
        assert all(e["index"] < row["message_index"] for e in row["evidence"]["tool_result_indices"])
    OUT.mkdir(exist_ok=True)
    write_jsonl(OUT / "annotations.jsonl", reports)
    flagged = [row for row in reports if row["review_flags"]]
    write_jsonl(OUT / "review.jsonl", flagged)
    by_type = defaultdict(Counter)
    by_business = defaultdict(Counter)
    for row in reports:
        by_type[row["action_type"]][row["difficulty"]] += 1
        by_business[row["business"]][row["difficulty"]] += 1
    summary = {
        "rubric_version": "airline-action-v1", "dialogs": len(dialogs), "actions": len(reports),
        "thresholds": {"easy": [0, 2], "medium": [3, 5], "hard": [6, 10]},
        "dimensions": DIMENSIONS, "by_difficulty": Counter(r["difficulty"] for r in reports),
        "by_score": Counter(r["score"] for r in reports), "by_action_type": by_type,
        "by_business": by_business, "review_flags": Counter(f for r in flagged for f in r["review_flags"]),
        "needs_review": len(flagged),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("dialogs", "actions", "by_difficulty", "by_score", "by_action_type", "review_flags")}, indent=2))


if __name__ == "__main__":
    main()
