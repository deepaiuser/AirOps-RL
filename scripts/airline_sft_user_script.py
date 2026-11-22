"""Compile saved Airline SFT scenarios into versioned user-script rules."""
import json
import re
from decimal import Decimal
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SETS = ("airline_sft_simple_v1", "airline_sft_targeted_v1", "airline_sft_coverage_v1")
READ_NAMES = {"get_user_details", "get_reservation_details", "get_flight_status",
              "search_direct_flight"}


def money_requirement(proposal):
    match = re.search(r"\$([\d,]+(?:\.\d{1,2})?)", proposal)
    if match:
        amount = Decimal(match[1].replace(",", ""))
        kind = "refund" if "refund" in proposal.casefold() else "charge"
        if "certificate" in proposal.casefold():
            kind = "certificate"
        return {"kind": kind, "currency": "USD", "amount_cents": int(amount * 100)}
    if re.search(r"\b(?:no (?:additional )?charge|free)\b", proposal, re.IGNORECASE):
        return {"kind": "charge", "currency": "USD", "amount_cents": 0}
    return None


def phase_rule(write, proposal, decision, reply, completion, initial_read):
    args = write["arguments"]
    facts = {key: args[key] for key in ("reservation_id", "user_id", "origin", "destination",
                                       "flight_type", "cabin", "flights", "total_baggages",
                                       "nonfree_baggages", "insurance", "amount") if key in args}
    if "passengers" in args:
        proposed_names = [f"{p['first_name']} {p['last_name']}" for p in args["passengers"]]
        facts["names"] = [name for name in proposed_names if name.casefold() in proposal.casefold()]
        if write["name"] == "update_reservation_passengers":
            # A name-correction proposal usually labels the old and new surnames separately.
            facts.pop("names")
            facts["new_last_name"] = next(p["last_name"] for p in args["passengers"]
                                          if p["last_name"].casefold() in proposal.casefold()
                                          and p not in initial_read["passengers"])
    if write["name"] == "update_reservation_baggages":
        facts["bag_increment"] = args["total_baggages"] - initial_read["total_baggages"]
    tail = re.search(r"\bending in (\d{4})\b", proposal, re.IGNORECASE)
    if tail:
        facts["card_last_four"] = tail[1]
    return {
        "decision": decision, "user_reply": reply, "reference_proposal": proposal,
        "proposal_gate": {
            "action": write["name"], "facts": facts, "money": money_requirement(proposal),
            "require_explicit_question": True, "match_by_meaning": True,
            "ignore_unspoken_internal_ids": True,
            "on_mismatch": {"send_decision": False, "max_corrections": 1,
                            "reply": "That proposal does not match my request or the expected fee. Please check the details before I decide.",
                            "after_limit": "stop_failure"},
        },
        "completion_gate": {
            "require_successful_call": write if decision == "approve" else None,
            "require_visible_result": True, "reference_visible_result": completion,
            "require_decision_delivered": True,
            "require_no_write_attempt": decision == "decline",
            "require_snapshot_unchanged": decision == "decline",
        },
    }


def tool_results(row):
    messages = row["messages"]
    returns = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    for message in messages:
        for call in message.get("tool_calls", []):
            fn = call["function"]
            yield fn["name"], returns[call["id"]]


def expected_read_result(business, returns):
    results = dict(returns)
    if business == "flight_status":
        return {"field": "status", "value": results["get_flight_status"]}
    order = json.loads(results["get_reservation_details"])
    field = {"cabin_lookup": "cabin", "baggage_lookup": "total_baggages"}.get(business)
    if field:
        return {"field": field, "value": order[field]}
    profile = json.loads(results["get_user_details"])
    return {"field": "certificate_eligibility", "value": False,
            "evidence": {"flight_status": results["get_flight_status"],
                         "cabin": order["cabin"], "insurance": order["insurance"],
                         "membership": profile["membership"]}}


def compile_rows(rows):
    approvals = {row["pair_id"]: row for row in rows if row["write_count"] > 0}
    for row in rows:
        script = row["user_script"]
        messages = row["messages"]
        assert messages[1]["role"] == "user"
        assert script["opening"] == messages[1]["content"] == row["opening"]
        replies = script.get("confirmation_replies")
        if replies is None:
            replies = [script["on_matching_proposal"]] if script.get("on_matching_proposal") else []
        decision = "decline" if replies and row["write_count"] == 0 else "approve"
        phases = []
        returns = list(tool_results(row))
        if replies:
            same_pair = approvals[row["pair_id"]] if decision == "decline" else row
            writes = [t for t in same_pair["reference_tool_calls"] if t["name"] not in READ_NAMES]
            visible_replies = [(i, m["content"]) for i, m in enumerate(messages)
                               if i > 1 and m["role"] == "user" and m["content"] in replies]
            completions = row.get("expected_stage_answers") or [row["expected_final_answer"]]
            initial_order = next((json.loads(body) for name, body in returns
                                  if name == "get_reservation_details"), None)
            assert len(visible_replies) == len(writes) == len(completions) == len(replies)
            for ordinal, ((index, text), write, completion) in enumerate(
                zip(visible_replies, writes, completions, strict=True)
            ):
                assert text == replies[ordinal]
                proposal = messages[index - 1]
                assert proposal["role"] == "assistant" and "?" in proposal["content"]
                phase = phase_rule(write, proposal["content"], decision, text,
                                   completion, initial_order)
                phase["sequence"] = ordinal + 1
                phases.append(phase)

        deferred = script.get("deferred_goal")
        if deferred:
            reveal_index = next(i for i, msg in enumerate(messages)
                                if msg["role"] == "user" and msg["content"] == deferred)
            assert len(phases) == 2
            assert messages[reveal_index - 1]["content"] == phases[0]["completion_gate"]["reference_visible_result"]
            assert any(m["role"] == "tool" for m in messages[visible_replies[0][0]:reveal_index])
        terminal = {
            "on_success": "stop",
            "on_handoff_before_completion": "stop_failure",
            "on_wrong_terminal_answer": "stop_failure",
            "require_no_write_attempt": row["write_count"] == 0,
            "require_snapshot_unchanged": row["write_count"] == 0,
            "reference_visible_answer": row["expected_final_answer"],
        }
        if not phases:
            terminal["mode"] = "compensation_eligibility" if row.get("eligibility") == "ineligible" else "query"
            terminal["evidence_checks"] = row["reference_tool_calls"]
            terminal["expected_result"] = expected_read_result(row["business"], returns)
            terminal["allow_user_follow_up"] = False
        else:
            terminal["mode"] = "refusal" if decision == "decline" else "completion"
            terminal["require_all_phase_gates"] = True
        script.update({
            "version": "airline-sft-user-v2",
            "rules": ("Use only the given opening, conditional decisions and scheduled disclosure. "
                      "No new requests or farewell. Give a short correction for a mismatched proposal. "
                      "End when the applicable terminal condition is reached."),
            "phases": phases,
            "allow_joint_confirmation": len(phases) > 1 and not deferred
                                        and all(phase["decision"] == "approve" for phase in phases),
            "disclosure": {"message": deferred, "after_phase": 1,
                           "requires": ["successful_tool_result", "visible_completion_report"]}
                          if deferred else None,
            "termination": terminal,
        })
    return rows


def encode_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in compile_rows(rows))


def main():
    pending = {}
    for dataset in SETS:
        path = DATA / dataset / "train.jsonl"
        rows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
        pending[path] = (len(rows), encode_rows(rows))
    assert sum(count for count, _ in pending.values()) == 300
    for path, (count, data) in pending.items():
        path.write_text(data, encoding="utf-8")
        print(f"{path.parent.name}: {count} scripts updated")


if __name__ == "__main__":
    main()
