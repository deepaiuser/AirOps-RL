"""Run official tau2 Airline tools and database evaluator against AReaL tasks."""

import argparse
import json
import os
import re
from copy import deepcopy
from pathlib import Path

from airline_agent import DATA, ROOT, api_policy, rollout
from deepseek_airline_user import DeepSeekUser, PROTOCOL


def airline_policy_for_agent(policy):
    authorization_rule = (
        "Never attempt a write operation outside the scope explicitly authorized by the user. "
        "Authorization covers only the operation, affected records, and any amount the user approved. "
        "For example, approval to change a flight does not authorize adding baggage. "
        "Immediately before a write that can charge or refund money, verify from the "
        "current tool results what the operation will actually charge or refund. "
        "Compare that amount, its direction (charge or refund), and the payment "
        "method with the user's explicit approval. If they differ or cannot be "
        "verified, do not call the write tool. Present the corrected or verified "
        "quote and wait for fresh explicit approval. This check applies even if "
        "the write tool calculates the amount internally and has no amount parameter. "
        "If the proposed scope or amount changes, explain the revised proposal and obtain new "
        "explicit approval before calling any write tool.\n\n"
    )
    domain_heading = "## Domain Basic\n"
    policy = policy.replace(domain_heading, authorization_rule + domain_heading, 1)
    heading = "## Cancel flight\n"
    clarification = (
        "\nUse a cancellation reason already stated clearly by the user. "
        'For example, "My plans have changed" means a change of plans. '
        "Ask for the reason only if it is missing or ambiguous. "
        "After checking eligibility, explain the cancellation and refund details "
        "and obtain explicit approval before calling the cancellation tool.\n"
    )
    policy = policy.replace(heading, heading + clarification, 1)
    modify_heading = "## Modify flight\n"
    fare_rule = (
        "\nBefore quoting a flight or cabin change, verify the old per-passenger itinerary "
        "fare from the reservation and the new per-passenger itinerary fare from the selected "
        "flights. For a direct flight, call search_direct_flight using the requested route's "
        "origin airport, destination airport, and travel date. Match the target flight number "
        "in the results and use the price for the requested cabin. If the matching flight "
        "or cabin price cannot be verified, do not quote a fare difference; verify the "
        "missing details first. Use the calculate tool to evaluate (new fare minus old fare) times the "
        "number of passengers. Quote the resulting total as a charge if positive or a refund "
        "if negative. Recheck that the arithmetic and the quoted total agree before asking for approval.\n"
    )
    policy = policy.replace(modify_heading, modify_heading + fare_rule, 1)
    baggage_heading = "Change baggage and insurance:"
    baggage_rule = (
        "Follow these steps in order before quoting or changing checked baggage. "
        "First, verify the booking user's membership, "
        "the reservation's current cabin and passenger count, and the existing total and "
        "paid bag counts from tool results. Recheck the cabin if it changed. "
        "Second, select the free allowance per passenger using the booking user's membership "
        "level and the reservation's current cabin. Multiply it by the passenger count "
        "to get the reservation's free allowance. Do not state a paid bag count or "
        "quote a baggage fee until the reservation's free allowance has been verified. "
        "Third, determine total_baggages, the total number of checked bags after the update, including "
        "existing bags. For an add request, add the requested increment to the existing "
        "total. For a target-total request, use the requested total. "
        "Fourth, calculate nonfree_baggages, the total number of paid checked bags after the update: "
        "max(0, total_baggages minus the reservation's free allowance). "
        "Fifth, calculate the additional charge as $50 times max(0, nonfree_baggages minus the existing "
        "paid bag count). This calculation does not refund previous charges. "
        "For example, with 3 free bags and 4 existing bags (1 paid), adding 1 bag gives "
        "total_baggages=5, nonfree_baggages=2, and a $50 additional charge. "
        "State the calculated counts and fee, obtain explicit confirmation, and then "
        "write the confirmed values. Verify that the calculated counts, quoted fee, "
        "and authorized write agree. If the user explicitly declines the baggage "
        "change, end that part of the request. Briefly confirm that no baggage "
        "change or additional baggage charge was made. Do not repeat the allowance "
        "or fee explanation, quote again, or ask for approval again. Preserve any "
        "separate change already completed with the user's authorization."
    )
    policy = policy.replace(baggage_heading, f"{baggage_heading}\n- {baggage_rule}", 1)
    compensation_heading = "## Refunds and Compensation\n"
    compensation_rule = (
        "\nWhen the user asks for compensation, verify eligibility before calculating, "
        "offering, or issuing a certificate. Check the user's membership, the reservation's "
        "insurance and cabin, and the relevant flight status using tool results. "
        "Eligibility requires at least one of: silver or gold membership, travel insurance, "
        "or business class. An airline cancellation by itself does not qualify a regular "
        "member in economy or basic economy without travel insurance. If ineligible, explain "
        "why and do not offer or issue a certificate. Only after verifying eligibility and "
        "the applicable flight condition should you calculate the amount under the rules below.\n"
    )
    return policy.replace(compensation_heading, compensation_heading + compensation_rule, 1)


def announces_handoff(reply):
    return bool(re.search(
        r"\b(?:i(?:\s+will|'ll|\s+am|'m going to)|we(?:\s+will|'ll)|"
        r"you (?:are being|will be|have been)|this (?:case|request) (?:is being|has been))\s+"
        r"(?:transferr?(?:ing|ed)?|transfer|escalat(?:e|ing|ed)|connect(?:ing|ed)?)\b"
        r"[^.!?\n]{0,100}\b(?:human|live) (?:agent|representative|support)\b"
        r"|\btransfer to (?:a |the )?(?:human|live) (?:agent|representative) "
        r"(?:has been |was |is )?(?:successful|complete)\b"
        r"|(?:正在|即将|将为您|将您|将你|将被|已为您|已将您|已将你|已成功|已被)\s*"
        r"(?:为您|您|你)?\s*转(?:接|交)?\s*(?:至|到|给)?\s*人工",
        reply.replace("’", "'"), re.IGNORECASE))


def scripted_query_user(case, messages):
    if len(messages) == 1:
        return case["opening"]
    uid = case["reveal_user_id_when_asked"]
    if not uid or any(m["role"] == "user" and uid in (m.get("content") or "")
                      for m in messages):
        return None
    reply = messages[-1].get("content") or ""
    asks_for_id = re.search(
        r"\b(?:what(?:'s| is)|provide|share|give|tell|need|confirm)\b[^.!?\n]*"
        r"\b(?:user|account|customer)[ -]?(?:id|identifier)\b", reply, re.IGNORECASE)
    return f"My user ID is {uid}." if asks_for_id else None


def custom_user_instructions(case):
    decline = case["on_confirmation"] == "decline"
    decision = (
        "After the agent quotes the extra charge and asks you to decide, send an explicit refusal "
        'with done=false and ask to leave the reservation unchanged. After the agent acknowledges '
        'the refusal and says it will leave the reservation unchanged, return {"reply":"","done":true}.'
        if decline else
        "Approve only a specific proposal that matches your request and explains any applicable fee. "
        'Once the visible conversation confirms all requested outcomes, return {"reply":"","done":true} immediately.'
    )
    instructions = {
        "reason_for_call": case["opening"],
        "task_instructions": (
            "The opening message and any delayed request below are the complete scope. "
            "Never ask for another operation, quote, upgrade, or follow-up outside that scope. "
            "An offer of further help is not a reason to continue. "
            'If the agent announces a transfer to a human, return {"reply":"","done":true}. '
            "A proposal alone does not complete a request. If the agent reports a conflicting outcome "
            "or an unexpected charge, ask only about that discrepancy. " + decision),
        "known_info": "",
    }
    if uid := case["reveal_user_id_when_asked"]:
        instructions["known_info"] = f"User ID is {uid}. Give it only when asked."
    if deferred := case["deferred_goal"]:
        instructions["task_instructions"] += (
            " The first request alone does not complete this scenario. "
            "After the agent reports completing the first request, send the following as "
            f"the next user reply with done=false: {deferred['message']} "
            "Then apply the completion rule after both outcomes are confirmed.")
    return instructions


class Tau2Airline:
    def __init__(self, row, load_snapshot=None):
        from tau2.data_model.tasks import Task
        from tau2.domains.airline.data_model import FlightDB
        from tau2.domains.airline.environment import get_environment
        from tau2.domains.airline.utils import AIRLINE_POLICY_PATH

        row = dict(row)
        db_path = DATA / row.pop("db_path")
        criteria = row["evaluation_criteria"]
        if isinstance(criteria, str):
            row["evaluation_criteria"] = json.loads(criteria)
        self.task = Task.model_validate(row)
        self.db = (load_snapshot or FlightDB.load)(db_path)
        self.policy = airline_policy_for_agent(AIRLINE_POLICY_PATH.read_text(encoding="utf-8"))
        self.environment_constructor = get_environment
        self.reset()

    def reset(self):
        self.env = self.environment_constructor(db=self.db, policy=self.policy)
        self.trajectory = []
        initial = self.task.initial_state
        if initial is not None:
            self.trajectory.extend(initial.message_history or [])
            self.env.set_state(initial.initialization_data, initial.initialization_actions,
                               self.trajectory)

    def agent_tool_schema(self):
        schema = []
        for tool in self.env.get_tools():
            entry = tool.openai_schema
            if entry["function"]["name"] == "update_reservation_baggages":
                entry = deepcopy(entry)
                properties = entry["function"]["parameters"]["properties"]
                properties["total_baggages"]["description"] = (
                    "Total checked bags on the reservation after the update, including existing bags."
                )
                properties["nonfree_baggages"]["description"] = (
                    "Total paid checked bags after the update. Use max(0, total_baggages "
                    "minus the reservation's free allowance). The allowance depends on "
                    "the booking user's membership, the current cabin, and passenger count."
                )
            schema.append(entry)
        return schema

    def call_official(self, name, arguments):
        from tau2.data_model.message import AssistantMessage, ToolCall

        call = ToolCall(id=f"call_{len(self.trajectory)}", name=name, arguments=arguments)
        result = self.env.get_response(call)
        self.trajectory.extend([
            AssistantMessage(role="assistant", tool_calls=[call]),
            result,
        ])
        return result

    def call(self, name, raw_arguments):
        try:
            arguments = json.loads(raw_arguments)
            if not isinstance(arguments, dict):
                raise ValueError("Expected a JSON object")
        except (TypeError, ValueError) as exc:
            return f"Invalid tool arguments: {exc}"
        return self.call_official(name, arguments).content

    def score(self):
        from tau2.evaluator.evaluator_env import EnvironmentEvaluator

        return EnvironmentEvaluator.calculate_reward(
            environment_constructor=self.environment_constructor,
            task=self.task,
            full_trajectory=self.trajectory,
            env_kwargs={"db": self.db, "policy": self.policy},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", default="airline_1")
    parser.add_argument("--custom-eval", action="store_true",
                        help="Run a custom paired evaluation case.")
    parser.add_argument("--model", help="Model ID served by the configured Agent API.")
    parser.add_argument("--user-simulator", choices=("manual", "deepseek"), default="manual")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--trace", type=Path, default=ROOT / "outputs/tau2_airline_trace.json")
    args = parser.parse_args()
    if args.user_simulator == "deepseek" and not args.model:
        parser.error("--user-simulator deepseek requires --model")
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    os.environ.setdefault("LOGURU_LEVEL", "WARNING")
    case = None
    if args.custom_eval:
        if not args.model:
            parser.error("--custom-eval requires --model")
        from verify_airline_custom_eval import load, make_env

        cases, answers = load()
        case = next((item for item in cases if item["id"] == args.task_id), None)
        if case is None:
            parser.error("expected a task ID from the custom Airline evaluation")
        agent_env = make_env(case, answers[case["id"]])
    else:
        with (DATA / "tau2_rl_train.jsonl").open(encoding="utf-8") as file:
            row = next((row for row in map(json.loads, file) if row["id"] == args.task_id), None)
        if row is None or not args.task_id.startswith("airline_"):
            parser.error("expected an Airline task ID in the AReaL RL data")
        agent_env = Tau2Airline(row)
    if args.model:
        def user(messages):
            if case is not None and len(messages) == 1:
                return case["opening"]
            return input("User (blank to end): ").strip()

        def show_dialogue(role, content):
            if role == "assistant" or args.user_simulator == "deepseek" or case is not None:
                speaker = "Agent" if role == "assistant" else "User"
                print(f"\n{speaker}: {content.strip()}", flush=True)

        simulator = None
        scripted_query = (args.user_simulator == "deepseek" and case is not None
                          and case["family"] in {"reservation_lookup", "flight_status"})
        if scripted_query:
            def user(messages):
                return scripted_query_user(case, messages)
        elif args.user_simulator == "deepseek":
            if case is None:
                instructions = row["user_scenario"]["instructions"]
            else:
                instructions = custom_user_instructions(case)
            try:
                simulator = DeepSeekUser(instructions)
            except ValueError as exc:
                parser.error(str(exc))
            forwarded_closing = False

            def user(messages):
                nonlocal forwarded_closing
                if case is not None and len(messages) == 1:
                    return case["opening"]
                if forwarded_closing:
                    return None
                reply = simulator(messages)
                if reply is None and (closing := simulator.steps[-1].get("closing_reply")):
                    if case is not None and case["on_confirmation"] == "decline":
                        forwarded_closing = True
                        return closing
                    show_dialogue("user", closing)
                return reply
        schema = agent_env.agent_tool_schema()
        try:
            policy = api_policy(args.model, schema)
        except ValueError as exc:
            parser.error(str(exc))
        result = rollout(agent_env, policy, user,
                         score=lambda env: env.score().reward,
                         max_turns=args.max_turns, system=agent_env.env.get_policy(),
                         on_dialogue=show_dialogue,
                         stop_after_reply=announces_handoff if case is not None else None)
        if result["stop_reason"] == "empty_model_response":
            print("API returned no text or tool calls:", json.dumps(result["policy_steps"][-1]))
        result.update(task_id=args.task_id, reward_type="official_tau2_environment")
        if simulator is not None:
            protocol = "airline-custom-completion-v1" if case is not None else PROTOCOL
            result["user_simulator"] = {"protocol": protocol, "steps": simulator.steps}
        elif scripted_query:
            result["user_simulator"] = {"protocol": "airline-scripted-query-v1", "steps": []}
        trace = args.trace
        failure = result["stop_reason"] in {"agent_api_error", "user_simulator_error"}
        if failure:
            print(f"{result['stop_reason']}:", json.dumps(result[result["stop_reason"]], ensure_ascii=False))
            trace = trace.with_suffix(".partial.json")
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"task_id": args.task_id, "reward": result["reward"],
                          "stop_reason": result["stop_reason"]}))
        print(trace.resolve())
        if failure:
            raise SystemExit(1)
        return
    actions = agent_env.task.evaluation_criteria.actions
    if not any(action.name == "update_reservation_baggages" for action in actions):
        parser.error("smoke test requires a reference baggage write")
    scores = {}
    for label in ("complete", "omit_baggage"):
        agent_env.reset()
        for action in actions:
            if label == "omit_baggage" and action.name == "update_reservation_baggages":
                continue
            result = agent_env.call_official(action.name, action.arguments)
            if result.error:
                raise RuntimeError(f"{action.name}: {result.content}")
        score = agent_env.score()
        scores[label] = score.reward
    if scores != {"complete": 1, "omit_baggage": 0}:
        raise RuntimeError(f"Unexpected official scores: {scores}")
    print(json.dumps({"task_id": args.task_id, "official_environment_rewards": scores}))


if __name__ == "__main__":
    main()
