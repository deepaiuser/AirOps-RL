"""Local Airline rollout harness with a scripted smoke policy and an API policy."""

import argparse
import copy
import json
import os
import urllib.error
import urllib.request

from deepseek_airline_user import UserSimulatorError, request_turn
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/AReaL-tau2-data"
DB = DATA / "tau2_rl_database/tau2_airline_new_db_3.json"
SYSTEM = ("You are an airline support agent. Use tools to check reservations and flights. "
          "Ask the customer to confirm the proposed change before writing. "
          "Only report success after a successful tool result.")
TOOLS = {
    "get_reservation_details": ("Get the current reservation.", {"reservation_id": "string"}),
    "search_direct_flight": ("Find available nonstop flights.", {
        "origin": "string", "destination": "string", "date": "string"}),
    "update_reservation_flights": ("Replace the flight on a one-segment reservation.", {
        "reservation_id": "string", "flight_number": "string", "date": "string"}),
}
SCHEMA = [
    {"type": "function", "function": {"name": name, "description": description,
     "parameters": {"type": "object", "properties": {key: {"type": kind}
                    for key, kind in args.items()}, "required": list(args),
                    "additionalProperties": False}}}
    for name, (description, args) in TOOLS.items()
]


class AirlineSandbox:
    """Development backend for a single-segment change on a real data snapshot."""

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.reset()

    def reset(self):
        self.db = copy.deepcopy(self.snapshot)

    def get_reservation_details(self, reservation_id):
        return self.db["reservations"][reservation_id]

    def search_direct_flight(self, origin, destination, date):
        results = []
        for flight in self.db["flights"].values():
            if (flight["origin"], flight["destination"]) != (origin, destination):
                continue
            day = flight["dates"].get(date, {})
            if day.get("status") == "available":
                results.append({"flight_number": flight["flight_number"],
                                "date": date, "prices": day["prices"],
                                "available_seats": day["available_seats"]})
        return results

    def update_reservation_flights(self, reservation_id, flight_number, date):
        reservation = self.get_reservation_details(reservation_id)
        cabin = reservation["cabin"]
        if len(reservation["flights"]) != 1 or cabin == "basic_economy":
            raise ValueError("Only eligible single-segment reservations are supported.")
        flight = self.db["flights"][flight_number]
        if (flight["origin"], flight["destination"]) != (reservation["origin"], reservation["destination"]):
            raise ValueError("The route must stay the same.")
        day = flight["dates"][date]
        if day.get("status") != "available" or day["available_seats"][cabin] < len(reservation["passengers"]):
            raise ValueError("Flight or seats unavailable.")
        reservation["flights"] = [{"flight_number": flight_number, "date": date,
                                  "origin": flight["origin"], "destination": flight["destination"],
                                  "price": day["prices"][cabin]}]
        return reservation

    def call(self, name, raw_args):
        try:
            args = json.loads(raw_args)
            if name not in TOOLS or not isinstance(args, dict) or set(args) != set(TOOLS[name][1]):
                raise ValueError("Unknown tool or invalid arguments.")
            if not all(isinstance(value, str) for value in args.values()):
                raise ValueError("Tool arguments must be strings.")
            result = getattr(self, name)(**args)
            return {"ok": True, "result": copy.deepcopy(result)}
        except (KeyError, ValueError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}


def rollout(env, policy, user, score=None, max_turns=12, system=SYSTEM, on_dialogue=None,
            stop_after_reply=None):
    env.reset()
    messages = [{"role": "system", "content": system}]
    try:
        initial = user(messages)
    except UserSimulatorError as exc:
        return {"stop_reason": "user_simulator_error", "messages": messages,
                "policy_steps": [], "reward": None, "user_simulator_error": str(exc)}
    if not initial:
        raise ValueError("A rollout requires an opening user message.")
    messages.append({"role": "user", "content": initial})
    if on_dialogue is not None:
        on_dialogue("user", initial)
    updates = []
    stop = "turn_limit"
    transport_error = None
    for _ in range(max_turns):
        try:
            action, metadata = policy(messages)
        except urllib.error.HTTPError as exc:
            stop = "agent_api_error"
            transport_error = {"type": "HTTPError", "status": exc.code}
            break
        except (ConnectionError, TimeoutError, urllib.error.URLError) as exc:
            stop = "agent_api_error"
            transport_error = {"type": type(exc).__name__, "message": str(exc)}
            break
        updates.append(metadata)
        messages.append(action)
        if on_dialogue is not None and (action.get("content") or "").strip():
            on_dialogue("assistant", action["content"])
        calls = action.get("tool_calls") or []
        if calls:
            for call in calls:
                fn = call["function"]
                result = env.call(fn["name"], fn["arguments"])
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": result if isinstance(result, str)
                                 else json.dumps(result, ensure_ascii=False)})
        if stop_after_reply is not None and stop_after_reply(action.get("content") or ""):
            stop = "agent_handoff"
            break
        if not calls:
            if not (action.get("content") or "").strip():
                stop = "empty_model_response"
                break
            try:
                response = user(messages)
            except UserSimulatorError as exc:
                return {"stop_reason": "user_simulator_error", "messages": messages,
                        "policy_steps": updates, "reward": None, "user_simulator_error": str(exc)}
            if not response:
                stop = "user_done"
                break
            messages.append({"role": "user", "content": response})
            if on_dialogue is not None:
                on_dialogue("user", response)
    result = {"stop_reason": stop, "messages": messages, "policy_steps": updates,
              "reward": None if score is None or transport_error else score(env)}
    if transport_error:
        result["agent_api_error"] = transport_error
    return result


def smoke_policy():
    steps = iter([
        ("get_reservation_details", {"reservation_id": "HKEG34"}),
        ("search_direct_flight", {"origin": "DEN", "destination": "LAS", "date": "2024-05-26"}),
        "I found HAT229 on May 26. Should I change your reservation to that flight?",
        ("update_reservation_flights", {"reservation_id": "HKEG34",
                                        "flight_number": "HAT229", "date": "2024-05-26"}),
        ("get_reservation_details", {"reservation_id": "HKEG34"}),
        "Your reservation now shows HAT229 on May 26.",
    ])

    def policy(messages):
        step = next(steps)
        if isinstance(step, str):
            return {"role": "assistant", "content": step}, {}
        name, args = step
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{len(messages)}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]}, {}

    return policy


def api_policy(model, schema=SCHEMA):
    base = os.environ.get("AIRLINE_API_BASE", "http://127.0.0.1:8000/v1").rstrip("/")
    key = os.environ.get("AIRLINE_API_KEY")
    deepseek = base in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}
    if deepseek:
        key = key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("Set DEEPSEEK_API_KEY or AIRLINE_API_KEY for the DeepSeek Agent.")
    max_tokens = int(os.environ.get("AIRLINE_MAX_TOKENS", "1024"))
    thinking = os.environ.get("AIRLINE_ENABLE_THINKING")
    if thinking is not None and thinking not in {"0", "1"}:
        raise ValueError("AIRLINE_ENABLE_THINKING must be 0 or 1.")
    if deepseek and thinking == "1":
        raise ValueError("Set AIRLINE_ENABLE_THINKING=0 for this DeepSeek baseline.")

    def policy(messages):
        payload = {"model": model, "messages": messages, "tools": schema,
                   "temperature": 0.6 if thinking == "1" else 0.2, "max_tokens": max_tokens}
        if schema:
            payload["tool_choice"] = "auto"
        if deepseek:
            payload["thinking"] = {"type": "disabled"}
        elif thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": thinking == "1"}
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(base + "/chat/completions", body, headers)
        if deepseek:
            data = request_turn(request, timeout=120)
        else:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.load(response)
        choice = data["choices"][0]
        message = choice["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        return {k: message[k] for k in ("role", "content", "tool_calls") if k in message}, {
            "model": data.get("model", model), "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"), "reasoning_chars": len(reasoning),
            "tool_call_count": len(message.get("tool_calls") or []),
        }

    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Use an OpenAI-compatible endpoint instead of the smoke policy.")
    parser.add_argument("--trace", type=Path, default=ROOT / "outputs/airline_agent_trace.json")
    args = parser.parse_args()
    snapshot = json.loads(DB.read_bytes())
    env = AirlineSandbox(snapshot)
    if args.model:
        def user(messages):
            if messages[-1]["role"] == "assistant":
                print("Agent:", messages[-1].get("content"))
            return input("User (blank to end): ").strip()
        result = rollout(env, api_policy(args.model), user)
    else:
        def score(sandbox):
            flights = sandbox.get_reservation_details("HKEG34")["flights"]
            return int([(f["flight_number"], f["date"]) for f in flights] ==
                       [("HAT229", "2024-05-26")])

        runs = []
        for max_turns in (12, 3):
            replies = iter(["Please move reservation HKEG34 to May 26.", "Yes, please.", ""])
            runs.append(rollout(env, smoke_policy(), lambda _: next(replies), score, max_turns))
        actual = [(run["stop_reason"], run["reward"]) for run in runs]
        if actual != [("user_done", 1), ("turn_limit", 0)]:
            raise RuntimeError(f"Unexpected smoke results: {actual}")
        result = {"mode": "scripted_smoke", "runs": runs}
        print("Smoke passed: fresh snapshots, successful change reward=1, no write reward=0.")
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    args.trace.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.trace.resolve())


if __name__ == "__main__":
    main()
