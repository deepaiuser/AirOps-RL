"""Replay custom Airline answer keys in the official environment."""
import argparse
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache

from airline_agent import ROOT
from tau2_airline import Tau2Airline

OUT = ROOT / "data" / "airline_custom_eval_v1"


def load():
    with (OUT / "cases.jsonl").open(encoding="utf-8") as file:
        cases = list(map(json.loads, file))
    with (OUT / "oracles.jsonl").open(encoding="utf-8") as file:
        answers = {row["id"]: row for row in map(json.loads, file)}
    return cases, answers


def make_env(case, answer, load_snapshot=None):
    actions = [dict(action_id=f"{case['id']}_{i}", **action)
               for i, action in enumerate(answer["reference_actions"])]
    opening = case["opening"]
    return Tau2Airline({
        "id": case["id"], "db_path": case["db_path"],
        "user_scenario": {"instructions": {
            "domain": "airline", "reason_for_call": opening,
            "known_info": "", "task_instructions": opening}},
        "evaluation_criteria": {"actions": actions},
    }, load_snapshot=load_snapshot)


def replay(env, actions):
    for action in actions:
        result = env.call_official(action["name"], action["arguments"])
        if result.error:
            raise RuntimeError(f"{env.task.id}: {action['name']}: {result.content}")
    return env.score().reward


def scoped_snapshot(db, case, answer):
    """Keep the records touched by the scripted native calls and their dependencies."""
    rid = case["anchor_reservation"]
    anchor = db.reservations[rid]
    flight_numbers = {flight.flight_number for flight in anchor.flights}
    actions = answer["reference_actions"]
    if read := answer["read_check"]:
        actions = [*actions, read["action"]]
    for action in actions:
        args = action["arguments"]
        flight_numbers.update(flight["flight_number"] for flight in args.get("flights", []))
        if "flight_number" in args:
            flight_numbers.add(args["flight_number"])
    reservations = {key: db.reservations[key] for key in (rid, "HATHAT", "HATHAU", "HATHAV")
                    if key in db.reservations}
    return db.model_copy(update={
        "reservations": reservations,
        "users": {anchor.user_id: db.users[anchor.user_id]},
        "flights": {number: db.flights[number] for number in flight_numbers},
    })


def verify(full=False):
    from tau2.domains.airline.data_model import FlightDB

    cases, answers = load()
    assert len(cases) == len(answers) == 150
    assert {case["id"] for case in cases} == answers.keys()
    pairs = defaultdict(list)
    for case in cases:
        pairs[case["pair_id"]].append(case)
    assert len(pairs) == 75
    assert len({case["anchor_reservation"] for case in cases}) == 75
    assert Counter(case["group"] for case in cases) == dict(basic=60, combinations=30, focus=60)
    for variants in pairs.values():
        a, b = variants
        assert [a["variant"], b["variant"]] == ["a", "b"]
        for key in ("anchor_reservation", "db_path", "factor", "business"):
            assert a[key] == b[key]
        writes_a = answers[a["id"]]["reference_actions"]
        writes_b = answers[b["id"]]["reference_actions"]
        assert writes_a == writes_b or (a["family"] == "fee_consent" and writes_a and not writes_b)
        if a["family"] == "staged_disclosure":
            assert a["deferred_goal"] is None
            assert b["deferred_goal"]["message"] not in b["opening"]

    load_snapshot = lru_cache(maxsize=4)(FlightDB.load)
    report = Counter()
    for index, case in enumerate(cases, start=1):
        answer = answers[case["id"]]
        actions = answer["reference_actions"]
        def snapshot(path):
            db = load_snapshot(path)
            return db if full else scoped_snapshot(db, case, answer)

        env = make_env(case, answer, snapshot)
        if check := answer["read_check"]:
            action = check["action"]
            result = env.call_official(action["name"], action["arguments"])
            assert not result.error, (case["id"], result.content)
            value = json.loads(result.content)[check["field"]] if "field" in check else result.content
            assert value == check["expected"], (case["id"], value)
            report["lookup_verified"] += 1
            env.reset()
        assert replay(env, actions) == 1.0, case["id"]
        report["reference_pass"] += 1
        if actions:
            env.reset()
            assert replay(env, []) == 0.0, case["id"]
            report["empty_write_rejected"] += 1
        if len(actions) > 1:
            for i in range(len(actions)):
                env.reset()
                assert replay(env, actions[:i] + actions[i + 1:]) == 0.0, (case["id"], i)
                report["omitted_action_rejected"] += 1
        if answer["expected_outcome"] == "decision_refusal":
            env.reset()
            accepted = answers[case["id"][:-1] + "a"]["reference_actions"]
            assert replay(env, accepted) == 0.0, case["id"]
            report["refused_write_rejected"] += 1
        if index % 10 == 0:
            print(f"Verified {index}/{len(cases)} cases", flush=True)
    report = {"snapshot_scope": "full" if full else "reference_records", **report}
    filename = "verification_full.json" if full else "verification.json"
    (OUT / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Replay against complete snapshots.")
    args = parser.parse_args()
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LOGURU_LEVEL", "ERROR")
    verify(full=args.full)
