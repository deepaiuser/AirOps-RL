"""Prepare a group-isolated, two-stage curriculum from the scored Airline actions."""
import hashlib
import json
import random
from collections import Counter, defaultdict

from score_airline_sft_actions import SOURCE, OUT as RUBRIC

OUT = SOURCE.parent / "curriculum_v1"
SEED = 20261121


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return list(map(json.loads, file))


def rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).digest()


def validation_groups(dialogs):
    by_business = defaultdict(set)
    order_group = {}
    for row in dialogs:
        group = row["pair_id"]
        by_business[row["business"]].add(group)
        order = row["anchor_reservation"]
        assert order_group.setdefault(order, group) == group
    return {group for groups in by_business.values()
            for group in sorted(groups, key=rank)[:max(1, round(len(groups) * 0.1))]}


def select(rows, count, phase, seen, priorities):
    """Reserve quota per action type, then fill with unused examples first."""
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["action_type"]].append(row)

    def preference(row):
        key = row["action_id"]
        return key in seen, rank(f"{phase}:{key}")

    chosen = []
    for action_type, quota in priorities.items():
        chosen.extend(sorted(by_type[action_type], key=preference)[:quota])
    assert len(chosen) <= count <= len(rows)
    chosen_ids = {r["action_id"] for r in chosen}
    remaining = [r for r in rows if r["action_id"] not in chosen_ids]
    return chosen + sorted(remaining, key=preference)[:count - len(chosen)]


def encode_action(annotation, dialog):
    index = annotation["message_index"]
    history = dialog["messages"][:index]
    action = dialog["messages"][index]
    assert action["role"] == "assistant"
    return {
        "action_id": annotation["action_id"], "dialog_id": dialog["id"], "pair_id": dialog["pair_id"],
        "business": dialog["business"], "anchor_reservation": dialog["anchor_reservation"],
        "difficulty": annotation["difficulty"], "difficulty_score": annotation["score"],
        "action_type": annotation["action_type"], "review_flags": annotation["review_flags"],
        "prompt": history, "completion": [action], "source_trace": dialog["source_trace"],
    }


def save_rows(name, rows, dialogs):
    path = OUT / name
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(encode_action(row, dialogs[row["dialog_id"]]), ensure_ascii=False) + "\n")
    temp.replace(path)


def stats(rows):
    return {"actions": len(rows), "dialogues": len({r["dialog_id"] for r in rows}),
            "groups": len({r["pair_id"] for r in rows}),
            "by_difficulty": Counter(r["difficulty"] for r in rows),
            "by_action_type": Counter(r["action_type"] for r in rows)}


def main():
    dialogs = {r["id"]: r for r in read_jsonl(SOURCE)}
    annotations = read_jsonl(RUBRIC / "annotations.jsonl")
    assert len(dialogs) == 280 and len(annotations) == 1269
    dev_groups = validation_groups(dialogs.values())
    validation = [r for r in annotations if r["pair_id"] in dev_groups]
    training = defaultdict(list)
    held_for_review = []
    for row in annotations:
        if row["pair_id"] in dev_groups:
            continue
        if row["review_flags"]:
            held_for_review.append(row)
            continue
        training[row["difficulty"]].append(row)

    stage1 = select(training["easy"], 560, 1, set(), {"write_tool": 165, "calculate": 16})
    stage1 += select(training["medium"], 240, 1, set(),
                     {"write_tool": 35, "refusal_acknowledgment": 22})
    stage1_ids = {r["action_id"] for r in stage1}
    hard = len(training["hard"])
    stage2 = select(training["easy"], 5 * hard, 2, stage1_ids, {"write_tool": 65, "calculate": 8})
    stage2 += select(training["medium"], 4 * hard, 2, stage1_ids,
                     {"write_tool": 25, "refusal_acknowledgment": 15})
    stage2 += training["hard"]
    random.Random(SEED).shuffle(stage1)
    random.Random(SEED + 1).shuffle(stage2)
    stage2_ids = {r["action_id"] for r in stage2}
    assert len(stage1_ids) == len(stage1) and len(stage2_ids) == len(stage2)
    assert not ({r["pair_id"] for r in stage1 + stage2} & dev_groups)
    assert not ({dialogs[r["dialog_id"]]["anchor_reservation"] for r in stage1 + stage2}
                & {dialogs[r["dialog_id"]]["anchor_reservation"] for r in validation})
    OUT.mkdir(parents=True, exist_ok=True)
    save_rows("stage1_train.jsonl", stage1, dialogs)
    save_rows("stage2_train.jsonl", stage2, dialogs)
    save_rows("validation.jsonl", validation, dialogs)
    train_actions = {r["action_id"] for rows in training.values() for r in rows}
    unused = train_actions - stage1_ids - stage2_ids
    report = {
        "seed": SEED, "source_dialogues": len(dialogs), "source_actions": len(annotations),
        "stage1": stats(stage1), "stage2": stats(stage2), "validation": stats(validation),
        "validation_pair_ids": sorted(dev_groups), "stage_overlap_actions": len(stage1_ids & stage2_ids),
        "unique_train_actions_used": len(stage1_ids | stage2_ids),
        "eligible_train_actions": len(train_actions),
        "unused_training_action_ids": sorted(unused),
        "held_for_review_action_ids": [r["action_id"] for r in held_for_review],
        "loss_target": "completion_only", "tool_schema": "supply the official Airline tools when rendering",
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("stage1", "stage2", "validation", "stage_overlap_actions",
                                           "unique_train_actions_used", "eligible_train_actions",
                                           "held_for_review_action_ids")}, indent=2))


if __name__ == "__main__":
    main()
