import json
import random

records = [
    {"incident": "e1", "report": "The emergency exit is blocked.", "priority": "urgent"},
    {"incident": "e1", "report": "  THE emergency exit is blocked. ", "priority": "urgent"},
    {"incident": "e1", "report": "A box blocks the emergency exit.", "priority": "urgent"},
    {"incident": "e2", "report": "The office clock is slow.", "priority": "routine"},
    {"incident": "e3", "report": "Water is reaching an electrical outlet.", "priority": "urgent"},
    {"incident": "e4", "report": "A meeting-room chair squeaks.", "priority": "routine"},
]
groups, seen = {}, {}
for record in records:
    normalized = " ".join(record["report"].split()).casefold()
    priority = record["priority"]
    if not normalized or priority not in {"urgent", "routine"}:
        raise ValueError(f"Bad record: {record}")
    if normalized in seen:
        if seen[normalized] != priority:
            raise ValueError("Identical reports with conflicting labels need review.")
        continue
    seen[normalized] = priority
    groups.setdefault(record["incident"], []).append(record)

keys = sorted(groups)
random.Random(20).shuffle(keys)
validation = [record for incident in keys[:1] for record in groups[incident]]
training = [record for incident in keys[1:] for record in groups[incident]]
assert {r["incident"] for r in training}.isdisjoint(r["incident"] for r in validation)
for record in training:
    print(json.dumps(record))
