import json
from collections import Counter
from pathlib import Path

path = Path("/workspace/LLL/src/LLL/data_generation/new_biographies_multi5_permute_lang_en-tl_C1.jsonl")

rows = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

person_counts = Counter(
    row["person_id"]
    for row in rows
)

print("documents:", len(rows))
print("unique people:", len(person_counts))
print("documents per person:", dict(sorted(person_counts.items())))
print("missing text:", sum(not row.get("text") for row in rows))