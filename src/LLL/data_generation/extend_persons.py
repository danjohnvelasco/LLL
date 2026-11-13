# Given existing persons.jsonl, generate new unique persons
import json
from pathlib import Path
from tqdm import tqdm

from config import config
from generate_persons import generate_person, FULL_NAMES

# configuration
LANGUAGES = config["languages"]
N_NEW_PERSONS = config["N_NEW_PERSONS"]
PERSONS_PATH = "persons_all.jsonl"

# store all persons here
PERSONS = []

def load_existing_persons(path):
    """Load existing names, count persons, and find maximum ID."""
    max_id = 0
    n_existing = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            person = json.loads(line)

            full_name = (
                f"{person['first_name']} "
                f"{person['middle_name']} "
                f"{person['last_name']}"
            )

            FULL_NAMES.add(full_name)
            max_id = max(max_id, person["id"])
            n_existing += 1

    return n_existing, max_id


if __name__ == "__main__":
    if N_NEW_PERSONS % len(LANGUAGES) != 0:
        raise ValueError("New person count must divide evenly across languages.")

    # load existing persons and register their names
    n_existing, max_id = load_existing_persons(PERSONS_PATH)

    print(f"Existing persons: {n_existing}")
    print(f"Existing unique names: {len(FULL_NAMES)}")
    print(f"Generating {N_NEW_PERSONS} additional persons...")

    # generate person
    for i in tqdm(range(N_NEW_PERSONS)):
        language = LANGUAGES[i % len(LANGUAGES)] # cycle through language idx
        person = generate_person(language)
        person["id"] = max_id + i + 1
        PERSONS.append(person)

    
    # write list to file as jsonlines
    with open("new_persons.jsonl", "w", encoding="utf-8") as f:
        for p in PERSONS:
            f.write(json.dumps(p) + "\n")