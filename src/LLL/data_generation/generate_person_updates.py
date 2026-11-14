
import json
import random
from pathlib import Path
from tqdm import tqdm

from config import config
from generate_persons import FIELDS, generate_birthdate_yyyymmdd

# configuration
N_SAMPLES = config["N_UPDATE_PERSONS"]
LANGUAGES = config["languages"]
SPLITS = ["train", "test"]

FACTS = [
    "birthcity",
    "birthdate",
    "university",
    "major",
]

# SET SEED
random.seed(config["seed"])


def sample_different(options, original):
    candidates = [x for x in options if x != original]

    return random.choice(candidates)


def update_fact(person, fact):
    """Update person's fact in-place and return prev/new metadata."""
    fields = FIELDS[person["native_language"]]

    if fact == "birthcity":
        prev = person["birthcity"]
        new = sample_different(fields["city"], prev)
        person["birthcity"] = new

    elif fact == "birthdate":
        prev = (
            person["birthyear"],
            person["birthmonth"],
            person["birthday"],
        )

        while True:
            new = generate_birthdate_yyyymmdd()
            if new != prev:
                break

        person["birthyear"], person["birthmonth"], person["birthday"] = new

    elif fact in ("university", "major"):
        prev = person[fact]
        new = sample_different(fields[fact], prev)
        person[fact] = new

    elif fact == "company":
        prev = (
            person["company_name"],
            person["company_city"],
        )

        companies = [
            tuple(x.split("; ", 1))
            for x in fields["company"]
        ]

        # Ensure BOTH company name and city change
        candidates = [
            pair for pair in companies
            if pair[0] != prev[0] and pair[1] != prev[1]
        ]

        new = random.choice(candidates)

        person["company_name"], person["company_city"] = new

    return {"prev": prev, "new": new}


def generate_updated_person(person, n_changes, fact=None):
    """Generate updated person with change metadata."""
    updated = person.copy()
    updated["updates"] = {}

    if n_changes == 1:
        selected_facts = [fact]
    elif n_changes == 2:
        selected_facts = ["company"]
    else:
        raise ValueError(f"Unsupported n_changes: {n_changes}")

    for selected_fact in selected_facts:
        updated["updates"][selected_fact] = update_fact(
            updated, selected_fact
        )

    return updated


if __name__ == "__main__":
    with open("persons_all.jsonl", "r", encoding="utf-8") as f:
        persons = [json.loads(line) for line in f if line.strip()]

    # Equal sampling by split, language, and (for mode 1) fact
    n_per_group = N_SAMPLES // (len(SPLITS) * len(LANGUAGES))

    divisor = len(SPLITS) * len(LANGUAGES) * len(FACTS)
    if N_SAMPLES % divisor != 0:
        raise ValueError(f"N_SAMPLES must be a multiple of {divisor}.")


    # Sample the same persons for both update modes
    sampled_groups = {}

    for split in SPLITS:
        for lang in LANGUAGES:
            candidates = [
                p for p in persons
                if p["split"] == split
                and p["native_language"] == lang
            ]

            sampled_groups[(split, lang)] = random.sample(
                candidates, n_per_group
            )

    # Generate separate JSONL files for each update mode
    for n_changes in [1, 2]:
        output_path = f"persons_all_updated_{n_changes}.jsonl"

        with open(output_path, "w", encoding="utf-8") as f:
            for (split, lang), group in sampled_groups.items():

                if n_changes == 1:
                    # Equal frequency across the four facts
                    facts = FACTS * (len(group) // len(FACTS))
                    random.shuffle(facts)
                else:
                    facts = [None] * len(group) # placeholder just to make it compatible with generate_updated_person without changing anything per mode

                for person, fact in tqdm(zip(group, facts), total=len(group)):
                    updated = generate_updated_person(
                        person, n_changes, fact
                    )

                    f.write(json.dumps(updated, ensure_ascii=False) + "\n")

        print(f"Saved: {output_path}")
