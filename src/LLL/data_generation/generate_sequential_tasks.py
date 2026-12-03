import argparse
import random
from pathlib import Path

import pandas as pd

SEED = 2026
NUM_TASKS = 10
N_PEOPLE_PER_LANGUAGE = 50

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=Path)
    args = parser.parse_args()

    rng = random.Random(SEED)

    df = pd.read_json(args.input_file, lines=True)

    # Create one row per person for balanced sampling.
    people = df[
        ["person_id", "native_language"]
    ].drop_duplicates()

    en_persons = people.loc[
        people["native_language"] == "en",
        "person_id",
    ].tolist()

    tl_persons = people.loc[
        people["native_language"] == "tl",
        "person_id",
    ].tolist()

    rng.shuffle(en_persons)
    rng.shuffle(tl_persons)

    # create tasks, split by people and language
    for task_number in range(1, NUM_TASKS + 1):
        start = (task_number - 1) * N_PEOPLE_PER_LANGUAGE
        end = start + N_PEOPLE_PER_LANGUAGE

        task_person_ids = (
            en_persons[start:end]
            + tl_persons[start:end]
        )

        rng.shuffle(task_person_ids)

        task_df = df[
            df["person_id"].isin(task_person_ids)
        ].copy()

        output_path = f"{args.input_file.stem}_T{task_number}.jsonl"

        task_df.to_json(
            output_path,
            orient="records",
            lines=True,
            force_ascii=False,
        )

        print(
            f"Saved {output_path}: "
            f"{task_df['person_id'].nunique()} people, "
            f"{len(task_df)} biographies"
        )


if __name__ == "__main__":
    main()