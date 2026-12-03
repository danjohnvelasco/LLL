import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--biography_file", type=Path)
    parser.add_argument("--qa_file", type=Path)
    args = parser.parse_args()

    qa_rows = read_jsonl(args.qa_file)

    for task_number in range(1, 11):
        biography_path = args.biography_file.with_name(
            f"{args.biography_file.stem}"
            f"_T{task_number}.jsonl"
        )

        biography_rows = read_jsonl(
            biography_path
        )

        person_ids = {
            row["person_id"]
            for row in biography_rows
        }

        task_qa_rows = [
            row
            for row in qa_rows
            if row["id"] in person_ids
        ]

        output_path = args.qa_file.with_name(
            f"{args.qa_file.stem}"
            f"_T{task_number}.jsonl"
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            for row in task_qa_rows:
                file.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        print(
            f"Saved {output_path}: "
            f"{len(task_qa_rows)} QA rows"
        )


if __name__ == "__main__":
    main()