import argparse
import copy
import subprocess
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Base sequential-pretraining config.",
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate configs without launching runs.",
    )
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    sweep = base_config.pop("sweep")

    output_dir = Path(
        "sweep_configs"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for condition_name, condition in (
        sweep["conditions"].items()
    ):
        for learning_rate in sweep[
            "learning_rates"
        ]:
            config = copy.deepcopy(base_config)

            config["data_condition"] = condition[
                "data_condition"
            ]

            config["pretrain"]["optim"]["lr"] = (
                learning_rate
            )

            learning_rate_name = (
                f"{learning_rate:.0e}"
            )

            config_path = (
                output_dir
                / (
                    f"{condition_name.lower()}"
                    f"_lr{learning_rate_name}.yaml"
                )
            )

            with config_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                yaml.safe_dump(
                    config,
                    file,
                    sort_keys=False,
                )

            print(f"Generated: {config_path}")

            if args.generate_only:
                continue

            checkpoint_path = condition[
                "init_from_checkpoint"
            ]

            command = [
                "accelerate",
                "launch",
                "--num_processes",
                "1",
                "sequential_pretrain.py",
                "--config",
                str(config_path),
                "--init-from-checkpoint",
                checkpoint_path,
            ]

            print(
                f"Running {condition_name}, "
                f"lr={learning_rate:.0e}"
            )
            print(" ".join(command))

            subprocess.run(
                command,
                check=True,
            )


if __name__ == "__main__":
    main()