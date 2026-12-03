import argparse
from pathlib import Path
import torch
import yaml
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    LlamaForCausalLM,
)
import json
from experiment import generate_experiment_name, generate_experiment_directory, generate_run_name
import evaluate_finetune
import wandb

def calculate_continual_curves(
    matrix,
    task_index,
):
    current_row = matrix[task_index][
        : task_index + 1
    ]

    all_seen = (
        sum(current_row) / len(current_row)
    )

    current_task = current_row[-1]

    previous_tasks = None

    if task_index > 0:
        previous_values = current_row[:-1]
        previous_tasks = (
            sum(previous_values)
            / len(previous_values)
        )

    return {
        "all_seen": all_seen,
        "current_task": current_task,
        "previous_tasks": previous_tasks,
    }


def matrix_to_wandb_table(
    matrix,
    task_ids,
    task_index,
):
    active_task_ids = task_ids[
        : task_index + 1
    ]

    return wandb.Table(
        columns=[
            "after_task",
            *active_task_ids,
        ],
        data=[
            [
                active_task_ids[row_index],
                *matrix[row_index][
                    : task_index + 1
                ],
            ]
            for row_index in range(
                task_index + 1
            )
        ],
    )

class BiographyDataset(Dataset):
    def __init__(
        self,
        path,
        tokenizer,
        max_sequence_length,
    ):
        dataset = load_dataset(
            "json",
            data_files=path,
            split="train",
            keep_in_memory=True,
        )

        if len(dataset) == 0:
            raise ValueError(
                f"Biography dataset is empty: {path}"
            )

        self.examples = []

        for row in dataset:
            # Reserve one position for EOS.
            input_ids = tokenizer(
                row["text"],
                add_special_tokens=False,
                truncation=True,
                max_length=max_sequence_length - 1,
            )["input_ids"]

            input_ids.append(tokenizer.eos_token_id)

            self.examples.append({
                "input_ids": input_ids,
                "labels": input_ids.copy(),
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def evaluate_qa_checkpoint(
    accelerator,
    model,
    tokenizer,
    config,
    completed_step,
    evaluation_jobs=None,
    results_dir=None,
    metric_prefix=None,
    filename_prefix="",
):
    results_by_split = None
    metrics = None

    # default behavior: mixed-pretraining QA evaluation
    if evaluation_jobs is None:
        if config["pretrain_mode"] != "mixed":
            return None

        results_dir = (
            Path(config["checkpoint"]["directory"])
            / f"{config['name']}-step{completed_step:09d}"
        )

        evaluation_jobs = {
            "train": {
                "config": config,
                "split": "train",
            },
            "validation": {
                "config": config,
                "split": "validation",
            },
        }

    if accelerator.is_main_process:
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)

        model.eval()  # EVAL MODE

        # run evaluations
        results_by_split = {}

        with accelerator.autocast():
            for split, evaluation_job in evaluation_jobs.items():
                results_by_split[split] = (
                    evaluate_finetune.run_qa_eval(
                        accelerator.unwrap_model(model),
                        tokenizer,
                        evaluation_job["config"],
                        split=evaluation_job["split"],
                    )
                )

        # write results to json
        for split, results in results_by_split.items():
            result_path = (
                results_dir
                / f"{filename_prefix}{split}.json"
            )

            with result_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(results, file, indent=2)

            print(
                f"QA {split} accuracy "
                f"(step {completed_step}):"
            )
            print("======= overall")
            print(
                json.dumps(
                    results["em_acc_overall"],
                    indent=2,
                )
            )
            print("======= by language")
            print(
                json.dumps(
                    results[
                        "em_acc_by_question_language"
                    ],
                    indent=2,
                )
            )
            print("======= by transfer")
            print(
                json.dumps(
                    results["em_acc_by_transfer"],
                    indent=2,
                )
            )

        # assemble metrics for logging
        metrics = {}

        for split, results in results_by_split.items():
            if metric_prefix is None:
                split_metric_prefix = split
            else:
                split_metric_prefix = (
                    f"{metric_prefix}/{split}"
                )

            # overall accuracy
            for attribute, accuracy in (
                results["em_acc_overall"].items()
            ):
                if accuracy is None:
                    continue

                metric_name = (
                    f"{split_metric_prefix}"
                    f"/em_acc_overall/{attribute}"
                )
                metrics[metric_name] = accuracy

            # language-specific accuracy
            for lang, accuracies in results[
                "em_acc_by_question_language"
            ].items():
                for attribute, accuracy in accuracies.items():
                    if accuracy is None:
                        continue

                    metric_name = (
                        f"{split_metric_prefix}"
                        f"/em_acc_by_question_language"
                        f"/{lang}/{attribute}"
                    )
                    metrics[metric_name] = accuracy

            # native vs non-native question accuracy
            for group, accuracies in results[
                "em_acc_by_transfer"
            ].items():
                for attribute, accuracy in accuracies.items():
                    if accuracy is None:
                        continue

                    metric_name = (
                        f"{split_metric_prefix}"
                        f"/em_acc_by_transfer"
                        f"/{group}/{attribute}"
                    )
                    metrics[metric_name] = accuracy

        # return to training settings
        tokenizer.padding_side = "right"
        model.train()

    accelerator.wait_for_everyone()

    return results_by_split, metrics

def evaluate_sequential_qa(
    accelerator,
    model,
    tokenizer,
    config,
    task_id,
    task_index,
    global_step,
    experiment_dir,
):
    evaluation_config = config["evaluation"]

    introduced_task_ids = [
        f"T{task_number}"
        for task_number in range(
            1,
            task_index + 2,
        )
    ]

    evaluation_jobs = {}

    for cohort_id in introduced_task_ids:
        cohort_config = {
            **config,
            "evaluation": {
                **evaluation_config,
                "validation_path": (
                    config["sequential"]["qa_paths"][
                        cohort_id
                    ]
                ),
                "validation_data_percentage": 100,
            },
        }

        evaluation_jobs[cohort_id] = {
            "config": cohort_config,
            "split": "validation",
        }

    results_dir = (
        Path(experiment_dir)
        / "pretrain"
        / "sequential_qa"
        / f"after_{task_id}"
    )

    results, metrics = evaluate_qa_checkpoint(
        accelerator=accelerator,
        model=model,
        tokenizer=tokenizer,
        config=config,
        completed_step=global_step,
        evaluation_jobs=evaluation_jobs,
        results_dir=results_dir,
        metric_prefix=(
            f"sequential_qa/after_{task_id}"
        ),
    )

    return results, metrics

def extract_transfer_macro_accuracy(cohort_results, transfer_group):
    transfer_results = cohort_results[
        "em_acc_by_transfer"
    ]

    if transfer_group not in transfer_results:
        raise KeyError(
            f"Transfer group {transfer_group!r} "
            f"not found. Available groups: "
            f"{list(transfer_results)}"
        )

    group_results = transfer_results[
        transfer_group
    ]

    if "macro_average" not in group_results:
        raise KeyError(
            f"'macro_average' not found for "
            f"transfer group {transfer_group!r}. "
            f"Available metrics: "
            f"{list(group_results)}"
        )

    accuracy = group_results["macro_average"]

    if accuracy is None:
        raise ValueError(
            f"Macro-average accuracy is None for "
            f"transfer group {transfer_group!r}."
        )

    return float(accuracy)


def save_accuracy_matrices(
    output_path,
    config,
    task_ids,
    completed_task_id,
    native_matrix,
    cross_lingual_matrix,
):
    payload = {
        "data_condition": config["data_condition"],
        "learning_rate": config["optim"]["lr"],
        "num_tasks": len(task_ids),
        "persons_per_task": config["sequential"][
            "persons_per_task"
        ],
        "epochs_per_task": config["sequential"][
            "epochs_per_task"
        ],
        "optimizer_reset_per_task": True,
        "cell_metric": (
            "QA exact-match macro-average "
            "across attributes"
        ),
        "row_definition": (
            "Model state after completing task"
        ),
        "column_definition": (
            "QA cohort introduced at task"
        ),
        "future_cell_value": None,
        "completed_through": completed_task_id,
        "rows": task_ids,
        "columns": task_ids,
        "native_matrix": native_matrix,
        "cross_lingual_matrix": (
            cross_lingual_matrix
        ),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(payload, file, indent=2)

    temporary_path.replace(output_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--init-from-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    

    # load experiment config
    with open(args.config, encoding="utf-8") as file:
        experiment_config = yaml.safe_load(file)

    # stage specific config + common settings
    stage = "pretrain"
    config_stage = "pretrain"

    
    config = {
        **experiment_config[config_stage],
        "sequential": experiment_config["sequential"],
        "data_condition": experiment_config["data_condition"],
        "seed": experiment_config["seed"],
        "logging": experiment_config["logging"],
        "tokenizer": experiment_config["tokenizer"],
        "attn_implementation": experiment_config[
            "attn_implementation"
        ],
    }

    if config["pretrain_mode"] != "bio_only":
        raise ValueError("Sequential CPT currently supports only pretrain_mode='bio_only'.")

    experiment_name = generate_experiment_name(experiment_config)
    config["name"] = experiment_name # set experiment name
    experiment_config["name"] = experiment_name # for documentation later


    # generate experiment-specific directories
    experiment_dir = generate_experiment_directory(experiment_config, stage)
    config["checkpoint"]["directory"] = str(experiment_dir / stage / "checkpoints")
    experiment_config[config_stage]["checkpoint"]["directory"] = config["checkpoint"]["directory"] # for documentation later


    print("Experiment:", config["name"])
    print("Experiment Directory:", experiment_dir)
    print("Seed:", config["seed"])
    print("Tokenizer:", config["tokenizer"])

    print("Training stage config:")
    print(json.dumps(config, indent=2))

    # get args
    gradient_accumulation_steps = config["optim"]["gradient_accumulation_steps"]
    num_tasks = config["sequential"]["num_tasks"]
    task_ids = [
        f"T{task_number}"
        for task_number in range(
            1,
            num_tasks + 1,
        )
    ]

    for task_id in task_ids:
        train_path = Path(
            config["sequential"]["train_paths"][task_id]
        )
        qa_path = Path(
            config["sequential"]["qa_paths"][task_id]
        )

        if not train_path.is_file():
            raise FileNotFoundError(
                f"Missing {task_id} training file: "
                f"{train_path}"
            )

        if not qa_path.is_file():
            raise FileNotFoundError(
                f"Missing {task_id} QA file: "
                f"{qa_path}"
            )

    epochs_per_task = config["sequential"][
        "epochs_per_task"
    ]

    native_matrix = [
        [None for _ in range(num_tasks)]
        for _ in range(num_tasks)
    ]

    cross_lingual_matrix = [
        [None for _ in range(num_tasks)]
        for _ in range(num_tasks)
    ]

    matrix_output_path = (
        Path(experiment_dir)
        / "pretrain"
        / "sequential_qa"
        / "accuracy_matrices.json"
    )


    # prepare accelerate which supports single and multi-gpu mode
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(
            dispatch_batches=False, # Set to False if using flashattention with accelerate
        ),
        log_with="wandb"
    )

    # make experiment dir and save config used for self-document
    if accelerator.is_main_process:
        experiment_dir.mkdir(parents=True, exist_ok=True)

        with (experiment_dir / "experiment_config.json").open("w", encoding="utf-8") as file:
            json.dump(experiment_config, file, indent=2)

    # setup wandb
    run_name = generate_run_name(experiment_config, stage)
    accelerator.init_trackers(
        project_name=config["logging"]["wandb"]["project"],
        config={
            **experiment_config,
            "stage": stage,
        },
        init_kwargs={
            "wandb": {
                "name": run_name, # for pretraining, wandb run name is same as group name since I only expect running pretraining once.
                "group": experiment_name,
                "dir": str(experiment_dir),
            }
        },
    )

    # set seed to ensure reproducibility
    set_seed(config["seed"])

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"], local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # data collator (correct padding for LM objective)
    biography_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    # instantiate model from checkpoint
    model = LlamaForCausalLM.from_pretrained(
        args.init_from_checkpoint,
        local_files_only=True,
        attn_implementation=config["attn_implementation"],
    )

    # instantiate optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["optim"]["lr"],
        weight_decay=config["optim"]["weight_decay"],
        eps=config["optim"]["eps"],
    )
   
    # make this pytorch objects accelerator compatible
    model, optimizer = accelerator.prepare(model, optimizer)

    global_step = 0

    for task_index, task_id in enumerate(task_ids):
        if task_index > 0:
            # reset Adam optimizer state between sequential tasks.
            optimizer.zero_grad(set_to_none=True)
            optimizer.optimizer.state.clear()
            
            # this should be 0 if there are no existing states
            assert len(optimizer.optimizer.state) == 0
        

        train_path = config["sequential"][
            "train_paths"
        ][task_id]

        # One dataset item is one biography.
        train_dataset = BiographyDataset(
            path=train_path,
            tokenizer=tokenizer,
            max_sequence_length=config["train"][
                "sequence_length"
            ],
        )

        # REMOVE THIS LATER
        expected_people = config["sequential"][
            "persons_per_task"
        ]
        expected_multiplicity = config[
            "sequential"
        ].get("multiplicity", 5)
        expected_documents = (
            expected_people
            * expected_multiplicity
        )
        if len(train_dataset) != expected_documents:
            raise ValueError(
                f"{task_id}: expected "
                f"{expected_documents} biography documents, "
                f"found {len(train_dataset)}."
            )



            
        # Deterministic task-specific shuffling.
        generator = torch.Generator()
        generator.manual_seed(
            config["seed"] + task_index
        )

        # Create the dataloader directly here in main().
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=config["train"]["batch_size"],
            shuffle=True,
            drop_last=False,
            collate_fn=biography_collator,
            num_workers=0,
            generator=generator,
        )

        train_dataloader = accelerator.prepare(
            train_dataloader
        )

        if accelerator.is_main_process:
            print(
                f"Starting {task_id}: "
                f"{len(train_dataset)} biographies, "
                f"{epochs_per_task} epoch(s)"
            )

        model.train()

        for epoch_index in range(epochs_per_task):
            epoch_examples_seen = 0
            epoch_loss_sum = 0.0
            epoch_batches = 0

            # Reiterating over the dataloader produces another
            # shuffled pass through the dataset.
            for batch in train_dataloader:
                epoch_examples_seen += (
                    batch["input_ids"].shape[0]
                )

                with accelerator.accumulate(model):
                    loss = model(**batch).loss

                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        grad_norm = (
                            accelerator.clip_grad_norm_(
                                model.parameters(),
                                max_norm=config["optim"][
                                    "clip_grad"
                                ],
                            )
                        )

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                epoch_loss_sum += (
                    loss.detach().float().item()
                )
                epoch_batches += 1

                if accelerator.sync_gradients:
                    global_step += 1

                    training_log_step = (
                        global_step + task_index
                    )

                    accelerator.log(
                        {
                            "train/loss": (
                                loss.detach().float().item()
                            ),
                            "train/grad_norm": (
                                grad_norm.item()
                            ),
                            "train/task": task_index + 1,
                            "train/epoch": epoch_index + 1,
                            "train/optimizer_step": global_step,
                        },
                        step=training_log_step,
                    )

            mean_epoch_loss = (
                epoch_loss_sum / epoch_batches
            )

            if accelerator.is_main_process:
                print(
                    f"{task_id} | "
                    f"epoch {epoch_index + 1}/"
                    f"{epochs_per_task} | "
                    f"examples {epoch_examples_seen} | "
                    f"batches {epoch_batches} | "
                    f"mean loss {mean_epoch_loss:.4f}"
                )

        # QA evaluation
        task_qa_results, qa_metrics = (
            evaluate_sequential_qa(
                accelerator=accelerator,
                model=model,
                tokenizer=tokenizer,
                config=config,
                task_id=task_id,
                task_index=task_index,
                global_step=global_step,
                experiment_dir=experiment_dir,
            )
        )

        if accelerator.is_main_process:
            introduced_task_ids = task_ids[
                : task_index + 1
            ]

            if task_qa_results is None:
                raise RuntimeError(
                    "Main process did not receive "
                    "QA evaluation results."
                )

            missing_cohorts = (
                set(introduced_task_ids)
                - set(task_qa_results)
            )

            if missing_cohorts:
                raise RuntimeError(
                    f"Missing QA results for cohorts: "
                    f"{sorted(missing_cohorts)}"
                )

            for cohort_index, cohort_id in enumerate(
                introduced_task_ids
            ):
                cohort_results = (
                    task_qa_results[cohort_id]
                )

                native_matrix[
                    task_index
                ][cohort_index] = (
                    extract_transfer_macro_accuracy(
                        cohort_results,
                        transfer_group="native",
                    )
                )

                cross_lingual_matrix[
                    task_index
                ][cohort_index] = (
                    extract_transfer_macro_accuracy(
                        cohort_results,
                        transfer_group="non_native",
                    )
                )

            save_accuracy_matrices(
                output_path=matrix_output_path,
                config=config,
                task_ids=task_ids,
                completed_task_id=task_id,
                native_matrix=native_matrix,
                cross_lingual_matrix=cross_lingual_matrix,
            )

            native_curves = (
                calculate_continual_curves(
                    native_matrix,
                    task_index,
                )
            )

            cross_lingual_curves = (
                calculate_continual_curves(
                    cross_lingual_matrix,
                    task_index,
                )
            )

            # Assemble metrics for logging.
            metrics = {
                "sequential/task_index": (
                    task_index + 1
                ),

                # All-seen accuracy: overall CL performance.
                "sequential/native/all_seen": (
                    native_curves["all_seen"]
                ),
                "sequential/cross_lingual/all_seen": (
                    cross_lingual_curves[
                        "all_seen"
                    ]
                ),

                # Current-task accuracy: plasticity.
                "sequential/native/current_task": (
                    native_curves["current_task"]
                ),
                "sequential/cross_lingual/current_task": (
                    cross_lingual_curves[
                        "current_task"
                    ]
                ),

                # Evolving accuracy matrices.
                "sequential/native_accuracy_matrix": (
                    matrix_to_wandb_table(
                        native_matrix,
                        task_ids,
                        task_index
                    )
                ),
                "sequential/cross_lingual_accuracy_matrix": (
                    matrix_to_wandb_table(
                        cross_lingual_matrix,
                        task_ids,
                        task_index
                    )
                ),
            }

            # Previous-task accuracy is undefined at T1.
            if task_index > 0:
                metrics[
                    "sequential/native/previous_tasks"
                ] = native_curves[
                    "previous_tasks"
                ]

                metrics[
                    "sequential/cross_lingual/"
                    "previous_tasks"
                ] = cross_lingual_curves[
                    "previous_tasks"
                ]

            # Log to W&B through Accelerate,
            # consistent with pretrain.py.
            evaluation_log_step = (
                global_step + task_index + 1
            )

            accelerator.log(
                metrics,
                step=evaluation_log_step,
            )

            print(
                f"Updated accuracy matrices "
                f"through {task_id}: "
                f"{matrix_output_path}"
            )

    # save matrix
    if accelerator.is_main_process:
        completion_path = (
            Path(experiment_dir)
            / "pretrain"
            / "sequential_qa"
            / "completed.json"
        )

        with completion_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                {
                    "status": "completed",
                    "completed_through": task_ids[-1],
                    "num_tasks": num_tasks,
                    "data_condition": config[
                        "data_condition"
                    ],
                    "learning_rate": config[
                        "optim"
                    ]["lr"],
                },
                file,
                indent=2,
            )

    # explicitly close experiment trackers (wandb)
    accelerator.end_training()



if __name__ == "__main__":
    main()