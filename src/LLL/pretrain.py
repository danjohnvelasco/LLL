import re
import argparse
from pathlib import Path
import random
import time
import torch
import yaml
from accelerate import Accelerator, DataLoaderConfiguration, skip_first_batches
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithFlattening,
    LlamaConfig,
    LlamaForCausalLM,
)
import json
from experiment import generate_experiment_name, generate_experiment_directory, generate_run_name
import math
import evaluate_finetune
import evaluate_pretrain


flatten = DataCollatorWithFlattening(return_flash_attn_kwargs=True) # this makes it possible to do sequence packing that is compatible with flash attention

class SequencePackedDataset(IterableDataset):
    """
    Sequence packing compatible for flashattention.
    Keep packing documents in a list until you accumulate tokens equal desired maximum sequence length.
    Any excess is truncated. So it is guaranteed that its combination is equal max seq len.
    Then we output a ragged list of size (varying_number_of_documents, varying_document_length).
    If it exhausted the dataset, reshuffle, then sample again.
    This is a workaround to interface with DataCollatorWithFlattening. Explained further in collate_packs.
    But we can use DataCollatorWithFlattening as-is and it will work with flashattention.
    However, I won't be able to control total tokens seen in a batch. 
    I want to guarantee the total tokens seen to keep experiments controlled and comparable.
    Hence, I do it this way.
    """
    def __init__(self, path, tokenizer, sequence_length, seed, is_qa=False):
        self.is_qa = is_qa
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.seed = seed

        # load dataset, keep all in RAM since I know pretraining data will be very small
        dataset = load_dataset(
            "json", data_files=path, split="train", keep_in_memory=True
        )

        # tokenize whole dataset once
        self.documents = dataset.map(
            self.tokenize,
            batched=True,
            remove_columns=dataset.column_names,
            keep_in_memory=True,
        )

    def tokenize(self, batch):
        # tokenize w/o special tokens
        if self.is_qa:
            texts = [
                f"Question: {q} Answer: {a}"
                for q, a in zip(batch["question"], batch["answer"])
            ]
        else:
            texts = batch["text"]

        documents = self.tokenizer(texts, add_special_tokens=False)["input_ids"]

        # add EOS
        if self.tokenizer.eos_token_id is not None:
            documents = [doc + [self.tokenizer.eos_token_id] for doc in documents]
            
        return {"input_ids": documents}

    def __iter__(self):
        rng = random.Random(self.seed)
        indices = list(range(len(self.documents)))
        pack = []
        pack_length = 0

        while True:
            # reshuffle if dataset is exhausted
            rng.shuffle(indices)

            # pack documents to a list whose total combined tokens accumulate to sequence_length
            for index in indices:
                document = self.documents[index]["input_ids"]
                tokens = document[: self.sequence_length - pack_length]
                pack.append(tokens)
                pack_length += len(tokens)

                if pack_length == self.sequence_length:
                    # output
                    yield pack

                    # reset to create new pack
                    pack = []
                    pack_length = 0


class MixedPackedDataset(IterableDataset):
    def __init__(self, bio_dataset, qa_dataset, qa_ratio, seed):
        self.bio_dataset = bio_dataset
        self.qa_dataset = qa_dataset
        self.qa_ratio = qa_ratio
        self.seed = seed

    def __iter__(self):
        rng = random.Random(self.seed)
        bio_iter = iter(self.bio_dataset)
        qa_iter = iter(self.qa_dataset)

        while True:
            if rng.random() < self.qa_ratio:
                yield next(qa_iter)
            else:
                yield next(bio_iter)

def collate_packs(packs):
    """
    This is a workaround for DataCollatorWithFlattening.
    We have to follow the format that DataCollatorWithFlattening expects
    which is [{doc_1}. {doc_2}, {doc_3}], then it flattens it into one sequence. Then it applies a block-diagonal attention mask on that sequence.
    So to fit with their assumption, we go from 3D (batch_size, varying_number_of_documents, varying_document_length) -> 2D (total_number_of_documents, varying_document_length)
    Then it is flattened to 1D with total tokens equal to (batch_size * sequence_length).
    """
    documents = [{"input_ids": doc} for pack in packs for doc in pack]
    batch = flatten(documents)

    return batch

def save_checkpoint(accelerator, model, config, completed_step):
    folder_name = f"{config['name']}-step{completed_step:09d}"
    checkpoint_dir = (Path(config["checkpoint"]["directory"]) / folder_name)

    # save model and optimizers states
    accelerator.save_state(str(checkpoint_dir))

    # save hugging face compatible model (can easily load with from_pretrained method because of relevant config.json for huggingface use. 
    # Its a bit redundant because it overwrites the model from save_state, but I can't think of a better solution)
    accelerator.unwrap_model(model).save_pretrained(
        checkpoint_dir,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
        state_dict=accelerator.get_state_dict(model),
    )

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print(f"Saved checkpoint: {checkpoint_dir}")

def evaluate_bio_checkpoint(accelerator, model, tokenizer, config, completed_step):
    if accelerator.is_main_process:
        bio_results_dir = Path(config["checkpoint"]["directory"]).parent / "bio_evaluation"
        bio_results_dir.mkdir(parents=True, exist_ok=True)
        result_path = bio_results_dir / f"step{completed_step:09d}.json"

        model.eval() # EVAL MODE

        with accelerator.autocast():
            results = evaluate_pretrain.run_bio_eval(
                accelerator.unwrap_model(model),
                tokenizer,
                config,
            )

        # write to json
        with result_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

        print(f"BIO accuracy (step {completed_step}):")
        print(json.dumps(results, indent=2))

        # assemble metrics for logging
        metrics = {}
        for metric_type, accuracies in results.items():
            for attribute, accuracy in accuracies.items():
                metric_name = f"bio/{metric_type}/{attribute}"
                metrics[metric_name] = accuracy

        # log to wandb
        accelerator.log(metrics, step=completed_step)

        tokenizer.padding_side = "right" # this is redundant but i'll keep this for now for peace of mind
        model.train() # return to TRAIN MODE

    accelerator.wait_for_everyone()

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

        # log to wandb
        accelerator.log(
            metrics,
            step=completed_step,
        )

        # return to training settings
        tokenizer.padding_side = "right"
        model.train()

    accelerator.wait_for_everyone()

def evaluate_cpt_qa(
    accelerator,
    model,
    tokenizer,
    config,
    completed_step,
    phase,
):
    evaluation_config = config["evaluation"]

    results_dir = (
        Path(config["checkpoint"]["directory"]).parent
        / "cpt_qa"
    )

    evaluation_jobs = {}

    for cohort in ["old", "new"]:
        cohort_config = {
            **config,
            "evaluation": {
                **evaluation_config,
                "validation_path": evaluation_config[
                    f"cpt_{cohort}_person_qa_path"
                ],
                "validation_data_percentage": (
                    evaluation_config[
                        f"cpt_{cohort}_person_qa_percentage"
                    ]
                ),
            },
        }

        evaluation_jobs[cohort] = {
            "config": cohort_config,
            "split": "validation",
        }

    evaluate_qa_checkpoint(
        accelerator=accelerator,
        model=model,
        tokenizer=tokenizer,
        config=config,
        completed_step=completed_step,
        evaluation_jobs=evaluation_jobs,
        results_dir=results_dir,
        metric_prefix=f"cpt_qa",
        filename_prefix=f"{phase}_",
    )


def checkpoint_step(checkpoint_path):
    """
    Get -step_<number> string, and extract only the digits.
    """
    match = re.search(r"-step(\d+)$", checkpoint_path.name)

    if match is None:
        raise ValueError("checkpoint directory must end with '-step_<number>' e.g. llama_small-step_000000002")
    
    return int(match.group(1)) # int removes the 0's prefix to only keep the integer steps.

def warmup_stable_schedule(optimizer, warmup_steps):
    """
    Inspired by https://arxiv.org/abs/2603.16127
    """
    def lr_multiplier(step):
        if warmup_steps == 0:
            return 1.0
        return min(1.0, step / warmup_steps)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)

def warmup_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr_ratio):
    def lr_multiplier(step):
        if step < warmup_steps:
            return step / warmup_steps

        total_decay_steps = total_steps - warmup_steps
        progress = min(1.0, (step - warmup_steps) / total_decay_steps)
        decay_range = (1.0 - min_lr_ratio)

        return min_lr_ratio + decay_range * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_multiplier
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--init-from-checkpoint", type=Path)
    args = parser.parse_args()
    

    # load experiment config
    with open(args.config, encoding="utf-8") as file:
        experiment_config = yaml.safe_load(file)

    # stage specific config + common settings
    stage = "pretrain"
    config = {
        **experiment_config[stage],
        "seed": experiment_config["seed"],
        "logging": experiment_config["logging"],
        "tokenizer": experiment_config["tokenizer"],
        "attn_implementation": experiment_config["attn_implementation"]
    }

    # if CPT mode
    is_cpt = (
        args.init_from_checkpoint is not None
        and config["pretrain_mode"] == "bio_only"
    )

    experiment_name = generate_experiment_name(experiment_config)
    config["name"] = experiment_name # set experiment name
    experiment_config["name"] = experiment_name # for documentation later


    # generate experiment-specific directories
    experiment_dir = generate_experiment_directory(experiment_config, stage)
    config["checkpoint"]["directory"] = str(experiment_dir / stage / "checkpoints")
    experiment_config[stage]["checkpoint"]["directory"] = config["checkpoint"]["directory"] # for documentation later


    print("Experiment:", config["name"])
    print("Experiment Directory:", experiment_dir)
    print("Checkpoints Directory:", config["checkpoint"]["directory"])
    print("Seed:", config["seed"])
    print("Tokenizer:", config["tokenizer"])

    print("Training stage config:")
    print(json.dumps(config, indent=2))

    # get args
    gradient_accumulation_steps = config["optim"]["gradient_accumulation_steps"]
    log_every = config["logging"][stage]["iteration_step_info_interval"]
    max_interval_checkpoints = config["checkpoint"]["max_interval_checkpoints"]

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
    tokenizer.pad_token = tokenizer.eos_token # padding only used for QA eval

    # load dataset
    bio_dataset = SequencePackedDataset(
        config["train"]["train_path"],
        tokenizer,
        config["train"]["sequence_length"],
        config["seed"],
    )

    pretrain_mode = config["pretrain_mode"]
    if pretrain_mode == "bio_only":
        train_dataset = bio_dataset
    elif pretrain_mode == "mixed":
        qa_dataset = SequencePackedDataset(
            config["train"]["qa_train_path"],
            tokenizer,
            config["train"]["sequence_length"],
            config["seed"],
            is_qa=True,
        )
        train_dataset = MixedPackedDataset(
            bio_dataset, qa_dataset,
            config["qa_ratio"],
            config["seed"],
        )
    else:
        raise ValueError(f"Unknown pretrain_mode: {pretrain_mode}")

    # instantiate dataloader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        collate_fn=collate_packs,
        num_workers=0,
    )

    # instantiate model from scratch
    if args.init_from_checkpoint is not None:
        model = LlamaForCausalLM.from_pretrained(
            args.init_from_checkpoint,
            local_files_only=True,
            attn_implementation=config["attn_implementation"],
        )
    else:
        model = LlamaForCausalLM(LlamaConfig(**config["model"]))
        model.set_attn_implementation(config["attn_implementation"]) # turn on flashattention 2!

    # instantiate optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["optim"]["lr"],
        weight_decay=config["optim"]["weight_decay"],
        eps=config["optim"]["eps"],
    )

    # setup learning rate scheduler
    if is_cpt:
        lr_scheduler = warmup_stable_schedule(
            optimizer,
            config["optim"]["lr_warmup_steps"],
        )
    else:
        lr_scheduler = warmup_cosine_schedule(
            optimizer,
            config["optim"]["lr_warmup_steps"],
            config["steps"],
            config["optim"]["lr_min_ratio"],
        )

    # make this pytorch objects accelerator compatible
    model, optimizer, train_dataloader = accelerator.prepare(
        model,
        optimizer,
        train_dataloader,
    )
    accelerator.register_for_checkpointing(lr_scheduler) # allow saving of lr_scheduler state via accelerator.save_state without wrapping it through accelerator.prepare which we are avoiding

    # set steps
    start_step = 0

    # if resume from checkpoint, skip some batches (restore dataloader states)
    if args.resume_from_checkpoint is not None:
        checkpoint_path = args.resume_from_checkpoint
        start_step = checkpoint_step(args.resume_from_checkpoint)
        accelerator.load_state(str(checkpoint_path))

        train_dataloader = skip_first_batches(
            train_dataloader,
            start_step * gradient_accumulation_steps, # skip effective batch size
        )
        
    total_steps = config["steps"]

    if total_steps <= start_step:
        raise ValueError(f"total_steps ({total_steps}) must be greater than start_step ({start_step})")

    if accelerator.is_main_process:
        print(f"Training steps: {start_step} -> {total_steps}")
        print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
        print(f"Max interval checkpoints (excluding final model): {max_interval_checkpoints}")


    # TRAIN
    model.train()
    start = time.time()
    train_iterator = iter(train_dataloader)
    completed_step = start_step

    # for checkpointing
    if max_interval_checkpoints <= 0:
        raise ValueError("max_interval_checkpoints must be positive.")
    
    # divide by (max_interval_checkpoints + 1) to exclude final steps because we save the final model separately
    interval_checkpoint_steps = [(total_steps * checkpoint_number) // (max_interval_checkpoints + 1) for checkpoint_number in range(1, max_interval_checkpoints + 1)]

    accumulated_loss = torch.zeros((), device=accelerator.device)
    optimizer.zero_grad(set_to_none=True) # ensure zero grad, redundant but just to be safe


    if is_cpt:
        evaluate_cpt_qa(
            accelerator=accelerator,
            model=model,
            tokenizer=tokenizer,
            config=config,
            completed_step=0,
            phase="before",
        )

    while completed_step < total_steps:
        batch = next(train_iterator)

        # use accelerator's wrapper for gradient accumulation this handles optimizer
        # and lr_scheduler steps at the right accumulation steps (they are synced, but to prevent multi GPU issues with 
        # having multiple scheduler steps tied to multiple optimizer step, just detach it from this behavior and
        # do not use accelerate wrapper on lr scheduler).
        with accelerator.accumulate(model):
            current_lr = lr_scheduler.get_last_lr()[0] # for logging
            loss = model(**batch).loss # loss for current batch (if using gradient accumulation, this is not the correct loss for effective batch size)
            accumulated_loss += loss.detach() # accelerator wrapper handles the loss scaling by accumulation steps, so we can just add them
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                grad_norm = accelerator.clip_grad_norm_(
                    model.parameters(),
                    max_norm=config["optim"]["clip_grad"],
                )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if not accelerator.sync_gradients:
            continue

        completed_step += 1
        lr_scheduler.step() # update lr
        
        loss_value = accelerator.reduce(
            accumulated_loss / accelerator.gradient_accumulation_steps,
            reduction="mean",
        ).item()
        
        accumulated_loss.zero_() # reset on accumulated loss

        # checkpointing
        if completed_step in interval_checkpoint_steps:
            if is_cpt:
                # Evaluate final new-person biography recall.
                evaluate_bio_checkpoint(
                    accelerator,
                    model,
                    tokenizer,
                    config,
                    completed_step,
                )

                # Evaluate old-person and new-person QA after CPT.
                evaluate_cpt_qa(
                    accelerator=accelerator,
                    model=model,
                    tokenizer=tokenizer,
                    config=config,
                    completed_step=completed_step,
                    phase="during",
                )
            else: # if pretrain from scratch
                save_checkpoint(accelerator, model, config, completed_step)
                evaluate_bio_checkpoint(accelerator, model, tokenizer, config, completed_step)
                evaluate_qa_checkpoint(accelerator, model, tokenizer, config, completed_step)

        # logging
        is_first_step = completed_step == 1
        is_last_step = completed_step == total_steps
        is_log_step = completed_step % log_every == 0

        if is_first_step or is_last_step or is_log_step:
            accelerator.log(
                {
                    "train/loss": loss_value,
                    "train/learning_rate": current_lr,
                    "train/grad_norm": grad_norm.item(),
                },
                step=completed_step,
            )

            if accelerator.is_main_process:
                print(f"step {completed_step:02d} | current_lr {current_lr:.3e} | loss {loss_value:.4f} | elapsed {time.time() - start:.2f}")

    # Save final model
    if is_cpt:
        # Evaluate final new-person biography recall.
        evaluate_bio_checkpoint(
            accelerator,
            model,
            tokenizer,
            config,
            total_steps,
        )

        # Evaluate old-person and new-person QA after CPT.
        evaluate_cpt_qa(
            accelerator=accelerator,
            model=model,
            tokenizer=tokenizer,
            config=config,
            completed_step=total_steps,
            phase="after",
        )
    else: # if pretrain from scratch
        save_checkpoint(accelerator, model, config, total_steps)
        evaluate_bio_checkpoint(
            accelerator, model, tokenizer, config, total_steps,
        )
        evaluate_qa_checkpoint(
            accelerator, model, tokenizer, config, total_steps,
        )


    # explicitly close experiment trackers (wandb)
    accelerator.end_training()



if __name__ == "__main__":
    main()