from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding, LlamaForCausalLM
import torch
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import json
from pathlib import Path
import yaml
from experiment import generate_experiment_directory

# GLOBALS
ATTRIBUTES = (
    "birthcity",
    "birthday",
    "company_city",
    "university",
    "major",
    "company_name",
)

padding_collator = None


# FUNCTIONS
def load_validation_dataset(validation_path, tokenizer, max_length):

    def select_native_biography(example):
        lang = example["native_language"]

        return {
            "text": example[f"text_{lang}"],
            "attribute_spans": example[f"attribute_spans_{lang}"],
        }

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_length,
        )

    dataset = load_dataset(
        "json", data_files=validation_path, split="train"
    )

    print(f"Validation file: {validation_path}")
    print(f"Examples (rows): {len(dataset)}")
    print(f"Max length: {max_length}")

    # load cache if exists
    cache_path = (
        f"{validation_path}"
        f".rows-{len(dataset)}"
        f".maxlength-{max_length}.native.pretokenized"
    )

    if Path(cache_path).exists():
        print(f"Loading cached dataset from {cache_path}")
        return load_from_disk(cache_path)

    # select native language text and corresponding attribute spans
    dataset = dataset.map(select_native_biography)

    # tokenize
    print("Tokenizing dataset")
    dataset = dataset.map(tokenize, batched=True)

    # save for caching
    dataset.save_to_disk(cache_path)
    print(f"Cached at {cache_path}")

    return dataset

def collate_batch(examples):
    batch = padding_collator([{"input_ids": example["input_ids"], "attention_mask": example["attention_mask"]} for example in examples])
    batch["examples"] = examples

    return batch

@torch.no_grad()
def evaluate_model(dataset, batch_size, model=None, checkpoint_path=None):
    if model is None:
        FLASH_ATTENTION_2 = "kernels-community/flash-attn2" # this is a good workaround instead of installing flashattn yourself which already wasted a lot of my time
        model = LlamaForCausalLM.from_pretrained(
            checkpoint_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=FLASH_ATTENTION_2,
        ).to("cuda").eval()

    correct = {attribute: 0 for attribute in ATTRIBUTES}
    whole_attribute_correct = {attribute: 0 for attribute in ATTRIBUTES}
    total = {attribute: 0 for attribute in ATTRIBUTES}

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    example_idx = 0
    for batch in tqdm(dataloader):
        logits = model(
            input_ids=batch["input_ids"].to("cuda"),
            attention_mask=batch["attention_mask"].to("cuda"),
            use_cache=False,
        ).logits

        predictions = logits.argmax(dim=-1).cpu()

        for batch_index, example in enumerate(batch["examples"]):
            input_ids = example["input_ids"]
            offsets = example["offset_mapping"]

            for attribute in ATTRIBUTES:
                token_index = None
                start, end = example["attribute_spans"][attribute]

                for index, (token_start, token_end) in enumerate(offsets):
                    if token_start <= start < token_end:
                        token_index = index
                        break

                prediction = predictions[batch_index, token_index - 1].item()
                target = input_ids[token_index]

                attribute_token_indices = [
                    index
                    for index, (token_start, token_end) in enumerate(offsets)
                    if token_start < end and token_end > start
                ]

                attribute_predictions = [
                    predictions[batch_index, index - 1].item()
                    for index in attribute_token_indices
                ]

                attribute_targets = [
                    input_ids[index]
                    for index in attribute_token_indices
                ]

                whole_attribute_is_correct = (
                    attribute_predictions == attribute_targets
                )

                correct[attribute] += int(prediction == target)
                whole_attribute_correct[attribute] += int(
                    whole_attribute_is_correct
                )
                total[attribute] += 1


            example_idx += 1

        del logits, predictions # prevents OOM

    first_token_accuracy = {
        attribute: (
            correct[attribute] / total[attribute]
            if total[attribute]
            else 0.0
        )
        for attribute in ATTRIBUTES
    }

    first_token_accuracy["average"] = (
        sum(first_token_accuracy.values()) / len(ATTRIBUTES)
    )

    whole_attribute_accuracy = {
        attribute: (
            whole_attribute_correct[attribute] / total[attribute]
            if total[attribute]
            else 0.0
        )
        for attribute in ATTRIBUTES
    }

    whole_attribute_accuracy["average"] = (
        sum(whole_attribute_accuracy.values()) / len(ATTRIBUTES)
    )

    results = {
        "first_token": first_token_accuracy,
        "whole_attribute": whole_attribute_accuracy,
    }

    return results

def run_bio_eval(model, tokenizer, config):
    global padding_collator

    tokenizer.padding_side = "right"

    padding_collator = DataCollatorWithPadding(tokenizer, padding=True, return_tensors="pt")

    evaluation_config = config["bio_evaluation"]

    dataset = load_validation_dataset(
        evaluation_config["validation_path"],
        tokenizer,
        evaluation_config["max_length"]
    )

    return evaluate_model(
        dataset=dataset,
        batch_size=evaluation_config["batch_size"],
        model=model,
    )

def main():
    global padding_collator

    # setup args
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()

    # load experiment config
    with open(args.config, encoding="utf-8") as file:
        experiment_config = yaml.safe_load(file)

    # stage specific config + common settings
    stage = "pretrain"
    config = {
        **experiment_config[stage]["evaluation"],
        "seed": experiment_config["seed"],
        "logging": experiment_config["logging"],
        "tokenizer": experiment_config["tokenizer"]
    }

    # generate experiment-specific directories
    experiment_dir = generate_experiment_directory(experiment_config, stage)
    checkpoints_dir = experiment_dir / "pretrain" / "checkpoints"
    results_dir = experiment_dir / "pretrain" / "evaluation"
    results_dir.mkdir(parents=True, exist_ok=True)

    # get all checkpoint dir inside checkpoint_dirs
    checkpoints = sorted(
        path
        for path in checkpoints_dir.iterdir()
        if path.is_dir() and (path / "config.json").exists()
    )

    # initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer"], local_files_only=True
    )
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    padding_collator = DataCollatorWithPadding(tokenizer,  padding=True, return_tensors = "pt")

    # tokenize
    dataset = load_validation_dataset(
        config["validation_path"],
        tokenizer,
        config["max_length"]
    )

    # evaluate each checkpoint
    summary = {}
    for checkpoint_path in checkpoints:
        # skip evaluated checkpoints
        result_path = results_dir / f"{checkpoint_path.name}.json"
        if result_path.exists():
            print(f"Skipping {checkpoint_path.name}: already evaluated")

            # add existing results to summary output
            with result_path.open("r", encoding="utf-8") as file:
                summary[checkpoint_path.name] = json.load(file)

            continue

        # start eval
        print(f"Evaluating {checkpoint_path.name}")

        results = evaluate_model(
            checkpoint_path,
            dataset,
            config["batch_size"],
        )

        # add results to summary output
        summary[checkpoint_path.name] = results

        # log results to console and file
        print(json.dumps(results, indent=2))
        with result_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

        print(f"Saved {result_path}")

    # Save summary file
    summary_path = results_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Saved summary: {summary_path}")

if __name__ == "__main__":
    main()