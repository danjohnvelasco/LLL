
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding, LlamaForCausalLM
import torch
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import json
from pathlib import Path
import random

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
def load_validation_dataset(
    validation_path,
    tokenizer,
    data_percentage,
    sampling_seed,
):
    def tokenize(batch):
        prompts = [
            f"Question: {question} Answer:"
            for question in batch["question"]
        ]

        return tokenizer(
            prompts,
            add_special_tokens=False,
        )

    # Load the complete file before selecting people.
    dataset = load_dataset(
        "json",
        data_files=validation_path,
        split="train",
    )

    if data_percentage < 100:
        # Collect unique people separately for each native language.
        person_ids_by_native_language = {}

        for person_id, native_language in zip(
            dataset["id"],
            dataset["native_language"],
        ):
            person_ids_by_native_language.setdefault(
                native_language,
                set(),
            ).add(person_id)

        # Select a fixed percentage of people from each native language.
        rng = random.Random(sampling_seed)
        selected_person_ids = set()

        for native_language, person_ids in sorted(
            person_ids_by_native_language.items()
        ):
            person_ids = sorted(person_ids)

            number_of_persons = max(
                1,
                round(
                    len(person_ids)
                    * data_percentage
                    / 100
                ),
            )

            selected_person_ids.update(
                rng.sample(
                    person_ids,
                    number_of_persons,
                )
            )

        # Keep every QA row belonging to the selected people.
        selected_indices = [
            index
            for index, person_id in enumerate(dataset["id"])
            if person_id in selected_person_ids
        ]

        dataset = dataset.select(selected_indices)

        # Verify the number of selected people by native language.
        selected_people = {
            person_id: native_language
            for person_id, native_language in zip(
                dataset["id"],
                dataset["native_language"],
            )
        }

        selected_counts = {}
        for native_language in selected_people.values():
            selected_counts[native_language] = (
                selected_counts.get(native_language, 0) + 1
            )

        print(
            "Selected people by native language:",
            selected_counts,
        )

    print(f"Validation/Test file: {validation_path}")
    print(f"Data percentage: {data_percentage}%")
    print(f"Sampling seed: {sampling_seed}")
    print(f"Examples (rows): {len(dataset)}")

    # Include the sampling settings in the cache name.
    cache_path = (
        f"{validation_path}"
        f".data_percentage-{data_percentage}"
        f".sampling_seed-{sampling_seed}"
        f".native_language_stratified"
        f".pretokenized"
    )

    if Path(cache_path).exists():
        print(f"Loading cached dataset from {cache_path}")
        return load_from_disk(cache_path)

    print("Tokenizing dataset")
    dataset = dataset.map(tokenize, batched=True)

    dataset.save_to_disk(cache_path)
    print(f"Cached at {cache_path}")

    return dataset

def collate_batch(examples):
    batch = padding_collator([{"input_ids": example["input_ids"], "attention_mask": example["attention_mask"]} for example in examples])
    batch["examples"] = examples

    return batch

def compute_accuracy(correct, total):
    accuracy = {
        attribute: (
            correct[attribute] / total[attribute]
            if total[attribute] else None
        )
        for attribute in ATTRIBUTES
    }

    # macro-average accuracy
    accuracy_values = [value for value in accuracy.values() if value is not None]
    accuracy["macro_average"] = sum(accuracy_values) / len(accuracy_values) if accuracy_values else None

    return accuracy

@torch.no_grad()
def evaluate_model(dataset, tokenizer, batch_size, max_new_tokens, num_beams, model=None, checkpoint_path=None):
    if model is None:
        FLASH_ATTENTION_2 = "kernels-community/flash-attn2" # this is a good workaround instead of installing flashattn yourself which already wasted a lot of my time
        model = LlamaForCausalLM.from_pretrained(
            checkpoint_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=FLASH_ATTENTION_2,
        ).to("cuda").eval()


    predictions = []

    # initialize overall statistics
    correct = {attribute: 0 for attribute in ATTRIBUTES}
    total = {attribute: 0 for attribute in ATTRIBUTES}


    # initialize language-specific statistics
    languages = sorted(set(dataset["question_language"]))

    correct_by_language = {
        lang: {attribute: 0 for attribute in ATTRIBUTES}
        for lang in languages
    }
    total_by_language = {
        lang: {attribute: 0 for attribute in ATTRIBUTES}
        for lang in languages
    }

    # initialize native vs non-native statistics
    # native group checks whether you're doing well in your own game
    # non-native checks for cross-lingual knowledge transfer (except for C2)
    transfer_groups = ["native", "non_native"]

    correct_by_transfer = {
        group: {attribute: 0 for attribute in ATTRIBUTES}
        for group in transfer_groups
    }
    total_by_transfer = {
        group: {attribute: 0 for attribute in ATTRIBUTES}
        for group in transfer_groups
    }

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    for batch in tqdm(dataloader):
        input_ids = batch["input_ids"].to("cuda")
        attention_mask = batch["attention_mask"].to("cuda")

        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        # extract answer token ids only
        answer_ids = generated[:, input_ids.shape[1]:]
        answers = tokenizer.batch_decode(
            answer_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )


        for example, answer in zip(batch["examples"], answers):
            attribute = example["attribute"]

            # exact match, ignore surrounding whitespace
            prediction = answer.strip()
            target = example["answer"].strip()
            is_correct = prediction == target

            # overall accuracy
            correct[attribute] += int(is_correct)
            total[attribute] += 1

            # language-specific accuracy
            lang = example["question_language"]
            correct_by_language[lang][attribute] += int(is_correct)
            total_by_language[lang][attribute] += 1

            # native vs non-native question accuracy
            if example["question_language"] == example["native_language"]:
                transfer_group = "native"
            else:
                transfer_group = "non_native"

            correct_by_transfer[transfer_group][attribute] += int(is_correct)
            total_by_transfer[transfer_group][attribute] += 1

            # include decoded predictions for manual verification
            predictions.append({
                "id": example["id"],
                "question": example["question"],
                "native_language": example["native_language"],
                "question_language": example["question_language"],
                "transfer_group": transfer_group,
                "attribute": attribute,
                "target": target,
                "prediction": prediction,
                "correct": is_correct,
            })

    # attribute-wise accuracy
    accuracy = compute_accuracy(correct, total)

    # language-specific accuracy
    accuracy_by_language = {
        lang: compute_accuracy(correct_by_language[lang], total_by_language[lang])
        for lang in languages
    }

    # native vs non-native accuracy
    accuracy_by_transfer = {
        group: compute_accuracy(correct_by_transfer[group], total_by_transfer[group])
        for group in transfer_groups
    }

    # assemble output
    out = {
        "em_acc_overall": accuracy,
        "em_acc_by_question_language": accuracy_by_language,
        "em_acc_by_transfer": accuracy_by_transfer,
        "counts": total,
        "generation": {
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        },
        "predictions": predictions,
    }

    return out


def run_qa_eval(model, tokenizer, config, split):
    global padding_collator

    _split_values = ["train", "validation"]
    if split not in _split_values:
        raise ValueError(f"Unexpected value for `split`: {split}. Must be one of {_split_values}")

    tokenizer.padding_side = "left" # left padding for batch generation mode

    padding_collator = DataCollatorWithPadding(
        tokenizer, padding=True, return_tensors="pt"
    )

    evaluation_config = config["evaluation"]

    if split == "train":
        data_path = config["train"]["qa_train_path"]
    elif split == "validation":
        data_path = evaluation_config["validation_path"]

    dataset = load_validation_dataset(
        data_path,
        tokenizer,
        evaluation_config["validation_data_percentage"],
        sampling_seed=evaluation_config["evaluation_seed"],
    )

    return evaluate_model(
        dataset=dataset,
        tokenizer=tokenizer,
        batch_size=evaluation_config["batch_size"],
        max_new_tokens=evaluation_config["max_new_tokens"],
        num_beams=evaluation_config["num_beams"],
        model=model,
    )

def main():
    global padding_collator

    # setup args
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments_dir", type=Path, required=True) # this is where all experiments are saved, we traverse them
    args = parser.parse_args()

    # get all best_model checkpoint for each experiment
    checkpoints = sorted(
        args.experiments_dir.glob("*/finetune/best_model")
    )

    for checkpoint_path in checkpoints:
        experiment_dir = checkpoint_path.parent.parent
        result_path = checkpoint_path / "test.json"

        # skip models already evaluated
        if result_path.exists():
            print(f"Skipping {experiment_dir.name}: test.json already exists")
            continue

        # read current experiment settings
        config_path = experiment_dir / "experiment_config.json"

        with config_path.open("r", encoding="utf-8") as file:
            experiment_config = json.load(file)

        evaluation_config = experiment_config["finetune"]["evaluation"]

        # initialize tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            experiment_config["tokenizer"], local_files_only=True
        )
        tokenizer.padding_side = "left" # left padding when doing batch generation
        tokenizer.pad_token = tokenizer.eos_token
        padding_collator = DataCollatorWithPadding(
            tokenizer, padding=True, return_tensors="pt"
        )

        # load dataset
        dataset = load_validation_dataset(
            validation_path=evaluation_config["test_path"],
            tokenizer=tokenizer,
            data_percentage=evaluation_config["test_data_percentage"],
        )

        # evaluate
        print(f"Evaluating {experiment_dir.name}: {checkpoint_path}")
        results = evaluate_model(
            dataset=dataset,
            tokenizer=tokenizer,
            batch_size=evaluation_config["batch_size"],
            max_new_tokens=evaluation_config["max_new_tokens"],
            num_beams=evaluation_config["num_beams"],
            model=None,
            checkpoint_path=checkpoint_path
        )

        # log
        print(json.dumps(results["exact_match_accuracy"], indent=2))

        # write results
        with result_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

        print(f"Saved {result_path}")


if __name__ == "__main__":
    main()