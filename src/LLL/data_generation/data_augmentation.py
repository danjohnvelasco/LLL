
import argparse
import json
from tqdm import tqdm
from pathlib import Path
from config import config

CONDITIONS = ["C1", "C2", "C3", "C4", "C5"]
LANGUAGES = config["languages"]

def get_sentences(text):
    """
    Split by "." assume data always separated by "."
    """
    return [sentence.strip() + "." for sentence in text.split(".") if sentence.strip()] # need that if condition to exclude empty string '' after the last "." split point

def prepare_c1(person):
    """
    C1: 0% overlap.
    Each person contributes only their native-language biography.
    """
    native_language = person["native_language"]

    return [{
        "person_id": person["id"],
        "split": person["split"],
        "native_language": native_language,
        "text_language": native_language,
        "text": person[f"text_{native_language}"]
    }]

def prepare_c2(person):
    """
    C2: 100% overlap.
    Each person contributes independent monolingual biographies across all languages supported
    """
    native_language = person["native_language"]
    documents = []

    for lang in LANGUAGES:
        documents.append({
            "person_id": person["id"],
            "split": person["split"],
            "native_language": native_language,
            "text_language": lang,
            "text": person[f"text_{lang}"]
        })

    return documents

def prepare_c3(person, overlap_ids):
    """
    C3: 50% overlap.
    Overlapping persons contribute both language biographies. Non-overlapping persons contribute only their native-language biography.
    """
    if person["id"] in overlap_ids:
        return prepare_c2(person)
    else:
        return prepare_c1(person)

def prepare_c4(person, overlap_ids):
    """
    C4: 50% parallel with mirroring.
    Overlapping persons contribute two parallel bilingual blocks. We provide mirrored language order to prevent language imbalance.
    Non-overlapping persons contribute only their native-language biography.
    """
    if person["id"] in overlap_ids:
        documents = prepare_c1(person) # initialize with native_language text

        # forward and reversed language order
        # for now, this works well with 2 languages, but need to rethink if scaling to more languages.
        language_orders = [
            LANGUAGES,
            list(reversed(LANGUAGES))
        ]

        for language_order in language_orders:
            concatenated_biographies = "\n\n".join(
                [person[f"text_{lang}"] for lang in language_order]
            )

            documents.append({
                "person_id": person["id"],
                "split": person["split"],
                "native_language": person["native_language"],
                "text_language": "-".join(language_order),
                "text": concatenated_biographies
            })

        return documents
    else:
        return prepare_c1(person)

def prepare_c5(person, overlap_ids):
    """
    C5: 50% code-switched with mirroring.
    Overlapping persons contribute two inter-sentential code-switched biographies. We provide mirrored language order to prevent language order bias.
    Non-overlapping persons contribute only their native-language biography.
    """
    if person["id"] in overlap_ids:
        documents = prepare_c1(person) # initialize with native_language text

        # forward and reversed language order
        # for now, this works well with 2 languages, but need to rethink if scaling to more languages.
        language_orders = [
            LANGUAGES,
            list(reversed(LANGUAGES))
        ]

        # extract sentences for each language
        sentences_by_language = {
            lang: get_sentences(person[f"text_{lang}"])
            for lang in LANGUAGES
        }

        # alternate languages at the sentence level
        for language_order in language_orders:
            sentences = [
                sentences_by_language[language_order[idx % 2]][idx]
                for idx in range(len(person["template_order"]))
            ]

            code_switched_biography = " ".join(sentences)

            documents.append({
                "person_id": person["id"],
                "split": person["split"],
                "native_language": person["native_language"],
                "text_language": "-".join(language_order),
                "text": code_switched_biography
            })

        return documents
    else:
        return prepare_c1(person)

def prepare(person, condition, overlap_ids=None):

    if condition not in CONDITIONS:
        raise ValueError(f"Unsupported condition: {condition}. Must be one of the following: {CONDITIONS}")

    # do not augment test persons for C3-C5
    if condition in ["C3", "C4", "C5"] and person["split"] == "test":
        return prepare_c1(person)

    if condition == "C1":
        return prepare_c1(person)
    elif condition == "C2":
        return prepare_c2(person)
    elif condition == "C3":
        return prepare_c3(person, overlap_ids)
    elif condition == "C4":
        return prepare_c4(person, overlap_ids)
    elif condition == "C5":
        return prepare_c5(person, overlap_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_data_path", type=Path, required=True)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    args = parser.parse_args()

    input_data_filename = args.source_data_path.stem
    output_path = f"{input_data_filename}_{args.condition}.jsonl"

    # load generated biographies
    with open(args.source_data_path, "r", encoding="utf-8") as f:
        persons = [json.loads(line) for line in f]

    # select overlapping persons for C3, C4, C5
    overlap_ids = set()

    if args.condition in ["C3", "C4", "C5"]:
        # augment all training persons
        overlap_ids = {
            person["id"] for person in persons
            if person["split"] == "train"
        }

    # initialize statistics
    counts = {lang: 0 for lang in LANGUAGES}
    total_documents = 0
    total_biographies = 0
    unique_persons = set()
    persons_by_language = {lang: set() for lang in LANGUAGES}

    # prepare dataset
    with open(output_path, "w", encoding="utf-8") as f:
        with tqdm(total=len(persons), desc=f"Preparing {args.condition}") as pbar:
            for person in persons:
                documents = prepare(person, args.condition, overlap_ids)

                for document in documents:
                    f.write(json.dumps(document, ensure_ascii=False) + "\n")

                    # update statistics
                    person_id = document["person_id"]
                    text_languages = document["text_language"].split("-")

                    total_documents += 1
                    unique_persons.add(person_id)

                    # count biography equivalents
                    if args.condition == "C4" and len(text_languages) > 1:
                        total_biographies += len(text_languages) # for bilingual setup, 1 document count as 2 equivalent biographies because of concatenation
                    else:
                        total_biographies += 1 # In C1, C2, C3, C5: 1 document = 1 biography. This includes C5 because code-switched but still have 6 sentences (1 biography)

                    for lang in text_languages:
                        counts[lang] += 1
                        persons_by_language[lang].add(person_id)

                pbar.update(1)

    # compute unique persons per language
    unique_counts = {
        lang: len(person_ids) for lang, person_ids in persons_by_language.items()
    }

    # compute overlap statistics
    overlapping_persons = set.intersection(*persons_by_language.values())

    # print statistics
    print(f"Condition: {args.condition}")
    print(f"Total unique persons: {len(unique_persons):,}")
    print(f"Total documents: {total_documents:,}")
    print(f"Total biography equivalents: {total_biographies:,}")
    print(f"Documents containing language: {counts}")
    print(f"Unique persons by language: {unique_counts}")
    print(f"Overlapping unique persons: {len(overlapping_persons):,}")
    print(f"Overlap percentage: {len(overlapping_persons) / len(unique_persons):.1%}")