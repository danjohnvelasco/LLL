
import json
from pathlib import Path
from tqdm import tqdm
from config import config
from templates import TEMPLATES

LANGUAGES = config["languages"]
N_CHANGES_OPTIONS = [1, 2]

BIOGRAPHIES_PATH = Path("biographies_multi5_permute_lang_en-tl.jsonl")


def refill_biography(biography, updated_person):
    """Refill an existing biography using updated facts and original templates."""

    updated = {**biography, **updated_person}

    attribute_keys = biography["template_order"]
    template_ids = biography["template_ids"]

    name = (
        f"{updated['first_name']} "
        f"{updated['middle_name']} "
        f"{updated['last_name']}"
    )
    first_name = updated["first_name"]

    attributes = {
        "birthday": (
            f"{updated['birthmonth']} "
            f"{updated['birthday']}, "
            f"{updated['birthyear']}"
        ),
        "birthcity": updated["birthcity"],
        "university": updated["university"],
        "major": updated["major"],
        "company_city": updated["company_city"],
        "company_name": updated["company_name"],
    }

    assert set(attribute_keys) == set(attributes)
    assert set(template_ids) == set(attributes)

    for lang in LANGUAGES:
        sentences = []

        for idx, key in enumerate(attribute_keys):
            template = TEMPLATES[lang][key][template_ids[key]]
            attribute = attributes[key]

            person_name = name if idx == 0 else first_name

            sentence = template.format(
                name=person_name,
                attribute=attribute,
            )

            local_start = sentence.index(attribute)
            local_end = local_start + len(attribute)

            sentences.append({
                "text": sentence,
                "attribute": attribute,
                "local_span": (local_start, local_end),
                "field": key,
            })

        paragraph = ""
        attribute_spans = {}

        for i, s in enumerate(sentences):
            if i > 0:
                paragraph += " "

            sentence_start = len(paragraph)
            paragraph += s["text"]

            local_start, local_end = s["local_span"]

            attribute_spans[s["field"]] = (
                sentence_start + local_start,
                sentence_start + local_end,
            )

            start, end = attribute_spans[s["field"]]
            assert paragraph[start:end] == s["attribute"]

        updated[f"text_{lang}"] = paragraph
        updated[f"attribute_spans_{lang}"] = attribute_spans

    return updated


if __name__ == "__main__":
    with open(BIOGRAPHIES_PATH, "r", encoding="utf-8") as f:
        biographies = [json.loads(line) for line in f]

    for n_changes in N_CHANGES_OPTIONS:
        with open(f"persons_all_updated_{n_changes}.jsonl", "r", encoding="utf-8") as f:
            updated_persons = {p["id"]: p for p in map(json.loads, f)}

        updated_biographies = []

        for biography in tqdm(biographies):
            if biography["id"] in updated_persons:
                updated = refill_biography(
                    biography, updated_persons[biography["id"]]
                )
                updated_biographies.append(updated)

        with open(f"biographies_all_updated_{n_changes}.jsonl", "w", encoding="utf-8") as f:
            for biography in updated_biographies:
                f.write(json.dumps(biography, ensure_ascii=False) + "\n")

        print(f"Saved {len(updated_biographies)} biographies")
