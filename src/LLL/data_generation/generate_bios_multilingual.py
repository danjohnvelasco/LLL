# C1: 0% overlap, 50% en, 50% tl

import random
import json
from tqdm import tqdm
from templates import TEMPLATES
from config import config

# Adapted from Zeyuan Allen-Zhu
# https://github.com/zhuzeyuan/PhysicsLM4/blob/211b28f2e9d453114ca5a1cbbb2d5a632ac60fcf/data-synthetic-pretrain/Capo-bioS-bioR/Capo-bioS-bioR.py
def generate_biography(person):
    """
    Combination of multiplicity + permutation augmentation by Zeyuan Allen-Zhu
    multiplicity + permutation produced best performance in their experiments.
    Generates parallel biographies across all configured languages using the same template IDs and sentence order.
    """

    # setup
    LANGUAGES = config["languages"]

    # attribute keys
    attribute_keys = ["birthday", "birthcity", "university", "major", "company_city", "company_name"]

    # get language-specific templates
    lang = person["native_language"]
    language_templates = TEMPLATES[lang]

    # sample sentence templates
    attribute_template_ids = {
        key: random.randrange(len(language_templates[key]))
        for key in attribute_keys
    }

    # set identifiers
    name = f"{person['first_name']} {person['middle_name']} {person['last_name']}"
    #he_she = 'He' if person['id']%2==0 else 'She'
    first_name = person["first_name"] # setting to first name because tagalog breaks the he_she grammar. first name is a convenient choice, but another option is to have separate tagalog templates for pronouns.

    # set attributes
    attributes = {
        "birthday": f"{person['birthmonth']} {person['birthday']}, {person['birthyear']}",
        "birthcity": f"{person['birthcity']}",
        "university": f"{person['university']}",
        "major": f"{person['major']}",
        "company_city": f"{person['company_city']}",
        "company_name": f"{person['company_name']}"
    }

    # quick sanity check just in case you add attributes above incompletely
    assert len(attribute_keys) == len(attribute_template_ids) == len(attributes)

    # shuffle sentence order (inplace)
    # shuffling the attribute_keys is equivalent to shuffling the sentences
    # since we loop over attribute keys when assemling sentences list
    random.shuffle(attribute_keys)

    # initialize output
    biography = {
        **person,
        "template_ids": attribute_template_ids,
        "template_order": attribute_keys
    }

    # generate biography for each language
    for lang in LANGUAGES:

        # get language-specific templates using same template IDs
        language_templates = TEMPLATES[lang]
        templates = {
            key: language_templates[key][attribute_template_ids[key]]
            for key in attribute_keys
        }

        # build sentences
        sentences = []

        for idx, attribute_key in enumerate(attribute_keys):
            # get attribute
            attribute = attributes[attribute_key]

            # fill-in the sentence
            # if first sentence, use full name. Else, use first name
            if idx == 0:
                sentence = templates[attribute_key].format(name=name, attribute=attribute)
            else:
                sentence = templates[attribute_key].format(name=first_name, attribute=attribute)

            # track sentence-level attribute spans
            local_start = sentence.index(attribute) # get idx of first character of attribute
            local_end = local_start + len(attribute) # get idx of first character of attribute

            # assemble
            sentences.append({
                "text": sentence,
                "attribute": attribute,
                "local_span": (local_start, local_end),
                "field": attribute_key
            })

        # construct paragraph and
        # adjust sentence-level attribute spans to paragraph-level attribute spans
        attribute_spans = {}
        paragraph = ""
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

            # sanity check for any misalignment
            start, end = attribute_spans[s["field"]]
            assert paragraph[start:end] == s["attribute"]

        # store language-specific outputs
        biography[f"text_{lang}"] = paragraph
        biography[f"attribute_spans_{lang}"] = attribute_spans

    return biography


if __name__ == "__main__":
    # setup
    LANGUAGES = config["languages"]
    N_MULTIPLICITY = config["N_MULTIPLICITY"] # how many biographies to generate for each person?
    biographies = []

    # generate
    with open("new_persons_all.jsonl", "r", encoding="utf-8") as f:
        persons = [json.loads(line) for line in f]
        total_paragraphs = len(persons) * N_MULTIPLICITY

        with tqdm(total=total_paragraphs) as pbar:
            for person in persons:
                for _ in range(N_MULTIPLICITY):
                    biography = generate_biography(person)
                    biographies.append(biography)
                    pbar.update(1) # update progress bar

    # write list to file as jsonlines
    lang_str = '-'.join(LANGUAGES)
    with open(f"new_biographies_multi{N_MULTIPLICITY}_permute_lang_{lang_str}.jsonl", "w", encoding="utf-8") as f:
        for b in biographies:
            f.write(json.dumps(b) + "\n")
