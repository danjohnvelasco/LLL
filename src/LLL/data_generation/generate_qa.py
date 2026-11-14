import json
from tqdm import tqdm
from config import config

LANGUAGES = config["languages"]

QUESTION_TEMPLATES = {
    "en": {
        "birthday": "What is the birth date of {name}?",
        "birthcity": "What is the birth city of {name}?",
        "university": "Which university did {name} study?",
        "major": "What major did {name} study?",
        "company_city": "Where did {name} work?",
        "company_name": "What company did {name} work for?"
    },
    "tl": {
        "birthday": "Kailan ipinanganak si {name}?",
        "birthcity": "Saang lungsod ipinanganak si {name}?",
        "university": "Saang unibersidad nag-aral si {name}?",
        "major": "Ano ang kursong pinag-aralan ni {name}?",
        "company_city": "Saang lungsod nagtrabaho si {name}?",
        "company_name": "Saang kumpanya nagtrabaho si {name}?"
    }
}

def generate_qa(person):
    """
    Returns a list of dicts containing {id, name, attribute, question, answer} per person
    """

    # setup
    outputs = []
    attribute_keys = ["birthday", "birthcity", "university", "major", "company_city", "company_name"]

    # get person details
    id = person["id"]
    name = f"{person['first_name']} {person['middle_name']} {person['last_name']}"

    # set answers
    answers = {
        "birthday": f"{person['birthmonth']} {person['birthday']}, {person['birthyear']}",
        "birthcity": f"{person['birthcity']}",
        "university": f"{person['university']}",
        "major": f"{person['major']}",
        "company_city": f"{person['company_city']}",
        "company_name": f"{person['company_name']}"
    }

    # output format: {id, name, attribute, question, answer}
    for lang in LANGUAGES:
        # for training persons, only generate native_language questions.
        # SKIP non-native language questions for train people
        if person["split"] == "train" and lang != person["native_language"]:
            continue

        question_templates = QUESTION_TEMPLATES[lang]

        for attribute_key in attribute_keys:
            output_dict = {
                "id": id,
                "name": name,
                "split": person["split"],
                "native_language": person["native_language"],
                "question_language": lang,
                "attribute": attribute_key,
                "question": question_templates[attribute_key].format(name=name),
                "answer": answers[attribute_key]
            }

            outputs.append(output_dict)

    return outputs


if __name__ == "__main__":
    # setup
    person_qas = []

    # generate
    with open("new_persons_all.jsonl", "r", encoding="utf-8") as f:
        persons = [json.loads(line) for line in f]
        total_persons = len(persons) 
        
        with tqdm(total=total_persons) as pbar:
            for person in persons:
                person_qa_lst = generate_qa(person)
                person_qas += person_qa_lst
                pbar.update(1) # update progress bar


    # sanity check to ensure train and test are truly disjoint
    train_ids = {person["id"] for person in persons if person["split"] == "train"}
    test_ids = {person["id"] for person in persons if person["split"] == "test"}
    assert train_ids.isdisjoint(test_ids)

    # write list to file as jsonlines, separate train and test set
    with open("new_persons_all_qa_train.jsonl", "w", encoding="utf-8") as f_train, \
        open("new_persons_all_qa_test.jsonl", "w", encoding="utf-8") as f_test:

        for row in person_qas:
            if row["split"] == "train":
                f_train.write(json.dumps(row, ensure_ascii=False) + "\n")
            elif row["split"] == "test":
                f_test.write(json.dumps(row, ensure_ascii=False) + "\n")
