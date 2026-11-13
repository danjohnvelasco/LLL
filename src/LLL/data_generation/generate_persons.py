import random
from tqdm import tqdm
import json
from calendar import month_name
from pathlib import Path
from config import config

# predefined values
LANGUAGES = config["languages"]
N_PERSONS = config["N_PERSONS"]

FIELDS = {
    language: {
        path.stem: path.read_text(encoding="utf-8").splitlines()
        for path in (Path("fields") / language).glob("*.txt")
    }
    for language in LANGUAGES
}

# track sampled full names for rejection sampling
# ensure unique full names
FULL_NAMES = set()

# store all persons here
PERSONS = []

def generate_person(language):
    # get language-specific facts/attributes
    fields = FIELDS[language]

    # sample facts uniformly, independently
    first_name, middle_name, last_name = generate_unique_fullname(fields)
    birthcity = random.choice(fields["city"])
    birthyear, birthmonth, birthday = generate_birthdate_yyyymmdd()
    university = random.choice(fields["university"])
    major = random.choice(fields["major"])
    job = random.choice(fields["job"])
    company_and_city = random.choice(fields["company"]).split("; ") # company city is tied to name that's why it is formatted as "companyname; companycity"
    company_name = company_and_city[0]
    company_city = company_and_city[1]

    return {
        "first_name": first_name,
        "middle_name": middle_name,
        "last_name": last_name,
        "birthcity": birthcity,
        "birthyear": birthyear,
        "birthmonth": birthmonth,
        "birthday": birthday,
        "university": university,
        "major": major,
        "job": job,
        "company_name": company_name,
        "company_city": company_city,
        "native_language": language
    }

def generate_fullname(fields):
    # sample
    first_name = random.choice(fields["first_name"])
    middle_name = random.choice(fields["middle_name"])
    last_name = random.choice(fields["last_name"])

    # concat
    full_name = f"{first_name} {middle_name} {last_name}"

    return full_name, first_name, middle_name, last_name

def generate_unique_fullname(fields):
    """
    Generates full name indefinitely until it finds a unique name that is not in the set
    """
    while True:
        # generate full name
        full_name, first_name, middle_name, last_name = generate_fullname(fields)

        # ensure unique full names
        if full_name not in FULL_NAMES:
            FULL_NAMES.add(full_name)
            return first_name, middle_name, last_name

def generate_birthdate_yyyymmdd():
    """
    200 years, 12 months, 28 days
    """
    year = random.randint(1900, 2099)
    month = month_name[random.randint(1, 12)]
    day = random.randint(1, 28)
    return year, month, day


if __name__ == "__main__":
    if N_PERSONS % len(LANGUAGES) != 0:
        raise ValueError("Person count must divide evenly across languages.")

    # sanity check, manually check if len match txt file number of lines
    print("============================")
    for language in LANGUAGES:
        print(f"LANGUAGE: {language}")
        fields = FIELDS[language]
        print(f"{len(fields["city"])=}")
        print(f"{len(fields["company"])=}")
        print(f"{len(fields["major"])=}")
        print(f"{len(fields["first_name"])=}")
        print(f"{len(fields["middle_name"])=}")
        print(f"{len(fields["last_name"])=}")
        print(f"{len(fields["university"])=}")
        print(f"{len(fields["job"])=}")
        print("============================")

    # generate person
    for i in tqdm(range(N_PERSONS)):
        language = LANGUAGES[i % len(LANGUAGES)] # cycle through language idx
        person = generate_person(language)
        person["id"] = i + 1
        PERSONS.append(person)
    
    # write list to file as jsonlines
    with open("persons.jsonl", "w", encoding="utf-8") as f:
        for p in PERSONS:
            f.write(json.dumps(p) + "\n")
