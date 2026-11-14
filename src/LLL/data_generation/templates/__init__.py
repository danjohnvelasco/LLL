from .en import TEMPLATES as EN
from .tl import TEMPLATES as TL

TEMPLATES = {
    "en": EN,
    "tl": TL,
}

# Check that every language has the same attributes and template counts.
reference = TEMPLATES["en"]

for language, attributes in TEMPLATES.items():
    if attributes.keys() != reference.keys():
        raise ValueError(f"Attribute mismatch for language: {language}")

    for attribute, sentences in attributes.items():
        if len(sentences) != len(reference[attribute]):
            raise ValueError(f"Template count mismatch: {language}/{attribute}")