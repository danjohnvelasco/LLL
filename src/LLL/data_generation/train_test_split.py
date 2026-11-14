import pandas as pd
import numpy as np
from config import config

LANGUAGES = config["languages"]
df = pd.read_json("new_persons.jsonl", lines=True)

train = []
test = []

for lang in LANGUAGES:
    # get subset per language
    df_lang_subset = df.loc[df["native_language"] == lang]

    # Shuffle and split unique IDs
    ids = np.random.default_rng(42).permutation(df_lang_subset["id"].unique())
    mid = len(ids) // len(LANGUAGES) # split equally by number of languages

    train_df_lang_subset = df_lang_subset[df_lang_subset["id"].isin(ids[:mid])]
    test_df_lang_subset = df_lang_subset[df_lang_subset["id"].isin(ids[mid:])]

    train.append(train_df_lang_subset)
    test.append(test_df_lang_subset)


# Combine to one dataframe by split
train_df = pd.concat(train)
test_df = pd.concat(test)

# Add split metadata column
train_df["split"] = "train"
test_df["split"] = "test"

# Combine splits to one dataframe
combined_df = pd.concat([train_df, test_df])

# Save as JSONL
train_df.to_json("new_persons_train.jsonl", orient="records", lines=True, force_ascii=False)
test_df.to_json("new_persons_test.jsonl", orient="records", lines=True, force_ascii=False)
combined_df.to_json("new_persons_all.jsonl", orient="records", lines=True, force_ascii=False)