# LLL

English–Tagalog synthetic biographies, pretraining, and sequential continual pretraining.

## Components

Paths below are relative to `src/LLL/`.

| Component | Function |
|---|---|
| `pretrain.py` | Train on biographies and QA; save checkpoints. |
| `sequential_pretrain.py` | Continue training across tasks; evaluate retention. |
| `sweep_sequential.py` | Run condition × learning-rate sweep. |
| `evaluate_pretrain.py` | Evaluate biography attribute likelihood. |
| `evaluate_finetune.py` | Evaluate QA answer accuracy. |
| `experiment.py` | Build experiment names and paths. |
| `test.py` | Inspect biography counts; uses a hardcoded path. |
| `experiment_configs/base_experiment.yaml` | Legacy pretraining/finetuning settings. |
| `experiment_configs/base_experiment_mixed.yaml` | Biography + QA pretraining settings. |
| `experiment_configs/base_cpt_new_persons.yaml` | Sequential training and sweep settings. |
| `sweep_configs/` | Generated per-run YAML configs. |
| `tokenizers/` | Local Llama tokenizer. |
| `old_experiments/` | Archived experiment configs/results. |
| `data_generation/config.py` | Seed, languages, population sizes, multiplicity. |
| `data_generation/fields/` | Names and attribute values by language. |
| `data_generation/templates/` | Biography templates: `en.py`, `tl.py`; registry: `__init__.py`. |
| `data_generation/generate_persons.py` | Generate initial people. |
| `data_generation/extend_persons.py` | Generate additional unique people. |
| `data_generation/train_test_split.py` | Split people by language into train/test. |
| `data_generation/generate_bios_multilingual.py` | Generate parallel, permuted biographies. |
| `data_generation/generate_qa.py` | Generate bilingual attribute QA. |
| `data_generation/data_augmentation.py` | Apply conditions C1–C5. |
| `data_generation/generate_sequential_tasks.py` | Split biographies into ten tasks. |
| `data_generation/generate_sequential_qa.py` | Match QA to each task's people. |
| `data_generation/generate_person_updates.py` | Change one/two facts for selected people. |
| `data_generation/refill_bios.py` | Rebuild biographies with updated facts. |

Root: `pyproject.toml` defines dependencies; `uv.lock` pins them; `.python-version` pins Python; `.gitignore` excludes generated files.

## Datasets

Datasets may be absent. Generate them using these scripts; use the expected filenames below in `data_generation/`. Match script inputs/outputs or config paths before running.

| Script | Expected filename |
|---|---|
| `generate_persons.py` → `train_test_split.py` | `persons_all.jsonl` |
| `generate_bios_multilingual.py` | `biographies_multi5_permute_lang_en-tl.jsonl` |
| `data_augmentation.py` | `biographies_multi5_permute_lang_en-tl_C5.jsonl` |
| `generate_qa.py` | `persons_all_qa_train.jsonl`, `persons_all_qa_test.jsonl` (split by `split`) |
| `extend_persons.py` → `train_test_split.py` | `new_persons_all.jsonl` |
| `generate_bios_multilingual.py` | `new_biographies_multi5_permute_lang_en-tl.jsonl` |
| `generate_qa.py` | `new_persons_all_qa_all.jsonl` |
| `data_augmentation.py` → `generate_sequential_tasks.py` | `new_biographies_multi5_permute_lang_en-tl_C1_T1.jsonl` … `_T10.jsonl` |
| `generate_sequential_qa.py` | `new_persons_all_qa_all_T1.jsonl` … `_T10.jsonl` |

Current generation defaults use `new_*` names. Initial-population filenames above are placeholders for equivalent generated datasets. Replace `<pretraining-checkpoint-directory>` with your saved checkpoint.

## Commands

Run from the repository root. Requires a CUDA GPU and W&B login (`uv run wandb login`). Set `N_PERSONS=100000` in `data_generation/config.py` for full pretraining (default: 1000).

```bash
# Install dependencies.
uv sync

# Enter data generation directory.
cd src/LLL/data_generation

# Generate initial people (use expected filenames above).
uv run python generate_persons.py

# Split people into train/test.
uv run python train_test_split.py

# Generate multilingual biographies.
uv run python generate_bios_multilingual.py

# Generate attribute QA.
uv run python generate_qa.py

# Generate datasets for conditions C1–C5.
for c in C1 C2 C3 C4 C5; do
  uv run python data_augmentation.py --source_data_path biographies_multi5_permute_lang_en-tl.jsonl --condition "$c"
done

# Pretrain on biographies and QA; save checkpoints.
cd ..
uv run accelerate launch --num_processes 1 pretrain.py --config experiment_configs/base_experiment_mixed.yaml

# Generate additional unique people.
cd data_generation
uv run python extend_persons.py

# Split people into train/test.
uv run python train_test_split.py

# Generate multilingual biographies.
uv run python generate_bios_multilingual.py

# Generate attribute QA.
uv run python generate_qa.py

# Generate datasets for conditions C1–C5.
for c in C1 C2 C3 C4 C5; do
  uv run python data_augmentation.py --source_data_path new_biographies_multi5_permute_lang_en-tl.jsonl --condition "$c"
  # Split this condition into ten tasks.
  uv run python generate_sequential_tasks.py --input_file "new_biographies_multi5_permute_lang_en-tl_${c}.jsonl"
done

# Generate QA for each task.
uv run python generate_sequential_qa.py --biography_file new_biographies_multi5_permute_lang_en-tl_C1.jsonl --qa_file new_persons_all_qa_all.jsonl

# Select the pretrained checkpoint.
cd ..
CHECKPOINT="<pretraining-checkpoint-directory>"

# Continue pretraining across ten tasks.
uv run accelerate launch --num_processes 1 sequential_pretrain.py --config experiment_configs/base_cpt_new_persons.yaml --init-from-checkpoint "$CHECKPOINT"

# Sweep conditions × learning rates (update checkpoint paths first).
uv run python sweep_sequential.py --config experiment_configs/base_cpt_new_persons.yaml
```

Pretraining defaults to C5. For C3/C4, change `data_condition` and `pretrain.train.train_path` in `base_experiment_mixed.yaml`, then repeat pretraining. Set each sweep `init_from_checkpoint` to its matching checkpoint. The sequential config defaults to C1 task paths; change them for another condition. The sweep currently inherits these same task paths for every run; update `sweep_sequential.py` to select condition-specific paths if needed.