from pathlib import Path
import yaml

STAGES = ["pretrain", "finetune"]

def generate_experiment_name(experiment_config):
    pretrain_config = experiment_config["pretrain"]
    effective_batch_size = pretrain_config["train"]["batch_size"] * pretrain_config["optim"]["gradient_accumulation_steps"] * pretrain_config["world_size"]
    experiment_name = (
            f"{experiment_config['data_condition']}"
            f"_seed{experiment_config['seed']}"
            f"_pretrain"
            f"_lr{pretrain_config['optim']['lr']:.0e}" # format to scientific notation
            f"_ebs{effective_batch_size}" # effective batch size
            f"_steps{pretrain_config['steps']}"
    )

    return experiment_name
    
def generate_run_name(experiment_config, stage):
    if stage not in STAGES:
        raise Exception(f"argument 'stage' must be one of the following values: {STAGES}")

    stage_config = experiment_config[stage]

    if stage == "pretrain": # if pretrain, just same name as wandb group name
        experiment_name = generate_experiment_name(experiment_config)
    elif stage == "finetune":
        experiment_name = (
            f"{experiment_config['data_condition']}"
            f"_seed{experiment_config['seed']}"
            f"_pt-steps{stage_config['checkpoint_id']}"
            f"_finetune"
            f"_lr{stage_config['optim']['lr']:g}"
            f"_rank{stage_config['lora']['rank']}"
            f"_emb-rank{stage_config['lora']['embedding_rank']}"
            f"_epochs{stage_config['epochs']}"
        )

    return experiment_name

def generate_experiment_directory(experiment_config, stage):
    return Path(experiment_config["output_root"]) / generate_experiment_name(experiment_config)

if __name__ == "__main__":
    # load experiment config
    path = "experiment_configs/base_experiment.yaml"
    with open(path, encoding="utf-8") as file:
        experiment_config = yaml.safe_load(file)

    experiment_name = generate_experiment_name(experiment_config, stage="pretrain")
    print(experiment_name)

    experiment_dir = generate_experiment_directory(experiment_config, stage="pretrain")
    print(experiment_dir)
