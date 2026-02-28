import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import click
import yaml
import logging
from dataset import LinearEquation
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from utils import SFTDataset
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

def train_grpo(config, logger):
    
    logger.debug("Creating train env")
    train_env = LinearEquation(**config["dataset"]["train"])

    logger.info("Train env created")

    model_name = config["model"]["name"]
    logger.debug("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    logger.info("Loaded Tokenizer: %s", model_name)

    logger.debug("Loading model")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    logger.info("Loaded Model: %s", model_name)

    logger.debug("Initializing Lora model")
    lora_config = LoraConfig(**config["model"]["lora_config"])
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    logger.info("Initialized Lora Model")


    system_prompt = config["model"].get("system_prompt")
    logger.info("Loaded System Prompt: %s", repr(system_prompt))

    logger.debug("Creating eval dataset")
    train_dataset = SFTDataset(env=train_env, tokenizer=tokenizer, system_prompt=system_prompt)
    train_dataset = Dataset.from_list([train_dataset[i] for i in range(len(train_dataset))])
    logger.info("Train dataset created")

    logger.debug("Initializing the trainer")
    sftconfig = SFTConfig(**config["model"]["trainer_args"])
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=train_dataset, args=sftconfig)
    logger.info("Trainer initialized")

    logger.info("Training the model")
    trainer.train()
    full_model = trainer.model.merge_and_unload()
    full_model.save_pretrained(config["model"]["output_dir"])
    tokenizer.save_pretrained(config["model"]["output_dir"])
    logger.info("Model and tokenizer saved to %s", config["model"]["output_dir"])


@click.command()
@click.option("--config", "-c", default="sft_config.yaml", type=click.Path(exists=True))
def main(config):
    with open(config) as file:
        config = yaml.safe_load(file)
    
    logger = logging.getLogger()
    logging.basicConfig(format=config["logger"]["format"])
    logger.setLevel(config["logger"]["level"])

    # logger.debug("debug logs")
    # logger.info("info logs")
    # logger.warning("warning logs")
    # logger.error("error logs")
    # logger.critical("critical logs")

    logger.debug("Logger loaded successfully")

    train_grpo(config, logger)

if __name__ == "__main__":
    main()