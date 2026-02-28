import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ["TRANSFORMERS_VERBOSITY"] = "error"


import click
import yaml
import logging
from dataset import LinearEquation
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import extract_answer
import torch
import math

def evaluate(config, logger):
    
    logger.debug("Creating train env")
    data = list(LinearEquation(**config["dataset"]))
    logger.info("Eval env created")

    batch_size = config["batch_size"]
    logger.info("Batch Size: %s", batch_size)

    system_prompt = config["model"].get("system_prompt")
    logger.info("Loaded System Prompt: %s", repr(system_prompt))
    
    num_batches = math.ceil(len(data) / batch_size)

    for model_name in config["model"]["names"]:
        total_correct = 0
        logger.debug("Loading tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        logger.info("Loaded Tokenizer: %s", model_name)

        logger.debug("Loading model")
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()
        logger.info("Loaded Model: %s", model_name)

        texts = []
        answers = []
    
        for i in data:
            chat = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": i["question"]}
            ]
            text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            texts.append(text)

            answers.append(str(i["answer"]))

        for i in range(num_batches):
            batch_texts = texts[i * batch_size:(i + 1) * batch_size]
            batch_answers = answers[i * batch_size:(i + 1) * batch_size]
        
            model_inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, padding_side="left").to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(**model_inputs, max_new_tokens=128, do_sample=False, use_cache=True)

            responses = tokenizer.batch_decode(generated_ids[:, model_inputs.input_ids.shape[1]:], skip_special_tokens=True)

            for response, gold in zip(responses, batch_answers):
                if extract_answer(response) == gold:
                    total_correct += 1
        
        logger.info(f"{model_name}: {total_correct}/{len(data)}")
        del model
        del tokenizer
        torch.cuda.empty_cache()

@click.command()
@click.option("--config", "-c", default="evaluate_config.yaml", type=click.Path(exists=True))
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

    evaluate(config, logger)

if __name__ == "__main__":
    main()