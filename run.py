import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import click
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = """You are an AI assistant.
Solve the user's question and produce your output in exactly this format:
<think>
Reasoning process.
</think>
<answer>
Final answer only.
</answer>
Do not explain your reasoning inside the answer tags, provide only the final answer.
"""

def generate_response(message, history):
    chat = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message}
    ]
    print(message)
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id)

    response = tokenizer.decode(generated_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return  f"```\n{response.strip()}\n```"

@click.command()
@click.option("--model-name", required=True, help="Path to your fine-tuned model")
def main(model_name):
    global tokenizer, model
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

    gr.ChatInterface(
        fn=generate_response,
        title=model_name,
        description="GRPO Fine-tuned LLM running locally"
    ).launch()

if __name__ == "__main__":
    main()