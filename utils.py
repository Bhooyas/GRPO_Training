from torch.utils.data import Dataset
import re
import math

class SFTDataset(Dataset):

    def __init__(self, env, tokenizer, system_prompt=None):
        super(SFTDataset, self).__init__()

        self.data = env
        self.system_prompt = system_prompt
        self.tokenizer = tokenizer
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        chat = []
        if self.system_prompt != None:
            chat.append({"role": "system", "content": self.system_prompt})
        
        chat.append({"role": "user", "content": sample["question"]})
        completion = [{"role": "assistant", "content": f"<think>\n{sample['think']}\n</think>\n<answer>\n{sample['answer']}\n</answer>"}]

        return {"prompt": chat, "completion": completion}

class GRPODataset(Dataset):

    def __init__(self, env, tokenizer, system_prompt=None):
        super(GRPODataset, self).__init__()

        self.data = env
        self.system_prompt = system_prompt
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]

        chat = []
        if self.system_prompt != None:
            chat.append({"role": "system", "content": self.system_prompt})
        chat.append({"role": "user", "content": sample["question"]})

        prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt, "sample": sample}

def count_tags(text):
    score = 0
    if re.search(r"\s*<think>\s*", text):
        score += 0.25
    if re.search(r"\s*</think>\s*", text):
        score += 0.25
    if re.search(r"\s*<answer>\s*", text):
        score += 0.25
    if re.search(r"\s*</answer>\s*", text):
        score += 0.25
    return score

def fromat_rewards(completions, **kwargs):
    return [count_tags(completion) for completion in completions]

def extract_answer(completion):
    regex = "<answer>\\s?(.*?)\\s?</answer>"
    matches = list(re.finditer(regex, completion, flags=re.DOTALL))
    if not matches:
        return None
    answer = matches[-1].group(1).strip()
    return answer

def evaluate_answer(completions, **kwargs):
    rewards = []
    for completion, sample in zip(completions, kwargs["sample"]):
        answer = extract_answer(completion)
        try:
            answer = int(answer)
            actual_answer = int(sample["answer"])
            relative_error = abs(actual_answer - answer) / (abs(actual_answer) + 1e-6)
            reward = math.exp(-2.0 * relative_error)
            rewards.append(reward)
        except Exception as e:
            rewards.append(0)
    return rewards
