import json
import random
import argparse
import time
import numpy as np
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rkv.monkeypatch import replace_qwen3_offloadkv, replace_qwen3_moe_offloadkv


def set_seed(seed):
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

set_seed(42)
# download model: https://huggingface.co/Qwen/Qwen3-8B-AWQ
# model_path = "/mnt/disk2/Qwen3-8B-AWQ"
model_path = "/mnt/disk1/Qwen3-8B"
# model_path = "/mnt/disk2/DeepSeek-R1-Distill-Llama-8B"
# model_path = "/mnt/disk2/Qwen3-30B-A3B-GPTQ-Int4"  # https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4
# model_path = "/mnt/disk1/QuixiAI-Qwen3-30B-A3B-AWQ" # https://huggingface.co/QuixiAI/Qwen3-30B-A3B-AWQ


model_config = {
    "max_support_length": 1024*32,
    "sparse_budget": 4528,
    "chunk_size": 8,
}
# apply monkey patch
replace_qwen3_offloadkv()
# replace_qwen3_moe_offloadkv()

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)

model.eval()
print(model)
print(model.device)
model.config.update(model_config)

# prepare the model input
# prompt = "Give me a short introduction to large language model."

# # # use 1th test case of math.jsonl
# # "answer":"204"
prompt_template = "Problem: {question}\n\n Please reason step by step, and put your final answer within \\boxed{{}}."
example = "Every morning Aya goes for a $9$-kilometer-long walk and stops at a coffee shop afterwards. When she walks at a constant speed of $s$ kilometers per hour, the walk takes her 4 hours, including $t$ minutes spent in the coffee shop. When she walks $s+2$ kilometers per hour, the walk takes her 2 hours and 24 minutes, including $t$ minutes spent in the coffee shop. Suppose Aya walks at $s+\\frac{1}{2}$ kilometers per hour. Find the number of minutes the walk takes her, including the $t$ minutes spent in the coffee shop."
prompt = prompt_template.format(question=example)


messages = [
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
)
# text = "Once upone a time, there "
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

from transformers import TextStreamer
streamer = TextStreamer(tokenizer, skip_prompt=True)

with torch.inference_mode():
    # conduct text completion
    st = time.time()
    generated_ids = model.generate(
        **model_inputs,
        max_length=1024*32,
        streamer=streamer
    )
    end = time.time()
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
print(f"===input length: {len(model_inputs.input_ids[0])}, total output length: {len(output_ids)}, time cost: {end - st} s")
# # parsing thinking content
# try:
#     # rindex finding 151668 (</think>)
#     index = len(output_ids) - output_ids[::-1].index(tokenizer.encode("</think>")[-1])
# except ValueError:
#     index = 0

# thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
# content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

# print("===thinking content:\n", thinking_content)
# print("===content:\n", content)
