import json
import random
import argparse
import time
import numpy as np
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rkv.monkeypatch import replace_llama, replace_qwen2, replace_qwen3, replace_qwen3_moe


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

# enable R-KV
# ====== build compression config ======
compression_config = {
    "method": "rkv",
    "method_config": {
        "budget": 500,
        "window_size": 8,
        "mix_lambda": 0.1,
        "retain_ratio": 0.2,
        "retain_direction": "last",
    },
    "compression": None,
    "update_kv": True
}
model_config = {
    "divide_method": "step_length",
    "divide_length": 128,
    "compression_content": "all",
}
# apply monkey patch
replace_qwen3(compression_config)
# replace_llama(compression_config)
# replace_qwen3_moe(compression_config)

# tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(
    model_path, use_fast=True, padding_side="left"
)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
# model = AutoModelForCausalLM.from_pretrained(
#     model_path,
#     torch_dtype=torch.bfloat16,
#     low_cpu_mem_usage=True,
#     device_map="auto",
#     use_cache=True,
#     attn_implementation="flash_attention_2", # error!!!
# )
model.eval()
print(model)
print(model.device)
# breakpoint()
model.config.update(model_config)
model.newline_token_ids = [
    tokenizer.encode("\n")[-1],
    tokenizer.encode(".\n")[-1],
    tokenizer.encode(")\n")[-1],
    tokenizer.encode("\n\n")[-1],
    tokenizer.encode(".\n\n")[-1],
    tokenizer.encode(")\n\n")[-1],
]

model.after_think_token_ids = [
    tokenizer.encode("</think>")[-1],
]

# prepare the model input
# prompt = "Give me a short introduction to large language model."

# # use 95th test case of math.jsonl
# "answer": "80"
prompt_template = "Problem: {question}\n\n Please reason step by step, and put your final answer within \\boxed{{}}."
example = "In quadrilateral $ABCD$, angle $BAD$ and angle $CDA$ are trisected as shown. What is the degree measure of angle $AFD$?\n\n[asy]\nsize(150);\npair A , B, C, D; A = (0,0); B = (2, 4); C = (7,4); D = (7, -2);\ndraw( (0,0)--(2,4) -- (7,4) -- (7, -2)-- cycle);\nlabel(\"$A$\", A, SW);\nlabel(\"$B$\", B, NW);\nlabel(\"$C$\", C, NE);\nlabel(\"$D$\", D, SE);\npair E, F;\nE = (4.5-.2,1-.2); F = (5, 3);\ndraw(A--E--D); draw(A--F--D);\nlabel(\"$E$\", E, N); label(\"$F$\", F, NW);\ndot(A);dot(B);dot(C);dot(D);dot(E);dot(F);\nlabel(\"$x$\", (1, 1.5), S); label(\"$x$\", (2, 1), S+W); label(\"$x$\", (2, -1), N+N+N+W);\nlabel(\"$y$\", (5.5+.3, .5-.3), S); label(\"$y$\", (6.5+.3, 0)); label(\"$y$\", (5+.5, -1.5+.3));\nlabel(\"$110^{\\circ}$\",(2.5,3.5)); label(\"$100^{\\circ}$\",(6.5-.2,3.5));\n[/asy]"
prompt = prompt_template.format(question=example)


messages = [
    {"role": "user", "content": example}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
)
# print("======text:", text)
# print("======prompt:", prompt)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
# model_inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
# model_inputs = tokenizer(
#     [prompt],
#     padding="longest",
#     return_tensors="pt",
#     add_special_tokens=True,
# ).to(model.device)

from transformers import TextStreamer
streamer = TextStreamer(tokenizer, skip_prompt=True)

with torch.inference_mode():
    # conduct text completion
    st = time.time()
    generated_ids = model.generate(
        **model_inputs,
        max_length=32000,
        streamer=streamer
    )
    end = time.time()
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
print(f"===input length: {len(model_inputs.input_ids[0])}, total output length: {len(output_ids)}, time cost: {end - st} s")
# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(tokenizer.encode("</think>")[-1])
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("===thinking content:\n", thinking_content)
print("===content:\n", content)


# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch

# # model_name = "/mnt/disk2/Qwen3-30B-A3B-GPTQ-Int4"
# # model_name = "/mnt/disk1/AlphaGaO-Qwen3-30B-A3B-GPTQ"
# model_name = "/mnt/disk1/QuixiAI-Qwen3-30B-A3B-AWQ"

# # load the tokenizer and the model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     # torch_dtype="auto",
#     torch_dtype=torch.float16,
#     device_map="auto"
# )
# print(model)
# # breakpoint()
# # prepare the model input
# prompt = "Give me a short introduction to large language model."
# messages = [
#     {"role": "user", "content": prompt}
# ]
# text = tokenizer.apply_chat_template(
#     messages,
#     tokenize=False,
#     add_generation_prompt=True,
#     enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
# )
# model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# # conduct text completion
# generated_ids = model.generate(
#     **model_inputs,
#     max_new_tokens=32768
# )
# output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# # parsing thinking content
# try:
#     # rindex finding 151668 (</think>)
#     index = len(output_ids) - output_ids[::-1].index(151668)
# except ValueError:
#     index = 0

# thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
# content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

# print("thinking content:", thinking_content)
# print("content:", content)
