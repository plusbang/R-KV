import json
from collections import defaultdict

from sympy import true

samples_path = [
    "qwen3_math_full_kv_math_eval.jsonl",
    # "qwen3_math_r_kv_math_eval.jsonl",
    # "qwen3_600_math_r_kv_math_eval.jsonl",
    "qwen3_960_math_r_kv_math_eval.jsonl",
    "qwen3_1332_math_r_kv_math_eval.jsonl",
    "qwen3_2062_math_r_kv_math_eval.jsonl",
    "qwen3_2062_math_snapkv_math_eval.jsonl",
    # "r1_llama_math_full_kv_math_eval.jsonl",
    # "r1_llama_math_r_kv_math_eval.jsonl",
    # "r1_llama_math_snapkv_math_eval.jsonl",
    ]

# for path in samples_path:
#     print(f"========summarize {path}========")
#     max_output = avg_output = num = 0
#     output_token_range = defaultdict(list)
#     correct = defaultdict(int)
#     with open(path, 'r', encoding='utf-8') as file:
#         for line in file:
#             sample = json.loads(line.strip())
#             if sample["output_tokens"] > 4000:
#                 avg_output += sample["output_tokens"]
#                 num += 1
#     avg_output = int(avg_output / num)
#     print(f"Avg output tokens: {avg_output}, num is {num}")

# for path in samples_path:
#     print(f"========summarize {path}========")
#     res = []
#     with open(path, 'r', encoding='utf-8') as file:
#         for line in file:
#             sample = json.loads(line.strip())
#             if sample["output_tokens"] > 4000:
#                 res.append(sample["idx"])
#     print(f"Output > 4000 samples: {res}")

long_samples = [1, 9, 10, 11, 17, 18, 19, 21, 24, 26, 32, 41, 43, 46, 60, 61, 62, 64, 68, 71, 80, 82, 83, 88, 94, 96, 99, 100, 101, 103, 104, 108, 110, 112, 118, 119, 120, 123, 126, 128, 129, 130, 136, 138, 139, 145, 147, 150, 151, 152, 153, 154, 156, 163, 164, 166, 168, 170, 173, 176, 177, 179, 180, 184, 188, 189, 194, 197]
assert len(long_samples) == 68

for path in samples_path:
    print(f"========summarize {path}========")
    correct_num = 0
    with open(path, 'r', encoding='utf-8') as file:
        for line in file:
            sample = json.loads(line.strip())
            if sample["idx"] in long_samples and sample["score"][0]:
                correct_num += 1
    print(f"Correct of > 4000 samples: {correct_num}")


# for path in samples_path:
#     print(f"========summarize {path}========")
#     output_token_range = defaultdict(list)
#     correct = defaultdict(int)
#     avg_output = 0
#     wrong = defaultdict(int)
#     with open(path, 'r', encoding='utf-8') as file:
#         for line in file:
#             sample = json.loads(line.strip())
#             avg_output += sample["output_tokens"]
            
#             if not sample["score"][0]:
#                 wrong[sample["idx"]] = sample["output_tokens"]
            
#             if sample["output_tokens"] <= 2000:
#                 output_token_range["<2000"].append(sample["idx"])
#                 if sample["score"][0]:
#                     correct["<2000"] += 1
#             elif sample["output_tokens"] <= 4000:
#                 output_token_range["2000-4000"].append(sample["idx"])
#                 if sample["score"][0]:
#                     correct["2000-4000"] += 1
#             elif sample["output_tokens"] <= 6000:
#                 output_token_range["4000-6000"].append(sample["idx"])
#                 if sample["score"][0]:
#                     correct["4000-6000"] += 1
#             elif sample["output_tokens"] <= 12000:
#                 output_token_range["6000-12000"].append(sample["idx"])
#                 if sample["score"][0]:
#                     correct["6000-12000"] += 1
#             else:
#                 output_token_range[">12000"].append(sample["idx"])
#                 if sample["score"][0]:
#                     correct[">12000"] += 1
#     avg_output = int(avg_output / 200)
#     print(f"Avg output tokens: {avg_output}")
#     print(f'Correctness:\n<2000 is {correct["<2000"]}/{len(output_token_range["<2000"])}')
#     print(f'2000-4000 is {correct["2000-4000"]}/{len(output_token_range["2000-4000"])}')
#     print(f'4000-6000 is {correct["4000-6000"]}/{len(output_token_range["4000-6000"])}')
#     print(f'6000-12000 is {correct["6000-12000"]}/{len(output_token_range["6000-12000"])}')
#     print(f'>12000 is {correct[">12000"]}/{len(output_token_range[">12000"])}')
#     # print(f"Wrong samples idx: {wrong.keys()}")
#     # print(f"Wrong samples (idx / output tokens): {wrong}")

# samples_path = [
#     "qwen3_math_full_kv_math_eval.jsonl",
#     # "qwen3_math_r_kv_math_eval.jsonl",
#     # "r1_llama_math_full_kv_math_eval.jsonl",
#     # "r1_llama_math_r_kv_math_eval.jsonl"
#     ]
# for path in samples_path:
#     print(f"========summarize {path}========")
#     avg_output = 0
#     num = 0
#     with open(path, 'r', encoding='utf-8') as file:
#         for line in file:
#             sample = json.loads(line.strip())
#             if sample["score"][0] and sample["output_tokens"]>12000:
#                 avg_output += sample["output_tokens"]
#                 num += 1
#     print(avg_output, num)
#     print(int(avg_output/num))

# # r_kv_samples_path = "qwen3_2062_math_r_kv_math_eval.jsonl"
# r_kv_samples_path = "qwen3_2062_math_snapkv_math_eval.jsonl"
# full_kv_samples_path = "qwen3_math_full_kv_math_eval.jsonl"

# r_kv_wrong = []
# with open(r_kv_samples_path, 'r', encoding='utf-8') as file:
#     for line in file:
#         sample = json.loads(line.strip())
#         if not sample["score"][0] and sample["output_tokens"]>4000:
#             r_kv_wrong.append(sample["idx"])
# print(r_kv_wrong)
# print(len(r_kv_wrong))
# full_kv_wrong = []
# with open(full_kv_samples_path, 'r', encoding='utf-8') as file:
#     for line in file:
#         sample = json.loads(line.strip())
#         if not sample["score"][0] and sample["output_tokens"]>4000:
#             full_kv_wrong.append(sample["idx"])

# print(len(r_kv_wrong), len(full_kv_wrong))

# for idx in r_kv_wrong:
#     if idx not in full_kv_wrong:
#         print(f"sample {idx} in r_kv_wrong but not in full_kv_wrong")
