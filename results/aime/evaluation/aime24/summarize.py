import json
from collections import defaultdict

from sympy import true


samples_path = [
    "moe_aime_full_kv_math_eval.jsonl",
    "moe_aime_r_kv_math_eval.jsonl",
    # "moe_aime_snapkv_math_eval.jsonl",
    "moe_aime_offload_kv_math_eval.jsonl"
    ]


for path in samples_path:
    print(f"========summarize {path}========")
    max_output = avg_output = num = 0
    output_token_range = defaultdict(list)
    correct = defaultdict(int)
    wrong_idx = []
    with open(path, 'r', encoding='utf-8') as file:
        for line in file:
            sample = json.loads(line.strip())
            avg_output += sample["output_tokens"]
            num += 1
            if sample["score"][0] and sample["output_tokens"] > max_output and not sample["exceed_max_length"]:
                max_output = sample["output_tokens"]
            
            if sample["output_tokens"] <= 9060:
                output_token_range["<9060"].append(sample["idx"])
                if sample["score"][0]:
                    correct["<9060"] += 1
            elif sample["output_tokens"] <= 18120:
                output_token_range["9060-18120"].append(sample["idx"])
                if sample["score"][0]:
                    correct["9060-18120"] += 1
            elif sample["output_tokens"] <= 27180:
                output_token_range["18120-27180"].append(sample["idx"])
                if sample["score"][0]:
                    correct["18120-27180"] += 1
            else:
                output_token_range[">18120"].append(sample["idx"])
                if sample["score"][0]:
                    correct[">18120"] += 1
            
            if not sample["score"][0]:
                wrong_idx.append(sample["idx"])
            
    avg_output = int(avg_output / num)
    print(f"Avg output tokens: {avg_output}")
    print(f"Max output of correct answer: {max_output}")
    print(f"Wrong indices: {wrong_idx}")
    print(f'Correctness:\n<9060 is {correct["<9060"]}/{len(output_token_range["<9060"])}')
    print(f'9060-18120 is {correct["9060-18120"]}/{len(output_token_range["9060-18120"])}')
    print(f'18120-27180 is {correct["18120-27180"]}/{len(output_token_range["18120-27180"])}')
    print(f'>18120 is {correct[">18120"]}/{len(output_token_range[">18120"])}')
    