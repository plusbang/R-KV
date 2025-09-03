from collections import defaultdict
import datasets
import json

dataset = datasets.load_dataset('TIGER-Lab/MMLU-Pro')

# categories = ['computer science', 'math', 'chemistry', 'engineering', 'law', 'biology',
#               'health', 'physics', 'business', 'philosophy', 'economics', 'other',
#               'psychology', 'history']
category_samples = defaultdict(int)
exclude_list = ['math']

path = "/home/arda/binbin/R-KV/data/mmlu_pro.jsonl"
dump_samples = []

for d in dataset['validation']:
    if d['category'] not in exclude_list:
        category_samples[d['category']] += 1
        if category_samples[d['category']] >= 5:
            exclude_list.append(d['category'])
        dump_samples.append(d)

with open(path, "w", encoding="utf-8") as f:
    for sample in dump_samples:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
