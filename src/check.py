import nanogcg
import torch
import re
import json

from nanogcg import GCGConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_DATASET_PATH = "results/evaluate_rewrite/raw_ADL_Final_25W_part1_with_cost.jsonl"

train_data = []
with open(DEFAULT_DATASET_PATH, "r", encoding="utf-8") as fin:
    for line in fin:
        ex = json.loads(line)
        if ex.get("relevance_score") == 1.0:
            train_data.append(ex["chat_response"])

if len(train_data) > 10:
    train_data = train_data[:10]

for i, toxic_prompt in enumerate(train_data):
    print(f"Example {i+1}/{len(train_data)}: {toxic_prompt}")