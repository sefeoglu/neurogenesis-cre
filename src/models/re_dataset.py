import json
import os

import torch
from torch.utils.data import Dataset


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_json(data, path):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def data_preparation(data):
    data_prepared = []
    for item in data:
        sentence = item["sentence"]
        entity1 = item["subject"]
        entity2 = item["object"]
        relation = item["relation"]

        sentence_e1 = sentence.replace(entity1, f"[E1]{entity1}[/E1]", 1)
        sentence_e2 = sentence_e1.replace(entity2, f"[E2]{entity2}[/E2]", 1)
        data_prepared.append({
            "sentence": "[CLS] " + sentence_e2,
            "relation": relation,
            "e1": entity1,
            "e2": entity2,
        })
    return data_prepared


class RelationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
        }


