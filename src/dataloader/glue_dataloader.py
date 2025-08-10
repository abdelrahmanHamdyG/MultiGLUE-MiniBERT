# dataloader/glue_dataloader.py

from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch
from src.dataloader.qnli_dataset import QNLIRankingDataset



class GlueDataLoader:
    def __init__(self, model_name="prajjwal1/bert-mini", max_len=128, batch_size=32):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len
        self.batch_size = batch_size

    def tokenize_sst(self, example):
        return self.tokenizer(example["sentence"], padding="max_length", truncation=True, max_length=self.max_len)

    def tokenize_stsb(self, example):
        return self.tokenizer(example["sentence1"], example["sentence2"], padding="max_length", truncation=True, max_length=self.max_len)

    def tokenize_mnli(self, example):
        return self.tokenizer(example["premise"], example["hypothesis"], padding="max_length", truncation=True, max_length=self.max_len)

    def tokenize_qnli(self, example):
        return self.tokenizer(example["question"], example["sentence"], padding="max_length", truncation=True, max_length=self.max_len)

    def load_dataset(self, name, split="train"):
        if name == "sst2":
            dataset = load_dataset("glue", "sst2")[split]
            dataset = dataset.map(self.tokenize_sst)
        elif name == "stsb":
            dataset = load_dataset("glue", "stsb")[split]
            dataset = dataset.map(self.tokenize_stsb)
        elif name == "mnli":
            dataset = load_dataset("glue", "mnli")[split]
            dataset = dataset.map(self.tokenize_mnli)
        elif name == "qnli":
            dataset = load_dataset("glue", "qnli")[split]
            dataset = dataset.map(self.tokenize_qnli)
        else:
            raise ValueError("Invalid dataset name")

        
        dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
        return dataset

    def get_dataloader(self, name, split="train"):
        dataset = self.load_dataset(name, split)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True if split == "train" else False)

    def get_qnli_dataloader(self,split):
        dataset=QNLIRankingDataset(split,self.tokenizer,self.max_len)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True if split == "train" else False) 
