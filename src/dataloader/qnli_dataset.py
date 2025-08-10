import torch
import torch.nn as nn 
from datasets import load_dataset
from  torch.utils.data import DataLoader,Dataset
class QNLIRankingDataset(Dataset):
    def __init__(self,split,tokenizer,max_length):
        self.tokenizer=tokenizer
        self.max_length=max_length
        ds=load_dataset("glue","qnli")[split]


        grouped={}
        for dp in ds:
            q=dp["question"]
            if q not in grouped:
                grouped[q]=[]
            grouped[q].append(dp)
        
        
        self.samples=[]

        for key, values in grouped.items():
            positives=[p for p in values if p["label"]==1]
            negatives=[p for p in values if p["label"]==0]
            if len(positives)==0:
                continue
            
            for neg in negatives:
                self.samples.append((positives[0],neg))
            

    def __getitem__(self, index):
        pos,neg=self.samples[index]

        def encode(q,a):

            encoded=self.tokenizer(
                q,a,max_length=self.max_length,return_tensors="pt",truncation=True,
                        padding="max_length",
            )

            return {key:values.squeeze(0) for key,values in encoded.items() }
        
        pos_ex=encode(pos["question"],pos["sentence"])
        neg_ex=encode(neg["question"],neg["sentence"])

        return pos_ex,neg_ex
    
    def __len__(self):
        return len(self.samples)


        

