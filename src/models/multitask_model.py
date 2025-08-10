import torch.nn as nn
from src.models.base_encoder import bert_encoder
from src.models.tasks_heads import SentencePairRegressionHead,SingleSentenceClassification,PairWiseTextClassificationHead,RelevanceRankingHead

hidden_size=256
class MultiTaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert=bert_encoder()
        self.models=nn.ModuleDict({
            "SST":SingleSentenceClassification(hidden_size,3),
            "STSB":SentencePairRegressionHead(hidden_size),
            "PTC":PairWiseTextClassificationHead(hidden_size,3),
            "RR":RelevanceRankingHead(hidden_size)
        })
    def forward(self,inputs,task,attention_mask, token_type_ids=None):

        # print(f"task is {task}")
        
        embeddings=self.bert(inputs,attention_mask,token_type_ids)
        
        if task=="PTC":
            return self.models[task](embeddings,attention_mask)
        else:
            return self.models[task](embeddings[:,0,:])
    