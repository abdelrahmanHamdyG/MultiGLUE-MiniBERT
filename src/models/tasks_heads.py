
import torch.nn as nn
import torch
import torch.nn.functional as F

class SingleSentenceClassification(nn.Module):
    def __init__(self,hidden_size,num_labels):
        super().__init__()
        self.linear=nn.Linear(hidden_size,num_labels)


    def forward(self,cls_embedding):

        return self.linear(cls_embedding)


class SentencePairRegressionHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear=nn.Linear(hidden_size,1)

    def forward(self, cls_embedding):
        return self.linear(cls_embedding)

class PairWiseTextClassificationHead(nn.Module):
    def __init__(self,hidden_size,num_labels):
        super().__init__()

        self.self_attention=nn.Linear(hidden_size,1)
        self.classification_head=nn.Linear(hidden_size,num_labels)

    def forward(self,sequence_input,attention_mask):

        # sequence input size = (batch,seq_length,hidden_size)

        token_weights=self.self_attention(sequence_input) # (batch,seq_length,1) right ?
        token_weights=token_weights.squeeze(-1)
        token_weights=token_weights.masked_fill(attention_mask==0,-(1e9)) #(batch,seq)


        token_weights= F.softmax(token_weights,dim=1) # now it's ( batch,seq_length)right ?
        token_weights=token_weights.unsqueeze(-1) # so it's (batch,seqlength,1)

        # sequence input is batch, seq_length,hidden_size ,  and token weights is batch,seq length,1 
        # so the output is gonna be of * is (batch,seq,hidden_size)

        new_seq_representation=torch.sum(sequence_input*token_weights , dim=1)
        # and then when I do dim =1 seq will be removed 
        # so the output is ( batch,hidden_size)
        

        output=self.classification_head(new_seq_representation)


        return output

class RelevanceRankingHead(nn.Module):
    def __init__(self,hidden_size):
        super().__init__()

        self.linear=nn.Linear(hidden_size,1)

    def forward(self,x):
        return self.linear(x)
    