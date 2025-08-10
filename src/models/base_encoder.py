from transformers import AutoTokenizer, AutoModel
import torch.nn as nn
# model_name = "prajjwal1/bert-mini"

# model = AutoModel.from_pretrained(model_name)
# tokenizer=AutoTokenizer.from_pretrained(model_name)


# text="I am fine "
# text2="I am good"

# inputs=tokenizer(text,text2,return_tensors="pt",max_length=110,truncation=True)
# print(f"input are {inputs}")

# outputs=model(**inputs)
# print("**************\n\n")
# print(outputs.last_hidden_state.shape)
# print("**************\n\n")
# print(outputs.pooler_output.shape)



class bert_encoder(nn.Module):
    def __init__(self, model_name="prajjwal1/bert-mini"):
        super().__init__()
        self.bert=AutoModel.from_pretrained(model_name)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        return outputs.last_hidden_state  
