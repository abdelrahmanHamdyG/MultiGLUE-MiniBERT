import torch.nn as nn
import torch 
import torch.nn.functional as F
import time
from torch.utils.data import DataLoader,Dataset
import random
from collections import defaultdict
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from src.dataloader.glue_dataloader import GlueDataLoader
from src.dataloader.qnli_dataset import QNLIRankingDataset
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

import json
import os

from src.models.multitask_model import MultiTaskModel
from torch.optim import AdamW


ce_loss=nn.CrossEntropyLoss()
mse_loss=nn.MSELoss()




def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    
def move_batch_to_device(batch, device):
    
    if isinstance(batch, tuple) or isinstance(batch, list):
        pos, neg = batch
        pos = {k: v.to(device) for k, v in pos.items()}
        neg = {k: v.to(device) for k, v in neg.items()}
        return pos, neg
    elif isinstance(batch, dict):
        return {k: v.to(device) for k, v in batch.items()}
 

class MultiTaskTrainer():
    def __init__(self,model,train_dataloaders,eval_dataloaders,epochs,
        lr=5e-5,
        weight_decay=0.0,
        max_grad_norm=1.0,
        save_dir="checkpoints",
        warmup_proportion=0.1):

        self.model=model
        self.train_dataloaders=train_dataloaders
        self.eval_dataloaders=eval_dataloaders
        self.epochs=epochs
        self.optimizer=None
        self.weight_decay=weight_decay
        self.max_grad_norm=max_grad_norm
        self.save_dir=save_dir
        self.warmup_proportion=warmup_proportion
        self.lr=lr
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        print(self.device)

        os.makedirs(self.save_dir, exist_ok=True)
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        self.optimizer = AdamW(optimizer_grouped_parameters, lr=lr)
        self.num_batches_per_epoch = sum(len(dl) for dl in train_dataloaders.values())
        self.total_steps = self.num_batches_per_epoch * self.epochs
        self.warmup_steps = int(self.total_steps * warmup_proportion)
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, num_warmup_steps=self.warmup_steps, num_training_steps=self.total_steps)
        self.model.to(self.device)
        self.eval_history = defaultdict(list)

        set_seed(42)

    
    def _RR_loss(self,pos,neg):

        return -F.logsigmoid(pos- neg).mean()


    

    def _make_task_schedule(self):

        tasks=[]
        for k,value in self.train_dataloaders.items():
            tasks.extend([k]*len(value))
        
        random.shuffle(tasks)
        return tasks
                   
    def evaluate(self):
        self.model.eval()
        metrics = {}
        with torch.no_grad():
            for task, dataloader in self.eval_dataloaders.items():
                total_loss = 0.0
                total_correct = 0
                total_samples = 0

                if task == "RR":
                    # RR evaluation: compare positive and negative scores
                    for pos_batch, neg_batch in dataloader:
                        pos_batch = move_batch_to_device(pos_batch, self.device)
                        neg_batch = move_batch_to_device(neg_batch, self.device)
                        
                        pos_token_type_ids = pos_batch.get("token_type_ids")
                        neg_token_type_ids = neg_batch.get("token_type_ids")
                        
                        pos_scores = self.model(pos_batch["input_ids"], task, pos_batch["attention_mask"], pos_token_type_ids).view(-1)
                        neg_scores = self.model(neg_batch["input_ids"], task, neg_batch["attention_mask"], neg_token_type_ids).view(-1)

                        # Compute loss
                        loss = self._RR_loss(pos_scores, neg_scores)
                        batch_size = pos_scores.size(0)
                        total_loss += loss.item() * batch_size

                        # Compute accuracy: how many times pos > neg
                        correct = (pos_scores > neg_scores).sum().item()
                        total_correct += correct
                        total_samples += batch_size

                    avg_loss = total_loss / max(1, total_samples)
                    accuracy = total_correct / max(1, total_samples)
                    metrics[task] = {"loss": avg_loss, "accuracy": accuracy}
                
                else:
                    # your existing evaluation for other tasks
                    total_count = 0
                    for batch in dataloader:
                        batch = move_batch_to_device(batch, self.device)
                        labels = batch["label"]
                        token_type_ids = batch.get("token_type_ids", None)
                        output = self.model(batch["input_ids"], task, batch["attention_mask"], token_type_ids)

                        if task == "STSB":
                            output = output.view(-1)
                            loss = mse_loss(output, labels)
                        else:
                            loss = ce_loss(output, labels)

                        batch_size = labels.size(0)
                        total_loss += loss.item() * batch_size
                        total_count += batch_size

                    avg_loss = total_loss / max(1, total_count)
                    metrics[task] = {"loss": avg_loss}

        self.model.train()
        return metrics

    def log_and_plot_metrics(self, epoch, metrics):
        # Log to console
        print(f"\nEvaluation results at epoch {epoch}:")
        for task, res in metrics.items():
            if task == "RR":
                print(f"  {task}: Loss={res['loss']:.4f} | Accuracy={res['accuracy']:.4f}")
            else:
                print(f"  {task}: Loss={res['loss']:.4f}")

            # Save metrics for plotting
            for metric_name, value in res.items():
                self.eval_history[(task, metric_name)].append((epoch, value))

        # Save metrics to file
        os.makedirs("logs", exist_ok=True)
        with open(f"logs/eval_metrics_epoch{epoch}.json", "w") as f:
            json.dump(metrics, f, indent=4)

        # Plot all tracked metrics
        for (task, metric_name), values in self.eval_history.items():
            epochs, vals = zip(*values)
            plt.figure()
            plt.plot(epochs, vals, marker='o')
            plt.title(f"{task} {metric_name} over epochs")
            plt.xlabel("Epoch")
            plt.ylabel(metric_name)
            plt.grid(True)
            plt.savefig(f"logs/{task}_{metric_name}_plot.png")
            plt.close()


    def train(self):


        global_step=0
        

        for epoch in range(self.epochs):
            self.model.train()
            epoch_start=time.time()
            running_loss=defaultdict(float)
            running_count=defaultdict(int)

            epoch_list=self._make_task_schedule()

            iters={k:iter(value) for k,value in self.train_dataloaders.items()}

            for cur_task in epoch_list:
                
                self.optimizer.zero_grad()
                                
                curBatch=next(iters[cur_task])
                curBatch=move_batch_to_device(curBatch,self.device)
                if cur_task=="RR":
                    pos_ex,neg_ex=curBatch
                    pos_token_type_ids = pos_ex.get("token_type_ids")
                    neg_token_type_ids = neg_ex.get("token_type_ids")
                    pos_output=self.model(pos_ex["input_ids"],cur_task,pos_ex["attention_mask"],pos_token_type_ids).view(-1)
                    neg_output=self.model(neg_ex["input_ids"],cur_task,neg_ex["attention_mask"],neg_token_type_ids).view(-1)
                    loss=self._RR_loss(pos_output,neg_output)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    bsz = pos_ex["input_ids"].size(0)  
                    running_loss[cur_task]+=loss.item()*bsz
                    running_count[cur_task]+=bsz


                else:
                    labels=curBatch["label"].view(-1)
                    token_type_ids=None
                    if "token_type_ids" in curBatch:
                        token_type_ids=curBatch["token_type_ids"]
                    if cur_task=="SST":
                        output=self.model(curBatch["input_ids"],cur_task,curBatch["attention_mask"],token_type_ids)
                        output=output.squeeze(1)
                        loss=ce_loss(output,labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        bsz = curBatch["input_ids"].size(0)  
                        running_loss[cur_task]+=loss.item()*bsz
                        running_count[cur_task]+=bsz

                    if cur_task=="STSB":
                        output=self.model(curBatch["input_ids"],cur_task,curBatch["attention_mask"],token_type_ids)
                        output=output.view(-1)
                        loss=mse_loss(output,labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        bsz = curBatch["input_ids"].size(0)  
                        running_loss[cur_task]+=loss.item()*bsz
                        running_count[cur_task]+=bsz
                        
                    
                    if cur_task=="PTC":
                        output=self.model(curBatch["input_ids"],cur_task,curBatch["attention_mask"],token_type_ids)
                        loss=ce_loss(output,labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        bsz = curBatch["input_ids"].size(0)  
                        running_loss[cur_task]+=loss.item()*bsz
                        running_count[cur_task]+=bsz
            
                
                    
                self.optimizer.step()

                self.scheduler.step()
                global_step += 1

                # logging
                if global_step % 500 == 0:
                    # print aggregated losses
                    status = f"Epoch {epoch} Step {global_step}/{self.total_steps} | "
                    for k in running_loss:
                        avg = running_loss[k] / max(1, running_count[k])

                        status += f"{k}: {avg:.4f} | "
                    print(status)
            
            if self.eval_dataloaders is not None  :
                metrics = self.evaluate()
                self.log_and_plot_metrics(epoch+1, metrics)

            

            epoch_time=time.time()-epoch_start
            print(f"Epoch {epoch} finished in {epoch_time:.1f}s")

            ckpt_path = os.path.join(self.save_dir, f"mt_dnn_epoch{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "global_step": global_step
            }, ckpt_path)
            print(f"Saved checkpoint {ckpt_path}")

    def other_eval(self, checkpoint_path):
    # Load model weights
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.to(self.device)
        self.model.eval()

        metrics = {}

        with torch.no_grad():
            for task, dataloader in self.eval_dataloaders.items():
                all_preds = []
                all_labels = []
                total_loss = 0.0
                total_samples = 0

                for batch in dataloader:
                    batch = move_batch_to_device(batch, self.device)
                    labels = batch["label"]
                    token_type_ids = batch.get("token_type_ids", None)
                    output = self.model(batch["input_ids"], task, batch["attention_mask"], token_type_ids)

                    batch_size = labels.size(0)
                    total_samples += batch_size

                    if task == "STSB":
                        # Regression task: output shape (batch_size,)
                        output = output.view(-1)
                        # Collect for correlation
                        all_preds.extend(output.cpu().tolist())
                        all_labels.extend(labels.cpu().tolist())
                        loss = mse_loss(output, labels)
                        total_loss += loss.item() * batch_size
                    else:
                        # Classification tasks
                        loss = ce_loss(output, labels)
                        total_loss += loss.item() * batch_size

                        preds = output.argmax(dim=1)
                        all_preds.extend(preds.cpu().tolist())
                        all_labels.extend(labels.cpu().tolist())

                avg_loss = total_loss / max(1, total_samples)

                if task == "STSB":
                    # Compute Pearson and Spearman correlation
                    pearson_corr = pearsonr(all_preds, all_labels)[0]
                    spearman_corr = spearmanr(all_preds, all_labels)[0]
                    metrics[task] = {
                        "loss": avg_loss,
                        "pearson": pearson_corr,
                        "spearman": spearman_corr,
                    }
                    print(f"{task}: Loss={avg_loss:.4f}, Pearson={pearson_corr:.4f}, Spearman={spearman_corr:.4f}")
                else:
                    # Compute accuracy
                    correct = sum(p == l for p, l in zip(all_preds, all_labels))
                    accuracy = correct / max(1, total_samples)
                    metrics[task] = {"loss": avg_loss, "accuracy": accuracy}
                    print(f"{task}: Loss={avg_loss:.4f}, Accuracy={accuracy:.4f}")

        self.model.train()
        return metrics


    





def main():



    model_name = "prajjwal1/bert-mini"
    batch_size = 32
    max_len = 128
    epochs = 5
    lr = 5e-5

    # tokenizer + glue dataloader helper
    glue_loader = GlueDataLoader(model_name=model_name, max_len=max_len, batch_size=batch_size)
    tokenizer = glue_loader.tokenizer

    # Create train_dataloaders - names chosen here must match trainer routing above
    train_dataloaders = {}
    # classification / regression tasks (GLUE)
    train_dataloaders["SST"] = glue_loader.get_dataloader("sst2", split="train")
    train_dataloaders["STSB"] = glue_loader.get_dataloader("stsb", split="train")
    train_dataloaders["PTC"] = glue_loader.get_dataloader("mnli", split="train")
    # QNLI ranking custom dataset
    
    train_dataloaders["RR"] = glue_loader.get_qnli_dataloader("train")

    eval_dataloaders = {}
    # classification / regression tasks (GLUE)
    eval_dataloaders["SST"] = glue_loader.get_dataloader("sst2", split="validation")
    eval_dataloaders["STSB"] = glue_loader.get_dataloader("stsb", split="validation")
    eval_dataloaders["PTC"] = glue_loader.get_dataloader("mnli", split="validation_matched")

    # QNLI ranking custom dataset
    
    eval_dataloaders["RR"] = glue_loader.get_qnli_dataloader("validation")

    # initialize model
    model = MultiTaskModel()
    trainer = MultiTaskTrainer(
        model=model,
        train_dataloaders=train_dataloaders,
        eval_dataloaders=eval_dataloaders,
        epochs=epochs,
        lr=lr,
        save_dir="checkpoints_mt_dnn"
    )

    metrics = trainer.other_eval("checkpoints_mt_dnn/mt_dnn_epoch3.pt")
    print(metrics)
    exit()

    trainer.train()


if __name__=="__main__":
    main()

    