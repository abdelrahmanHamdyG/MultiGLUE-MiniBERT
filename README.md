# MiniBERT Multi-Task Fine-Tuning (MT-DNN Implementation)

An implementation of Multi-Task Deep Neural Networks (MT-DNN) for natural language understanding across multiple GLUE benchmark tasks, using MiniBERT as the shared encoder.

## 🎯 Introduction

This project implements the **MT-DNN (Multi-Task Deep Neural Networks)** framework proposed by Liu et al. (2019) from Microsoft Research. The MT-DNN approach demonstrates that learning shared representations across multiple NLU tasks leads to better generalization and domain adaptation compared to single-task fine-tuning.

**This Implementation:**
- **Shared Encoder**: Uses MiniBERT (`bert-mini`) as the base transformer encoder
- **Multi-Task Learning**: Follows the original MT-DNN training procedure with mini-batch sampling
- **Task Coverage**: Implements four representative GLUE tasks covering classification, regression, and ranking
- **Training Duration**: Trained for 5 epochs using the multi-task learning algorithm

The MT-DNN framework addresses a fundamental challenge in NLP: instead of training separate models for each task, a **single shared encoder** learns universal language representations that transfer knowledge across tasks. Task-specific output heads then adapt these shared representations for downstream applications, leading to improved performance through cross-task learning.

## 🏗️ Architecture

```
Input Text → MiniBERT Encoder → Task-Specific Heads → Predictions
                    ↓
          ┌─────────────────────────┐
          │   Shared Encoder        │
          │   (bert-mini)           │
          └─────────────────────────┘
                    ↓
    ┌─────────┬─────────┬─────────┬─────────┐
    │  SST-2  │  STS-B  │  MNLI   │  QNLI   │
    │(Sentiment)│(Similarity)│(Entailment)│(Ranking)│
    └─────────┴─────────┴─────────┴─────────┘
```

## 📊 Supported Tasks

| Task | Type | Description | Labels |
|------|------|-------------|--------|
| **SST-2** | Single Sentence Classification | Sentiment analysis | Positive/Negative |
| **STS-B** | Sentence Pair Regression | Semantic similarity (0.0-5.0) | Continuous score |
| **MNLI** | Pairwise Text Classification | Natural language inference | Entailment/Contradiction/Neutral |
| **QNLI** | Relevance Ranking | Question-answer relevance | Relevant/Not Relevant |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/abdelrahmanHamdyG/MultiGLUE-MiniBERT
cd minibert-multitask

# Install dependencies
pip install -r requirements.txt
```

### Pre-trained Model

The model has been **trained using multi-task learning** on all four GLUE tasks. The trained checkpoint is available at:
```
[the_model](https://drive.google.com/file/d/140c_pwWNeFApr-2Cb9etJ_e4W_z3ueo9/view?usp=sharing)
```

### Making Predictions

To make predictions with the trained model, run the prediction script:

```bash
python src/scripts/predict.py
```

Or use the `MultiTaskPredictor` class directly:

```python
from src.scripts.predict import MultiTaskPredictor

# Initialize predictor with trained checkpoint
predictor = MultiTaskPredictor("checkpoints_mt_dnn/mt_dnn_epoch3.pt")
```

## 🔧 Usage Examples

The predictor supports four task types with specific task codes:

### Task Configuration
```python
# Task codes used in the predictor
"SST"   # Sentiment Analysis (SST-2)
"STSB"  # Semantic Similarity (STS-B) 
"PTC"   # Pairwise Text Classification (MNLI)
"RR"    # Relevance Ranking (QNLI)
```

### 1. Sentiment Analysis (SST-2)
```python
# Using convenience method
result = predictor.analyze_sentiment("This movie was an absolute masterpiece!")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")

# Using direct predict method
result = predictor.predict("SST", "This movie was an absolute masterpiece!")
```

### 2. Semantic Similarity (STS-B)
```python
# Using convenience method
result = predictor.measure_similarity(
    "A man is playing guitar", 
    "A woman is playing a musical instrument"
)
print(f"Similarity: {result['score']:.2f}/5.00")

# Using direct predict method
result = predictor.predict("STSB", "A man is playing guitar", "A woman is playing a musical instrument")
```

### 3. Textual Entailment (MNLI)
```python
# Using convenience method
result = predictor.check_entailment(
    "some men are working hard",
    "There are women at the beach"
)
print(f"Relation: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")

# Using direct predict method
result = predictor.predict("PTC", "some men are working hard", "There are women at the beach")
```

### 4. Question-Answer Relevance (QNLI)
```python
# Using direct predict method (corrected scoring)
result = predictor.predict("RR", "What is the capital of France?", "Paris has been the capital of France since the Middle Ages")
print(f"Relevance: {result['relevance_score']:.2f}")

# Compare multiple documents
query = "What is the capital of France?"
documents = [
    "Paris has been the capital of France since the Middle Ages",
    "Berlin is the capital and largest city of Germany", 
    "France is a country located in Western Europe"
]

for i, doc in enumerate(documents):
    result = predictor.predict("RR", query, doc)
    print(f"Document {i+1}: {doc[:60]}... → Relevance: {result['relevance_score']:.2f}")
```

## 📈 Model Performance

The multi-task trained model achieved the following performance on GLUE benchmark tasks:

### Task Accuracy Results

<table>
<tr>
<td align="center">
<img src="https://github.com/abdelrahmanHamdyG/MultiGLUE-MiniBERT/blob/main/sst_accuracy.png" width="300"/><br/>
<b>SST-2 Sentiment Classification</b>
</td>
<td align="center">
<img src="https://github.com/abdelrahmanHamdyG/MultiGLUE-MiniBERT/blob/main/stsb_pearson.png" width="300"/><br/>
<b>STS-B Semantic Similarity</b>
</td>
</tr>
<tr>
<td align="center">
<img src="https://github.com/abdelrahmanHamdyG/MultiGLUE-MiniBERT/blob/main/ptc_accuracy.png" width="300"/><br/>
<b>MNLI Natural Language Inference</b>
</td>
<td align="center">
<img src="https://github.com/abdelrahmanHamdyG/MultiGLUE-MiniBERT/blob/main/rr_accuracy.png" width="300"/><br/>
<b>QNLI Question Relevance Ranking</b>
</td>
</tr>
</table>

## 🏆 Key Features

✅ **Multi-Task Learning** - Single model handles 4 different NLP tasks  
✅ **MT-DNN Inspired** - Implements pairwise ranking for QNLI task  
✅ **Compact Architecture** - Uses `bert-mini` for reduced computational cost  
✅ **GLUE Integration** - Automated dataset loading and preprocessing  
## 🔬 Technical Implementation

### Architecture Overview
This implementation follows the **MT-DNN (Multi-Task Deep Neural Networks)** methodology as described in Liu et al. (2019). The architecture consists of a shared transformer encoder with task-specific output heads.

**Shared Representation Layer:**
- **Base Model**: MiniBERT (`bert-mini`) - 4-layer transformer encoder
- **Contextual Embeddings**: Uses [CLS] token representation as semantic encoding
- **Universal Representations**: Shared parameters learn cross-task linguistic patterns

**Task-Specific Output Layers:**
- **SST-2**: Single-sentence classification head with softmax output
- **STS-B**: Text similarity regression head with linear output
- **MNLI**: Pairwise text classification using self-attention mechanism 
- **QNLI**: Relevance ranking head with pairwise learning-to-rank

### Multi-Task Learning Framework

**Training Algorithm (5 Epochs):**

```
Algorithm 1: Training a MT-DNN model

Initialize model parameters Θ randomly
Pre-train the shared layers (lexicon encoder and transformer encoder)
Set max number of epochs: epochmax = 5

// Prepare data for T=4 tasks
for t in 1, 2, 3, 4 do
    Pack dataset t into mini-batches: Dt
end

for epoch in 1, 2, ..., epochmax do
    1. Merge all datasets: D = D1 ∪ D2 ∪ D3 ∪ D4
    2. Shuffle D
    
    for bt in D do  // bt is mini-batch of task t
        3. Compute loss: L(Θ)
           L(Θ) = Cross-entropy for classification
           L(Θ) = MSE for regression  
           L(Θ) = Pairwise ranking loss for ranking
        4. Compute gradient: ∇L(Θ)
        5. Update model: Θ = Θ - α∇L(Θ)
    end
end
```

**Loss Functions:**
- **Classification** (SST-2, MNLI): Cross-entropy loss
- **Regression** (STS-B): Mean squared error loss  
- **Ranking** (QNLI): Pairwise learning-to-rank loss

**Training Benefits:**
- **Cross-Task Learning**: Shared representations benefit from multi-task regularization
- **Parameter Efficiency**: Single encoder serves all tasks simultaneously
- **Improved Generalization**: Reduces overfitting through cross-task knowledge transfer

## 🚀 Running the Demo

Execute the full demonstration script to see all tasks in action:

```bash
python src/scripts/predict.py
```

This will run examples for all four tasks:
1. **Sentiment Analysis** - Movie reviews and product feedback
2. **Semantic Similarity** - Sentence pair comparisons  
3. **Textual Entailment** - Logical relationship detection
4. **Question-Answer Relevance** - Document ranking for queries

## 📚 References

This implementation is based on the **MT-DNN (Multi-Task Deep Neural Networks)** framework:

**Liu, X., He, P., Chen, W., & Gao, J. (2019).** *Multi-Task Deep Neural Networks for Natural Language Understanding.* Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL 2019). Microsoft Research.
