import torch
from transformers import AutoTokenizer
from src.models.multitask_model import MultiTaskModel

class MultiTaskPredictor:
    def __init__(self, model_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained("prajjwal1/bert-mini")
        self.max_len = 128
        
        # Task configurations with correct labels
        self.task_config = {
            "SST": {
                "type": "classification",
                "labels": ["negative", "positive"]
            },
            "STSB": {
                "type": "regression",
                "scale": (0.0, 5.0)
            },
            "PTC": {
                "type": "classification",
                "labels": ["entailment", "neutral", "contradiction"]
            },
            "RR": {
                "type": "ranking",
                "description": "Relevance ranking score (corrected)"
            }
        }
        print(f"Initialized predictor on {self.device}")

    def _load_model(self, model_path):
        model = MultiTaskModel()
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state'])
        model.to(self.device)
        model.eval()
        return model

    def _preprocess(self, text, text_pair=None):
        return self.tokenizer(
            text, 
            text_pair,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        ).to(self.device)

    def predict(self, task, text, text_pair=None):
        """
        Make predictions for a given task with corrected QNLI handling
        
        Args:
            task: One of ["SST", "STSB", "PTC", "RR"]
            text: Input text (for all tasks)
            text_pair: Second text (for pair tasks)
            
        Returns:
            Dictionary with prediction results
        """
        if task not in self.task_config:
            raise ValueError(f"Invalid task: {task}. Must be one of {list(self.task_config.keys())}")
            
        inputs = self._preprocess(text, text_pair)
        
        with torch.no_grad():
            token_type_ids = inputs.get("token_type_ids")
            output = self.model(
                inputs["input_ids"],
                task,
                inputs["attention_mask"],
                token_type_ids
            )
        
        return self._format_output(task, output)

    def _format_output(self, task, output):
        config = self.task_config[task]
        
        if config["type"] == "classification":
            # Handle SST classification (2 classes)
            if task == "SST":
                # Only use first two outputs if head has 3 outputs
                if output.shape[1] == 3:
                    output = output[:, :2]
                    
            probs = torch.softmax(output, dim=-1)
            pred = torch.argmax(probs, dim=-1)
            
            return {
                "prediction": config["labels"][pred.item()],
                "confidence": probs[0][pred.item()].item(),
                "probabilities": {
                    label: prob.item() 
                    for label, prob in zip(config["labels"], probs[0])
                }
            }
            
        elif config["type"] == "regression":
            score = output.item()
            # Clip to valid STSB range
            low, high = config["scale"]
            score = max(low, min(high, score))
            return {"score": score}
            
        elif config["type"] == "ranking":
            # CORRECTED: Flip the score sign for QNLI
            corrected_score = -output.item()
            return {"relevance_score": corrected_score}
    
    def compare_relevance(self, query, doc1, doc2):
        """
        Compare two documents' relevance to a query with corrected scoring
        """
        # Get corrected scores
        score1 = self.predict("RR", query, doc1)["relevance_score"]
        score2 = self.predict("RR", query, doc2)["relevance_score"]
        
        # Calculate softmax for relative probability
        scores_tensor = torch.tensor([score1, score2])
        probs = torch.softmax(scores_tensor, dim=-1)
        
        return {
            "doc1": {"text": doc1, "score": score1, "probability": probs[0].item()},
            "doc2": {"text": doc2, "score": score2, "probability": probs[1].item()},
            "more_relevant": "doc1" if score1 > score2 else "doc2",
            "confidence": max(probs[0].item(), probs[1].item()),
            "is_corrected": True  # Flag indicating we fixed the scoring
        }

    def analyze_sentiment(self, text):
        """Convenience method for sentiment analysis"""
        return self.predict("SST", text)
    
    def measure_similarity(self, text1, text2):
        """Convenience method for semantic similarity"""
        return self.predict("STSB", text1, text2)
    
    def check_entailment(self, premise, hypothesis):
        """Convenience method for textual entailment"""
        return self.predict("PTC", premise, hypothesis)

if __name__ == "__main__":
    # Initialize predictor with your trained checkpoint
    predictor = MultiTaskPredictor("checkpoints_mt_dnn/mt_dnn_epoch3.pt")
    
    # 1. Sentiment Analysis (SST-2)
    print("\n===== Sentiment Analysis =====")
    reviews = [
        "This movie was an absolute masterpiece!",
        "I've never been more disappointed in a product.",
        "It was okay, not great but not terrible either."
    ]
    for review in reviews:
        result = predictor.analyze_sentiment(review)
        print(f"Review: {review}")
        print(f"  → Prediction: {result['prediction']} (Confidence: {result['confidence']:.2%})")
    
    # 2. Semantic Similarity (STSB)
    print("\n===== Semantic Similarity =====")
    pairs = [
        ("A man is playing guitar", "A woman is playing a musical instrument"),
        ("A woman is reading a book", "A girl is studying a textbook"),
        ("The cat sits on the mat", "Programming in Python is fun")
    ]
    for text1, text2 in pairs:
        result = predictor.measure_similarity(text1, text2)
        print(f"Text1: {text1}")
        print(f"Text2: {text2}")
        print(f"  → Similarity: {result['score']:.2f}/5.00")
    
    # 3. Textual Entailment (MNLI)
    print("\n===== Textual Entailment =====")
    premises = [
        " some men are working hard",
        "An older man is playing a guitar",
        "well you see that on television also"
    ]
    hypotheses = [
        "There are women at the beach",
        "he is teaching students",
        "You can see that on television, as well."
    ]
    for prem, hypo in zip(premises, hypotheses):
        result = predictor.check_entailment(prem, hypo)
        print(f"Premise: {prem}")
        print(f"Hypothesis: {hypo}")
        print(f"  → Relation: {result['prediction']} (Confidence: {result['confidence']:.2%})")
    
    # 4. Relevance Ranking (QNLI) - CORRECTED
    print("\n===== Question Answering Relevance (Corrected) =====")
    queries = [
        "What is the capital of France?",
        "How do photosynthesis work?",
        "What causes seasons on Earth?"
    ]
    documents = [
        [
            "Paris has been the capital of France since the Middle Ages",
            "Berlin is the capital and largest city of Germany",
            "France is a country located in Western Europe"
        ],
        [
            "Photosynthesis converts light energy into chemical energy in plants",
            "Mitochondria are the powerhouse of the cell",
            "Plants absorb carbon dioxide and release oxygen through photosynthesis"
        ],
        [
            "Earth's axial tilt of 23.5 degrees causes seasonal changes",
            "The Moon affects ocean tides through gravitational pull",
            "Seasons occur because Earth's orbit is elliptical"
        ]
    ]
    
    for i, query in enumerate(queries):
        print(f"\nQuery: {query}")
        for j, doc in enumerate(documents[i]):
            result = predictor.predict("RR", query, doc)
            print(f"  Document {j+1}: {doc[:60]}... → Relevance: {result['relevance_score']:.2f}")
        
        
