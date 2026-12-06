"""Step 10b: a local judge. A small entailment model, run on the laptop at no cost per call, reads the passage
and the sentence and gives three chances that add up to 1: the passage implies the sentence (entailment),
says nothing either way (neutral), or says the opposite (contradiction).

    python -m eval.checker_score       # scores it against the Haiku judge on the hand-labelled pairs
"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Trained on entailment examples in about 100 languages, Arabic included, like the embedder and the reranker.
MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
# Supported when the chance of entailment is at least this. eval/checker_score.py shows what other values do.
THRESHOLD = 0.5


class LocalJudge:
    """The same job as the Haiku judge in answer/checker.py, (sentence, passage) -> (supported, reason)."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # This model is saved in half precision; on a CPU, full precision is about 5 times faster and exact.
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32).eval()
        # Each model numbers its three answers in its own order: {0: "entailment", 1: "neutral", 2: "contradiction"}.
        self.labels = [self.model.config.id2label[number].lower() for number in range(self.model.config.num_labels)]

    def probabilities(self, sentence: str, passage: str) -> dict[str, float]:
        """The chance of each answer: {"entailment": 0.97, "neutral": 0.02, "contradiction": 0.01}."""
        # The passage goes first (the model was trained that way). If the pair is too long, cut the passage,
        # never the sentence being checked.
        batch = self.tokenizer(passage, sentence, max_length=512, truncation="only_first", return_tensors="pt")
        with torch.no_grad():
            chances = torch.softmax(self.model(**batch).logits[0], dim=-1).tolist()   # 3 scores -> 3 chances
        return dict(zip(self.labels, chances))

    def judge(self, sentence: str, passage: str) -> tuple[bool, str]:
        """Supported or not. The model can't explain itself, so the reason is its three chances."""
        chances = self.probabilities(sentence, passage)
        return chances["entailment"] >= THRESHOLD, ", ".join(f"{label} {chance:.2f}" for label, chance in chances.items())
