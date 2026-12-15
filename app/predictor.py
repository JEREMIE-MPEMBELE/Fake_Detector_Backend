import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_LOCAL_MODEL = str(
    Path(__file__).resolve().parents[2] / "models" / "distilbert_fakenews"
)
MODEL_ID = os.getenv("MODEL_ID", DEFAULT_LOCAL_MODEL)

LABELS = {
    0: "Real",
    1: "Fake",
}


class FakeNewsPredictor:
    def __init__(self, model_source: str = MODEL_ID):
        if not model_source:
            raise ValueError("Aucune source de modèle spécifiée.")

        local_path = Path(model_source)
        source = str(local_path) if local_path.exists() else model_source

        self.model_source = source
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=False)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(source)

        self.model = AutoModelForSequenceClassification.from_pretrained(source).to(
            self.device
        )
        self.model.eval()

    def predict(self, text: str, max_length: int = 128) -> dict:
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Le texte à analyser ne peut pas être vide.")

        inputs = self.tokenizer(
            cleaned_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).squeeze(0).cpu().tolist()

        label_id = int(torch.tensor(probs).argmax().item())
        return {
            "prediction": LABELS[label_id],
            "label_id": label_id,
            "confidence": round(probs[label_id], 4),
            "probabilities": {
                LABELS[0]: round(probs[0], 4),
                LABELS[1]: round(probs[1], 4),
            },
        }
